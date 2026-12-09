"""Small CPU tree with odd spatial sizes, real residual VQ and real Transformer blocks."""
from contextlib import ExitStack
from http.server import HTTPServer
from pathlib import Path
import tempfile
from threading import Thread
from types import SimpleNamespace as NS
import unittest

import torch
from torch import nn
from models.next_concept import NextConceptTransformer
from models.quant import MultiscaleResidualVectorQuantizer
from models.tree_ncm import TreeNCM
from training.objectives import ncm_loss
from tree_ncm.deploy import Worker, save_bundle
from tree_ncm.edge import handler,run_tree


def fixture(variant):
    torch.manual_seed(23)
    levels = [1,3,5,7,9,13]
    vq = MultiscaleResidualVectorQuantizer([11]*6,8,NS(use_manual_levels=True,manual_levels=levels),
                                           learned_l1_sampling=True,quant_resi={'enabled':True,'ratio':.5})
    frozen = nn.Module()
    frozen.vq = vq
    frozen.embed_dim = 8
    frozen.encoder = nn.ModuleDict({'wte':nn.Embedding(11,8)})
    frozen.decoder = nn.Linear(8,11)
    frozen.eval().requires_grad_(False)
    cfg = NS(n_head=2,n_embd=8,n_layer=6,dropout=0.,bias=True,vocab_size=[11]*5,prefix_len=1,
             use_rope=True,use_level_encoding=True,tie_heads_to_codebook=True,raw_token_prefix=True,tree=NS(
                 variant=variant,root_end=2,branch_end=4))
    return TreeNCM(frozen,cfg),frozen,cfg


class TreeTests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,old)

    def test_isolation_gradient_and_teacher_generation_parity(self):
        for variant in ('v1','v2'):
            model,frozen,cfg = fixture(variant)
            layout = model.layout
            ids = torch.randint(11,(2,sum(layout.lengths)))
            prefix = torch.zeros(2,1,dtype=torch.long)
            baseline = NextConceptTransformer(frozen,cfg)
            self.assertEqual(sum(p.numel() for p in baseline.parameters()),sum(p.numel() for p in model.parameters()))
            legacy = ncm_loss(baseline,frozen,ids,0,corruption_start=.9,corruption_end=.1,alpha=0.,training=False)
            self.assertTrue(torch.isfinite(legacy))
            self.assertEqual(baseline.eval().generate(ids[:,:1],prefix,temperature=0).shape, ids.shape)
            loss = ncm_loss(model,frozen,ids,0,corruption_start=.9,corruption_end=.1,alpha=0.,training=True)
            loss.backward()
            self.assertTrue(all(b.attn.c_attn.weight.grad is not None for s in model.stages for b in s.blocks))
            self.assertTrue(torch.isfinite(loss))
            model.eval()
            with torch.no_grad():
                logits = model(ids,prefix)
                other = ids.clone()
                for k,chunk in enumerate(other.split(layout.lengths,1)):
                    if layout.depth(k):
                        chunk[:,chunk.size(1)//2:] = (chunk[:,chunk.size(1)//2:]+1)%11
                changed = model(other,prefix)
                for k,(a,b) in enumerate(zip(logits.split(layout.lengths[1:],1),changed.split(layout.lengths[1:],1)),1):
                    end = layout.span(2,layout.lengths[k])[1] if layout.depth(k) else layout.lengths[k]
                    torch.testing.assert_close(a[:,:end],b[:,:end],rtol=0,atol=0)
                # Change adjacent leaf inside the SAME half; its sibling must also be invariant.
                other = ids.clone()
                for k,chunk in enumerate(other.split(layout.lengths,1)):
                    if layout.depth(k)==2:
                        a,b = layout.span(5,layout.lengths[k])
                        chunk[:,a:b] = (chunk[:,a:b]+1)%11
                local = model(other,prefix).split(layout.lengths[1:],1)
                for k in layout.levels(4):
                    end = layout.width(4,k)
                    torch.testing.assert_close(local[k-1][:,:end],logits.split(layout.lengths[1:],1)[k-1][:,:end])
                # Compare packed teacher logits against individual sampling calls on identical histories.
                observed = {}
                for depth,stage in enumerate(model.stages):
                    original = stage.apply_levels
                    def record(n,p,items,fn=original):
                        values = fn(n,p,items)
                        for (k,_),v in zip(items,values):
                            observed[n,k] = v
                        return values
                    stage.apply_levels = record
                generated = model.generate(ids[:,:1],prefix,temperature=0)
                singles = dict(observed)
                packed = model(generated,prefix).split(layout.lengths[1:], 1)
                for pair,ref in singles.items():
                    node, k = pair
                    a,b = layout.span(node,layout.lengths[k])
                    torch.testing.assert_close(packed[k-1][:,a:b],ref,rtol=1e-4,atol=1e-5)

    def test_teacher_packing_matches_node_logits_loss_and_gradients(self):
        for variant in ('v1', 'v2'):
            model, frozen, _ = fixture(variant)
            layout = model.layout
            ids = torch.randint(11, (2, sum(layout.lengths)))
            prefix = torch.zeros(2, 1, dtype=torch.long)
            parts = ids.split(layout.lengths, 1)
            target = ids[:, 1:].reshape(-1)
            pieces = {}
            for node in range(1, 8):
                stage = model.stages[node.bit_length()-1]
                local = {}
                for k in range(layout.levels(node)[-1]+1):
                    a, b = layout.span(layout.ancestor(node, k), layout.lengths[k])
                    local[k] = parts[k][:, a:b]
                outputs = stage.run_node(frozen.vq, node, frozen.encoder.wte(prefix), local, teacher=local)
                pieces.update({(k, node): logits for k, logits in outputs.items()})
            reference = torch.cat([pieces[key] for key in sorted(pieces)], 1)
            expected_loss = nn.functional.cross_entropy(reference.reshape(-1,11), target)
            expected_loss.backward()
            gradients = {n: p.grad.clone() for n,p in model.named_parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True)
            actual = model(ids, prefix)
            torch.testing.assert_close(actual, reference)
            loss = nn.functional.cross_entropy(actual.reshape(-1,11), target)
            torch.testing.assert_close(loss, expected_loss)
            loss.backward()
            for n,p in model.named_parameters():
                if n in gradients:
                    torch.testing.assert_close(p.grad, gradients[n])

    def test_dense_and_flex_have_the_same_visibility(self):
        model,_,_ = fixture('v2')
        stage = model.eval().stages[1]
        items = [(k,torch.randn(1,model.layout.width(3,k),8)) for k in model.layout.levels(3)]
        prefix = torch.randn(1,1,8)
        with torch.no_grad():
            dense = stage.apply_levels(3,prefix,items)
            stage.flex = True
            flex = stage.apply_levels(3,prefix,items)
        for actual, expected in zip(flex,dense):
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-5)

    def test_export_and_four_endpoint_placement(self):
        self.check_deployment(http=True)

    def test_export_and_serialized_worker_placement(self):
        self.check_deployment(http=False)

    def check_deployment(self, http):
        model,frozen,cfg = fixture('v2')
        model.eval()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
            folder = Path(tmp)/'bundle'
            prior = torch.ones(11)/11
            save_bundle(folder,model,frozen,prior,0,dict(temperature=1.,top_p=1.,top_k=0),'synthetic')
            devices = {str(k):dict(device='cpu',precision='fp32') for k in range(4)}
            placement = dict(devices=devices,coordinator='0',tasks={str(n):'0' for n in range(8)})
            # Local and network scheduling must reproduce the same sampled IDs, not just shapes.
            single = run_tree(folder,placement,2,43,profile_codec=True)
            ids = torch.tensor(single['codes'])
            torch.testing.assert_close(frozen.decoder(frozen.vq.idx_to_z_q(ids)).argmax(-1),
                                       torch.tensor(single['token_ids']))
            sampled = model.generate(ids[:,:1],torch.zeros(2,1,dtype=torch.long),seed=43,
                                     temperature=1.,top_p=1.,top_k=0)
            self.assertTrue(torch.equal(sampled,ids))
            from tree_ncm.placement import simulate
            prof = single['tasks']
            specs = {d:dict(capacity=1,bandwidth_mbps=10,rtt_ms=1,memory_mib=1000) for d in devices}
            placement['tasks'] = dict(enumerate(['0','0','1','2','1','1','2','3']))
            sim = simulate(prof,placement['tasks'],specs,'0',{'stage0':1,'stage1':1,'stage2':1,'decode':1})
            self.assertEqual(sim['messages'],12)
            workers = {}
            for d in ('1','2','3'):
                tasks = [n for n,dev in placement['tasks'].items() if dev==d]
                worker = Worker(folder,tasks,'cpu','fp32')
                self.assertTrue(all(len(s.stage.blocks)==2 for s in worker.shards.values()))
                workers[d] = worker
                if not http:
                    devices[d]['url'] = 'http://worker'+d
                    continue
                try:
                    server = HTTPServer(('127.0.0.1',0),handler(worker))
                except PermissionError:
                    self.skipTest('Sandbox prevents binding a loopback socket')
                thread = Thread(target=server.serve_forever,daemon=True)
                thread.start()
                cleanup.callback(server.server_close)
                cleanup.callback(server.shutdown)
                devices[d]['url'] = f'http://127.0.0.1:{server.server_port}'
            if not http:
                from io import BytesIO
                from unittest.mock import patch
                def transport(req,timeout):
                    if isinstance(req,str):
                        return BytesIO(b'synthetic')
                    # Exercise the real HTTP handler and response parser without a socket.
                    from http.client import HTTPResponse
                    class PipeSocket:
                        def __init__(self,body):
                            self.input = BytesIO(body)
                            self.output = BytesIO()
                        def makefile(self,*args):
                            return self.input
                        def sendall(self,data):
                            self.output.write(data)
                    wire = (b'POST / HTTP/1.0\r\nContent-Length: ' + str(len(req.data)).encode()
                            + b'\r\n\r\n' + req.data)
                    connection = PipeSocket(wire)
                    handler(workers[req.full_url[-1]])(connection,('worker',0),None)
                    reply = HTTPResponse(PipeSocket(connection.output.getvalue()))
                    reply.begin()
                    self.assertEqual(reply.status,200)
                    return reply
                cleanup.enter_context(patch('tree_ncm.edge.urlopen',transport))
            multi = run_tree(folder,placement,2,43)
            self.assertEqual(multi['codes'],single['codes'])
            self.assertEqual(multi['token_ids'],single['token_ids'])
            self.assertEqual(multi['messages'],12)
