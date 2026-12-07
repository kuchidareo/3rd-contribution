"""Portable depth shards and a decoder bundle. Only load your own local exports."""
import json
from contextlib import nullcontext
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F



class Reconstruction(nn.Module):
    """Inference-only view of the pretrained quantizer, omitting unused EMA/encoder state."""
    def __init__(self, source, count):
        super().__init__()
        self.embed_dim = source.embed_dim
        self.embeddings = nn.ModuleList(source.embeddings[:count])
        self.up0 = source.learned_up_l1 if source.learned_l1_sampling else None
        self.refine = nn.ModuleDict()
        self.residual = nn.ModuleList()
        for k in range(count):
            if source.learned_all_sampling and 1 <= k <= len(source.levels)-2:
                self.refine[str(k)] = source.learned_up_refine[k]
            self.residual.append(source.quant_resi[k/max(1,len(source.levels)-1)]
                                 if source.quant_resi_enabled else nn.Identity())

    def _up_to_full(self, x, k, length):
        x = x.transpose(1,2)
        if k == 0 and self.up0 is not None:
            return self.up0(x).transpose(1,2)
        y = F.interpolate(x, size=length, mode='linear', align_corners=False)
        if str(k) in self.refine:
            y = y + self.refine[str(k)](y)
        return y.transpose(1,2)

    def _apply_quant_resi(self,x,k):
        return self.residual[k](x.transpose(1,2).contiguous()).transpose(1,2).contiguous()


class NodeShard(nn.Module):
    def __init__(self, stage, vq, prefix):
        super().__init__()
        self.stage = stage
        last = stage.layout.levels(2**stage.depth)[-1]
        self.vq = Reconstruction(vq, last)  # predicting level k consumes IDs through k-1
        self.register_buffer('prefix', prefix.detach().clone())

    def forward(self,node,ids,seed,sampling,timings):
        prefix = self.prefix.expand(ids[0].shape[0],-1,-1)
        return self.stage.run_node(self.vq,node,prefix,ids,seed=seed,sampling=sampling,timings=timings)


class DecodeShard(nn.Module):
    def __init__(self, frozen, selective_fp32):
        super().__init__()
        self.vq = Reconstruction(frozen.vq,len(frozen.vq.levels))
        self.decoder = frozen.decoder
        self.lengths = tuple(frozen.vq.levels)
        self.selective_fp32 = selective_fp32

    def forward(self, codes, timings):
        sync(codes.device)
        started = time.perf_counter()
        with (torch.autocast(codes.device.type,enabled=False) if self.selective_fp32 else nullcontext()):
            z = torch.zeros(len(codes),self.lengths[-1],self.vq.embed_dim,device=codes.device)
            for k,idx in enumerate(codes.split(self.lengths,1)):
                emb = self.vq.embeddings[k](idx)
                if k+1 < len(self.lengths):
                    emb = self.vq._up_to_full(emb,k,self.lengths[-1])
                z.add_(self.vq._apply_quant_resi(emb,k))
        sync(codes.device)
        timings['reconstruction_s'] += time.perf_counter()-started
        return self.decoder(z).argmax(-1)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def save_bundle(out, model, frozen, prior, eos_id, sampling, provenance, tokenizer=None):
    import os
    from tempfile import TemporaryDirectory
    from utils.experiment_io import sha256
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a new export directory: {out}')
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)/'bundle'
        folder.mkdir()
        prefix = frozen.encoder.wte.weight[eos_id].detach().view(1,1,-1)
        sizes = {}
        for depth,stage in enumerate(model.stages):
            stage.mask_cache.clear()
            shard = NodeShard(stage,frozen.vq,prefix).cpu().eval()
            torch.save(shard,folder/f'stage{depth}.pt')
        torch.save(DecodeShard(frozen,model.selective_fp32).cpu().eval(),folder/'decode.pt')
        for p in folder.glob('*.pt'):
            sizes[p.stem] = p.stat().st_size
        layout = model.layout
        variant = 'v1' if model.stages[0].blocks[0] is model.stages[1].blocks[0] else 'v2'
        manifest = dict(variant=variant,lengths=layout.lengths,root_end=layout.root_end,branch_end=layout.branch_end,
                        prior=prior.tolist(),sampling=sampling,checkpoint=provenance,shard_bytes=sizes,
                        hashes={p.stem:sha256(p) for p in folder.glob('*.pt')})
        if tokenizer is not None:
            # Decoding requires only ID -> bytes. BPE merges are used for encoding.
            vocab = {str(i): bytes(value).hex() for i,value in tokenizer.vocab.items()}
            (folder/'text-vocab.json').write_text(json.dumps(vocab))
            manifest['text_decoder'] = dict(eos_id=eos_id,pad_id=tokenizer.pad_token_id)
        (folder/'manifest.json').write_text(json.dumps(manifest))
        os.rename(folder,out)


def export(config,checkpoint,out):
    from evaluation.evaluate import load_generator
    from training.runtime import load_config,sha256,text_tokenizer
    cfg = load_config(config)
    model,frozen,prior,meta,_,_ = load_generator('ncm',checkpoint,cfg,torch.device('cpu'))
    if meta['tokenizer_checkpoint_sha256'] != sha256(cfg.paths.tokenizer_checkpoint):
        raise ValueError('Frozen tokenizer differs from the training checkpoint')
    if meta['config']['upstream']['model'] != cfg.upstream.model:
        raise ValueError('Model configuration differs from the checkpoint')
    for key in ('bpe_vocab','bpe_merges'):
        name = cfg.upstream.checkpoints[key]
        if sha256(Path(cfg.paths.artifacts)/name) != meta['data_manifest']['assets_sha256'][name]:
            raise ValueError(f'Text tokenizer asset differs from training: {name}')
    save_bundle(out,model,frozen,prior,meta['data_manifest']['eos_id'],
                {k:cfg.sampling[k] for k in ('temperature','top_k','top_p')},sha256(checkpoint),text_tokenizer(cfg))


class Worker:
    def __init__(self, folder, tasks, device, precision):
        from utils.experiment_io import sha256
        folder = Path(folder)
        self.manifest = json.loads((folder/'manifest.json').read_text())
        self.device = torch.device(device)
        if precision not in ('fp32','fp16','bf16') or (precision=='fp16' and self.device.type=='cpu'):
            raise ValueError('Unsupported worker precision/device')
        self.precision = precision
        self.tasks = set(tasks)
        self.shards = {}
        shared_stage = None
        for task in sorted(self.tasks):
            key = shard_key(task)
            if key not in self.shards:
                p = folder/f'{key}.pt'
                if sha256(p) != self.manifest['hashes'][key]:
                    raise ValueError(f'Shard hash mismatch: {key}')
                shard = torch.load(p,weights_only=False,map_location='cpu')
                if task:
                    stage = shard.stage
                    if shared_stage is None:
                        shared_stage = stage
                    else:
                        stage.wte, stage.wle, stage.norm = shared_stage.wte, shared_stage.wle, shared_stage.norm
                        if self.manifest['variant'] == 'v1':
                            stage.blocks = shared_stage.blocks
                self.shards[key] = shard.to(self.device).eval()

    @torch.inference_mode()
    def execute(self,task,arrays,seed):
        if task not in self.tasks:
            raise ValueError(f'Task {task} is not allocated here')
        started = time.perf_counter()
        data = {k:torch.as_tensor(v.astype('int64'),device=self.device) for k,v in arrays.items()}
        timing = {'reconstruction_s':0.}
        shard = self.shards[shard_key(task)]
        with (nullcontext() if self.precision=='fp32' else torch.autocast(
                self.device.type,dtype={'fp16':torch.float16,'bf16':torch.bfloat16}[self.precision])):
            if task == 0:
                result = {0:shard(data[0],timing)}
            else:
                result = shard(task,data,seed,self.manifest['sampling'],timing)
        result = {k:v.cpu().numpy().astype('<u2') for k,v in result.items()}
        timing['compute_s'] = time.perf_counter()-started
        return result,timing


def shard_key(task):
    return 'decode' if task==0 else f'stage{task.bit_length()-1}'
