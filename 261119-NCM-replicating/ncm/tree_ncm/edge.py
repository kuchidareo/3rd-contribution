"""Export, serve, run or simulate one immutable tree with configurable placement."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen

import numpy as np
import torch

from .deploy import Worker, export
from .layout import Layout
from .placement import simulate


def encode(meta, arrays):
    shapes = [(int(k),v.shape) for k,v in arrays.items()]
    header = json.dumps([meta,shapes],separators=(',',':')).encode()
    return struct.pack('!I',len(header))+header+b''.join(
        np.asarray(v,dtype='<u2').tobytes() for v in arrays.values())


def unpack(packet):
    length, = struct.unpack_from('!I',packet)
    meta,shapes = json.loads(packet[4:4+length])
    offset = 4+length
    arrays = {}
    for key,(batch,width) in shapes:
        if key in arrays or min(batch,width)<1:
            raise ValueError('Invalid code packet')
        arrays[key] = np.frombuffer(packet,dtype='<u2',offset=offset,count=batch*width).reshape(batch,width)
        offset += 2*batch*width
    if offset != len(packet):
        raise ValueError('Invalid code packet size')
    return meta,arrays


def handler(worker):
    class Service(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(worker.manifest['checkpoint'].encode())

        def do_POST(self):
            try:
                length = int(self.headers['Content-Length'])
                if not 0 < length <= 64*1024**2:
                    raise ValueError('Invalid message size')
                packet = self.rfile.read(length)
                started = time.perf_counter()
                meta,arrays = unpack(packet)
                unpack_s = time.perf_counter()-started
                if meta['checkpoint'] != worker.manifest['checkpoint']:
                    raise ValueError('Worker checkpoint differs from coordinator')
                result,timing = worker.execute(meta['task'],arrays,meta['seed'])
                started = time.perf_counter()
                response = encode(timing,result)
                codec = unpack_s + time.perf_counter()-started
                self.send_response(200)
                self.send_header('X-Codec-Seconds',str(codec))
                self.send_header('Content-Length',str(len(response)))
                self.end_headers()
                self.wfile.write(response)
            except Exception as exc:
                self.send_error(400,str(exc))

        def log_message(self,*args):
            pass
    return Service


def run_tree(folder, placement, batch, seed, *, profile_codec=False):
    """Star transport. Each worker returns only its own levels to the coordinator."""
    folder = Path(folder)
    meta = json.loads((folder/'manifest.json').read_text())
    layout = Layout(tuple(meta['lengths']),meta['root_end'],meta['branch_end'])
    allocation = {int(k):v for k,v in placement['tasks'].items()}
    if set(allocation) != set(range(8)):
        raise ValueError('Allocate tasks 1..7 and decoder 0')
    endpoints = placement['devices']
    coordinator = placement['coordinator']
    if coordinator not in endpoints or any(d not in endpoints for d in allocation.values()):
        raise ValueError('Unknown device in placement')
    local_tasks = [n for n,d in allocation.items() if d == coordinator]
    local = None
    if local_tasks:
        spec = endpoints[coordinator]
        local = Worker(folder,local_tasks,spec['device'],spec['precision'])
    ping = {}
    for d in set(allocation.values())-{coordinator}:
        started = time.perf_counter()
        with urlopen(endpoints[d]['url'],timeout=15) as stream:
            if stream.read().decode()!=meta['checkpoint']:
                raise ValueError(f'Wrong checkpoint at {d}')
        ping[d] = time.perf_counter()-started

    def execute(task,arrays):
        d = allocation[task]
        remote = d != coordinator
        info = dict(task=task,seed=seed,checkpoint=meta['checkpoint'])
        codec = req = resp = 0
        start = time.perf_counter()
        if remote or profile_codec:
            packet = encode(info,arrays)
            req = len(packet)
            if not remote:
                _,arrays = unpack(packet)
            codec += time.perf_counter()-start
        if remote:
            with urlopen(Request(endpoints[d]['url'],data=packet),timeout=300) as stream:
                raw = stream.read()
                codec += float(stream.headers['X-Codec-Seconds'])
            resp = len(raw)
            t = time.perf_counter()
            timings,result = unpack(raw)
            codec += time.perf_counter()-t
        else:
            result,timings = local.execute(task,arrays,seed)
            if profile_codec:
                t = time.perf_counter()
                raw = encode(timings,result)
                resp = len(raw)
                unpack(raw)
                codec += time.perf_counter()-t
        timings.update(elapsed_s=time.perf_counter()-start,serialization_s=codec,
                       request_bytes=req,response_bytes=resp,device=d,remote=remote)
        return result,timings

    start = time.perf_counter()
    root_ids = torch.multinomial(torch.tensor(meta['prior']),batch*layout.lengths[0],replacement=True,
                                 generator=torch.Generator().manual_seed(seed)).view(batch,-1).numpy().astype('<u2')
    coordinator_s = time.perf_counter()-start
    pieces = {(1,0):root_ids}
    futures, trace = {},{}
    pools = {d:ThreadPoolExecutor(1) for d in set(allocation.values())}
    def submit(n,arrays):
        futures[pools[allocation[n]].submit(execute,n,arrays)] = n
    try:
        submit(1,{0:root_ids})
        while futures:
            completed,_ = wait(futures,return_when=FIRST_COMPLETED)
            for future in sorted(completed,key=futures.get):
                n = futures.pop(future)
                result,trace[n] = future.result()
                if n == 0:
                    tokens = result[0]
                    continue
                if set(result) != set(layout.levels(n))-{0}:
                    raise ValueError('Worker returned missing or extra levels')
                for k,ids in result.items():
                    if ids.shape != (batch,layout.width(n,k)) or (n,k) in pieces:
                        raise ValueError('Invalid tree slice')
                    pieces[n,k] = ids
                if n<=3:
                    for child in (2*n,2*n+1):
                        submit(child,{k:pieces[layout.ancestor(child,k),k] for k in range(layout.levels(child)[0])})
            if len(trace)==7 and 0 not in futures.values():
                merge_start = time.perf_counter()
                merged = np.concatenate([pieces[n,k] for k in range(len(layout.lengths))
                                         for n in range(2**layout.depth(k),2**(layout.depth(k)+1))],axis=1)
                coordinator_s += time.perf_counter()-merge_start
                submit(0,{0:merged})
    finally:
        for pool in pools.values():
            pool.shutdown()
    remote = [r for r in trace.values() if r['remote']]
    latency = time.perf_counter()-start
    texts = []
    if 'text_decoder' in meta:
        vocab = json.loads((folder/'text-vocab.json').read_text())
        for row in tokens.tolist():
            eos = meta['text_decoder']['eos_id']
            row = row[:row.index(eos)] if eos in row else row
            data = b''.join(bytes.fromhex(vocab[str(i)]) for i in row if i != meta['text_decoder']['pad_id'])
            texts.append(data.decode('utf-8',errors='replace'))
    return dict(type='measured',latency_s=latency,checkpoint=meta['checkpoint'],texts=texts,
                batch=batch,seed=seed,tasks=trace,ping_rtt_s=ping,coordinator_s=coordinator_s,
                placement=placement,
                messages=2*len(remote),body_bytes=sum(r['request_bytes']+r['response_bytes'] for r in remote),
                token_ids=tokens.tolist(),codes=merged.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    exp = sub.add_parser('export')
    for key in ('config','checkpoint','out'):
        exp.add_argument('--'+key,required=True)
    for name in ('serve','run','simulate'):
        p = sub.add_parser(name)
        p.add_argument('--bundle',required=True,type=Path)
        p.add_argument('--placement',required=True,type=Path)
        if name=='serve':
            p.add_argument('--name',required=True)
            p.add_argument('--bind',default='127.0.0.1')
            p.add_argument('--port',type=int,default=8090)
        else:
            p.add_argument('--out',required=True,type=Path)
        if name=='run':
            p.add_argument('--seed',type=int,default=42)
            p.add_argument('--batch',type=int,default=1)
            p.add_argument('--profile-codec',action='store_true')
        if name=='simulate':
            p.add_argument('--profile',required=True,type=Path)
    args = parser.parse_args()
    if args.command=='export':
        export(args.config,args.checkpoint,args.out)
        return
    placement = json.loads(args.placement.read_text())
    allocation = {int(k):v for k,v in placement['tasks'].items()}
    if args.command=='serve':
        s = placement['devices'][args.name]
        worker = Worker(args.bundle,[n for n,d in allocation.items() if d==args.name],s['device'],s['precision'])
        HTTPServer((args.bind,args.port),handler(worker)).serve_forever()
    elif args.command=='run':
        result = run_tree(args.bundle,placement,args.batch,args.seed,profile_codec=args.profile_codec)
    else:
        prof = json.loads(args.profile.read_text())
        manifest = json.loads((args.bundle/'manifest.json').read_text())
        if prof['checkpoint'] != manifest['checkpoint']:
            raise ValueError('Profile belongs to a different checkpoint')
        rows = {int(k):v for k,v in prof['tasks'].items()}
        if any(r['request_bytes']==0 for r in rows.values()):
            raise ValueError('Collect timing/packet sizes using run --profile-codec')
        result = simulate(rows,allocation,placement['devices'],placement['coordinator'],manifest['shard_bytes'])
        result['latency_s'] += prof['coordinator_s']
        result.update(batch=prof['batch'],checkpoint=prof['checkpoint'],coordinator_s=prof['coordinator_s'])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
