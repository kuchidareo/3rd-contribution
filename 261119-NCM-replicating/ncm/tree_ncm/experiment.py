"""Kaggle orchestration for the small TinyStories tree ablation."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_STORED

from omegaconf import OmegaConf
import torch

from training.profiles import configure_profile
from training.runtime import ROOT, sha256


def run(module,*args):
    command = [sys.executable,'-u','-m',module,*map(str,args)]
    print('+',' '.join(command),flush=True)
    subprocess.run(command,cwd=ROOT,check=True)


def checkpoint_file(source,cache):
    source = Path(source)
    if source.is_file():
        return source
    if not all((source/name).is_file() for name in ('data.pkl','version')):
        raise FileNotFoundError(f'Expected a .pt file or an unpacked torch archive at {source}')
    # Preserve best/latest sibling names for trainer resume; Kaggle input mounts are versioned.
    folder = Path(cache)/hashlib.sha256(str(source.parent.resolve()).encode()).hexdigest()[:20]
    folder.mkdir(parents=True,exist_ok=True)
    target = folder/source.name
    if not target.is_file():
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as handle:
            tmp = Path(handle.name)
        try:
            with ZipFile(tmp,'w',compression=ZIP_STORED) as archive:
                for p in sorted(source.rglob('*')):
                    if p.is_file():
                        archive.write(p,Path('checkpoint')/p.relative_to(source))
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return target


def paths(cfg,dataset):
    cfg.paths.data = str(dataset/'prepared')
    cfg.paths.codes = str(dataset/'codes')
    cfg.paths.artifacts = str(dataset/'artifacts/tinystories')
    cfg.paths.tokenizer_checkpoint = str(dataset/'artifacts/tinystories/tokenizer.pt')


def train(variant,work,dataset,root_end,branch_end,precision,resume=None):
    if variant not in ('v1','v2'):
        raise ValueError('Expected v1 or v2')
    raw = OmegaConf.load(ROOT/'config/baseline/tinystories.yaml')
    official = OmegaConf.load(ROOT/raw.official_config)
    cfg = OmegaConf.create(configure_profile(OmegaConf.to_container(raw),OmegaConf.to_container(official),
        'small',bf16_supported=torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported(),
        micro_batch=2,precision=precision))
    # These three controls are set after configure_profile by notebook 2.
    cfg.training.validation_every = 100
    cfg.training.checkpoint_every = 100
    cfg.training.early_stopping.min_steps = 100
    cfg.upstream_overrides.model.tree = dict(variant=variant,root_end=root_end,branch_end=branch_end)
    paths(cfg,dataset)
    out = work/'runs'/variant
    out.mkdir(parents=True,exist_ok=True)
    config = out/'experiment.yaml'
    if config.exists() and OmegaConf.load(config)!=cfg:
        raise ValueError(f'Existing experiment differs: {config}. Select a fresh WORK directory.')
    OmegaConf.save(cfg,config)
    resume = out/'latest.pt' if (out/'latest.pt').is_file() else resume
    args = []
    if resume:
        ck = checkpoint_file(resume,work/'repacked')
        if Path(resume).is_dir() and (Path(resume).parent/'best.pt').exists():
            checkpoint_file(Path(resume).parent/'best.pt',work/'repacked')
        args = ['--resume',ck]
    run('training.train_ncm','--config',config,'--out',out,*args)
    return out/'best.pt'


def evaluate(label,source,dataset,work,seeds,samples,batch,precision):
    ck = checkpoint_file(source,work/'repacked')
    header = torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
    kind = 'ar' if label=='ar' else 'ncm'
    cfg = OmegaConf.create(header['metadata']['config'])
    tree = cfg.upstream.model.get('tree',{})
    if (header['kind']!=kind or tree.get('variant')!=(label if label in ('v1','v2') else None)
            or cfg.experiment.profile!='small'):
        raise ValueError(f'{ck} is not a small {label} checkpoint')
    del header
    paths(cfg,dataset)
    cfg.device = 'cuda'
    cfg.precision = precision
    cfg.evaluation.seeds = list(seeds)
    cfg.evaluation.samples_per_seed = samples
    cfg.evaluation.batch_size = batch
    out = work/label
    out.mkdir(parents=True,exist_ok=True)
    config = out/'evaluation.yaml'
    if config.exists() and cfg!=OmegaConf.load(config):
        raise ValueError(f'Evaluation settings changed in {out}. Use a fresh result tag.')
    OmegaConf.save(cfg,config)
    gen = out/'generation.json'
    if not gen.exists():
        run('evaluation.evaluate','--config',config,'--model',kind,'--checkpoint',ck,'--out',out)
    elif json.loads(gen.read_text())['checkpoint_sha256'] != sha256(ck):
        raise ValueError(f'{out} contains results for another checkpoint. Change result tag.')
    quality = out/'quality.json'
    if not quality.exists():
        run('evaluation.score','--run',out)
    elif json.loads(quality.read_text())['generation_sha256'] != sha256(gen):
        raise ValueError(f'Stale quality scores in {out}')
    return config,ck


def summary(folder,labels):
    rows = []
    for label in labels:
        root = folder/label
        g = json.loads((root/'generation.json').read_text())
        q = json.loads((root/'quality.json').read_text())
        b = g['benchmark']
        active = g.get('active_generator_parameters_by_level')
        rows.append(dict(model=label,step=g['checkpoint_selection']['step'],
                         text_positions=g['training_text_positions'],
                         planned_updates=g['training_provenance']['config']['training']['generator']['steps'],
                         train_precision=g['training_provenance']['config']['precision'],
                         eval_precision=g['protocol']['precision'], generator_params=g['generator']['parameters'],
                         tokenizer_params=(g['tokenizer'] or {}).get('parameters',0),
                         active_params_min=min(active.values()) if active else g['generator']['parameters'],
                         active_params_max=max(active.values()) if active else g['generator']['parameters'],
                         gen_ppl=q['generative_perplexity'],ppl_std=q['generative_perplexity_std'],
                         unigram_entropy=q['mean_unigram_entropy'],batch_latency_s=b['median_batch_latency_seconds'],
                         tokens_s=b['tokens_per_second'],peak_bytes=b['peak_allocated_bytes'],
                         generation_batch=b['batch_size'],gpu=g['environment']['gpu'],
                         samples_file=str(root/'samples.jsonl')))
    if rows:
        with (folder/'comparison.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return rows


def example_placement(count,device,precision):
    if count not in range(1,5):
        raise ValueError('Choose 1 to 4 devices')
    owners = {1:[0]*8,2:[0,0,0,1,0,0,1,1],3:[0,0,1,2,1,1,2,2],
              4:[0,0,1,2,1,1,2,3]}[count]
    # Illustrative relative speeds and links. Replace with measurements from your boards.
    devices = {f'd{i+1}':dict(device=device,precision=precision,capacity=[1,.85,.7,.6][i],
                              memory_mib=4096,bandwidth_mbps=100,rtt_ms=2,
                              url=f'http://127.0.0.1:{8090+i}') for i in range(count)}
    return dict(coordinator='d1',tasks={str(n):f'd{i+1}' for n,i in enumerate(owners)},devices=devices)
