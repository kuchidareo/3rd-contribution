"""TinyStories tree generator. Each stage can execute with path-local VQ IDs alone."""
from contextlib import nullcontext
import torch
from torch import nn
import torch.nn.functional as F

from models.next_concept import NextConceptTransformer
from tree_ncm.layout import Layout


def merge_levels(layout, pieces):
    # Dict keys are (node, zero-based level). Validate the whole cover before decoding.
    keys = {(n, k) for n in range(1, 8) for k in layout.levels(n)}
    if set(pieces) != keys:
        raise ValueError('Missing or unexpected tree slices')
    for (n, k), ids in pieces.items():
        if ids.ndim != 2 or ids.shape[1] != layout.width(n, k):
            raise ValueError(f'Wrong width for node {n}, level {k + 1}')
    return torch.cat([pieces[n, k] for k in range(len(layout.lengths))
                      for n in range(2**layout.depth(k), 2**(layout.depth(k)+1))], dim=1)


class Stage(nn.Module):
    def __init__(self, base, depth, layout, variant):
        super().__init__()
        self.layout = layout
        self.depth = depth
        blocks = base.transformer.blocks
        stride = len(blocks)//3
        self.blocks = blocks if variant == 'v1' else blocks[depth*stride:(depth+1)*stride]
        self.wte = base.transformer.wte
        self.wle = base.transformer.wle
        self.norm = base.transformer.ln_f
        self.selective_fp32 = base.selective_fp32
        self.flex = base.use_flex_attention
        self.heads = nn.ModuleDict()
        self.mask_cache = {}
        for k in layout.levels(2**depth):
            if k == 0:
                continue
            self.heads[str(k)] = base.lm_heads[k-1]
            for name in ('cos','sin'):
                self.register_buffer(f'{name}_{k}', getattr(base, f'rope_{name}_gen_{k-1}'),
                                     persistent=False)

    def apply_levels(self, node, prefix, items):
        """One prefix + independent same-level windows belonging to this node only."""
        hidden = [self.wte(prefix)]
        cosines, sines, labels = [], [], [-1]
        for k, x in items:
            a,b = self.layout.span(node, self.layout.lengths[k])
            hidden.append(self.wte(x) + self.wle.weight[k-1])
            for name, result in [('cos', cosines), ('sin', sines)]:
                table = getattr(self, f'{name}_{k}')
                if not result:
                    result.append(table[:1])
                result.append(table[1+a:1+b])
            labels.extend([k]*(b-a))
        x = torch.cat(hidden, 1)
        rope = (torch.cat(cosines), torch.cat(sines))
        key = (node, tuple(k for k,_ in items), x.device, self.flex)
        if key not in self.mask_cache:
            group = torch.tensor(labels, device=x.device)
            length = len(labels)
            def visible(b, h, q, kv):
                return (kv == 0) | (group[q.clamp(max=length-1)] == group[kv.clamp(max=length-1)])
            if self.flex:
                from torch.nn.attention.flex_attention import create_block_mask
                mask = create_block_mask(visible, None, None, length, length, device=str(x.device))
            else:
                pos = torch.arange(length, device=x.device)
                mask = visible(None, None, pos[:, None], pos[None, :])
            self.mask_cache[key] = mask
        mask = self.mask_cache[key]
        for block in self.blocks:
            x = block(x, rope_cos_sin=rope, **({'block_mask': mask} if self.flex else {'attn_mask': mask}))
        chunks = self.norm(x[:, 1:]).split([v.shape[1] for _,v in items], dim=1)
        return [self.heads[str(k)](chunk) for (k,_),chunk in zip(items,chunks)]

    def conditioning(self, vq, node, history):
        """Coroutine: yield conditioning for each prediction, receive its local IDs.

        Ancestor residuals are reconstructed at their native spatial extent before
        cropping. Internal boundary padding/interpolation only ever sees local IDs.
        """
        layout = self.layout
        batch = history[0].shape[0]
        device = history[0].device
        full = layout.lengths[-1]
        canvas = torch.zeros(batch, full, vq.embed_dim, device=device)
        previous = 1
        for k in range(layout.levels(node)[-1]+1):
            owner = layout.ancestor(node, k)
            start, end = layout.span(owner, full)
            if owner != previous:
                offset = layout.span(previous, full)[0]
                canvas = canvas[:, start-offset:end-offset].contiguous()
                previous = owner
            if k and owner == node:
                with self.reconstruction_context(device):
                    x = F.interpolate(canvas.transpose(1, 2), size=layout.width(node,k),
                                      mode='area').transpose(1,2)
                ids = yield k, x
            else:
                ids = history[k]
            if k == layout.levels(node)[-1]:
                return
            with self.reconstruction_context(device):
                emb = vq.embeddings[k](ids)
                residual = vq._up_to_full(emb, k, end-start)
                canvas = canvas + vq._apply_quant_resi(residual, k)

    def reconstruction_context(self, device):
        return torch.autocast(device.type, enabled=False) if self.selective_fp32 else nullcontext()

    def run_node(self, vq, node, prefix, history, *, teacher=None, seed=0, sampling=None, timings=None):
        """history[k] contains the entire ancestor slice for level k (root includes L1)."""
        import time
        device = prefix.device
        def stamp():
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            return time.perf_counter()
        if self.depth != node.bit_length()-1:
            raise ValueError('Wrong stage shard')
        generator = torch.Generator(device='cpu').manual_seed((seed + 1000003*node) % (2**63-1))
        stream = self.conditioning(vq, node, history)
        started = stamp() if timings is not None else 0
        item = next(stream)
        inputs, outputs = [], {}
        while True:
            if timings is not None:
                timings['reconstruction_s'] += stamp()-started
            k,x = item
            if teacher is None:
                logits, = self.apply_levels(node, prefix, [item])
                ids = sample(logits, generator, **sampling)
            else:
                inputs.append(item)
                ids = teacher[k]
            outputs[k] = ids
            started = stamp() if timings is not None else 0
            try:
                item = stream.send(ids)
            except StopIteration:
                break
        if teacher is None:
            return outputs
        return dict(zip(outputs, self.apply_levels(node, prefix, inputs)))


def sample(logits, generator, temperature=1., top_k=0, top_p=1.):
    torch._assert_async(torch.isfinite(logits).all(), 'Nonfinite tree sampling logits')
    if temperature == 0:
        return logits.argmax(-1)
    scores = logits.float()/temperature
    if top_k:
        scores = scores.masked_fill(scores < scores.topk(top_k).values[..., -1:], -torch.inf)
    if top_p < 1:
        ordered, idx = scores.sort(descending=True)
        probs = ordered.softmax(-1)
        ordered = ordered.masked_fill(probs.cumsum(-1)-probs > top_p, -torch.inf)
        scores = torch.empty_like(scores).scatter_(-1, idx, ordered)
    # Node-local CPU uniforms give identical random draws across placements.
    u = torch.rand(scores.shape[:-1]+(1,), generator=generator).to(scores.device)
    cdf = scores.softmax(-1).cumsum(-1).contiguous()
    return torch.searchsorted(cdf, u, right=True).squeeze(-1).clamp_max(scores.size(-1)-1)


class TreeNCM(nn.Module):
    def __init__(self, frozen, config):
        super().__init__()
        base = NextConceptTransformer(frozen, config)
        variant = config.tree.variant
        if variant not in ('v1','v2') or (variant == 'v2' and len(base.transformer.blocks)%3):
            raise ValueError('Expected v1 or v2 with evenly divisible block count')
        if (base.prefix_len != 1 or not base.use_rope or not config.use_level_encoding
                or base.use_ctx_encoder or base.query_level0 or base.use_post_upsample_conv):
            raise ValueError('Tree generation requires the TinyStories prefix, level encoding and RoPE')
        self.layout = Layout(tuple(base.levels), config.tree.root_end, config.tree.branch_end)
        self.stages = nn.ModuleList(Stage(base,d,self.layout,variant) for d in range(3))
        self.selective_fp32 = base.selective_fp32
        self.frozen = (frozen,)  # Keep the existing tokenizer outside the optimizer and checkpoint.
        self.prefix_len = 1

    def _teacher_inputs(self, codes):
        layout = self.layout
        parts = codes.split(layout.lengths, dim=1)
        vq = self.frozen[0].vq
        full = layout.lengths[-1]
        canvases = {1: torch.zeros(len(codes), full, vq.embed_dim, device=codes.device)}
        inputs = {}
        for node in range(1, 8):
            stage = self.stages[node.bit_length() - 1]
            canvas = canvases.pop(node)
            levels = layout.levels(node)
            inputs[node] = []
            with stage.reconstruction_context(codes.device):
                for k in levels:
                    a, b = layout.span(node, layout.lengths[k])
                    if k:
                        x = F.interpolate(canvas.transpose(1, 2), size=b-a, mode='area')
                        inputs[node].append((k, x.transpose(1, 2)))
                    if k < len(parts) - 1:
                        emb = vq.embeddings[k](parts[k][:, a:b])
                        residual = vq._up_to_full(emb, k, canvas.shape[1])
                        canvas = canvas + vq._apply_quant_resi(residual, k)
            if node < 4:
                offset = layout.span(node, full)[0]
                for child in (2*node, 2*node+1):
                    a, b = layout.span(child, full)
                    canvases[child] = canvas[:, a-offset:b-offset].contiguous()
        return inputs

    def _teacher_group(self, nodes, prefix, inputs):
        # Each batch row belongs to one node. Padding cannot be a visible key.
        stage = self.stages[nodes[0].bit_length() - 1]
        rows, cosines, sines, labels = [], [], [], []
        batch = len(prefix)
        for node in nodes:
            owner = self.stages[node.bit_length() - 1]
            hidden = [prefix]
            levels = [-1]
            cos, sin = [], []
            for k, x in inputs[node]:
                a, b = self.layout.span(node, self.layout.lengths[k])
                hidden.append(owner.wte(x) + owner.wle.weight[k-1])
                levels.extend([k] * (b-a))
                for name, pieces in [('cos', cos), ('sin', sin)]:
                    table = getattr(owner, f'{name}_{k}')
                    if not pieces:
                        pieces.append(table[:1])
                    pieces.append(table[1+a:1+b])
            rows.append(torch.cat(hidden, 1))
            labels.append(levels)
            cosines.append(torch.cat(cos))
            sines.append(torch.cat(sin))
        width = max(map(len, labels))
        def padded(values):
            return torch.cat([F.pad(value, (0, 0, 0, width-value.size(-2))) for value in values])
        x = padded(rows)
        def rotations(values):
            return padded([v.expand(batch, 1, -1, -1) for v in values])
        rope = rotations(cosines), rotations(sines)
        key = ('teacher', nodes, x.device, batch, stage.flex)
        if key not in stage.mask_cache:
            tags = torch.tensor([row + [-2]*(width-len(row)) for row in labels], device=x.device)
            if stage.flex:
                from torch.nn.attention.flex_attention import create_block_mask
                def visible(b, h, q, kv):
                    row = b // batch
                    return (kv == 0) | (tags[row, q.clamp(max=width-1)] == tags[row, kv.clamp(max=width-1)])
                mask = create_block_mask(visible, len(nodes)*batch, None, width, width, device=str(x.device))
            else:
                mask = tags[:, :, None] == tags[:, None, :]
                mask[:, :, 0] = True
                mask = mask.repeat_interleave(batch, dim=0).unsqueeze(1)
            stage.mask_cache[key] = mask
        mask = stage.mask_cache[key]
        for block in stage.blocks:
            x = block(x, rope_cos_sin=rope, **({'block_mask': mask} if stage.flex else {'attn_mask': mask}))
        logits = {}
        for node, row in zip(nodes, x.split(batch)):
            owner = self.stages[node.bit_length() - 1]
            offset = 1
            for k, value in inputs[node]:
                end = offset + value.shape[1]
                logits[node, k] = owner.heads[str(k)](owner.norm(row[:, offset:end]))
                offset = end
        return logits

    def forward(self, codes, prefix_ids):
        layout = self.layout
        inputs = self._teacher_inputs(codes)
        prefix = self.stages[0].wte(self.frozen[0].encoder.wte(prefix_ids))
        shared = self.stages[0].blocks is self.stages[1].blocks
        groups = (tuple(range(1, 8)),) if shared else ((1,), (2, 3), (4, 5, 6, 7))
        logits = {}
        for nodes in groups:
            logits.update(self._teacher_group(nodes, prefix, inputs))
        return torch.cat([logits[n,k] for k in range(1,len(layout.lengths))
                          for n in range(2**layout.depth(k),2**(layout.depth(k)+1))], 1)

    @torch.no_grad()
    def generate(self, idx, prefix_tokens, *, seed=None, **sampling):
        if seed is None:
            seed = int(torch.randint(2**31, ()).item())
        frozen, = self.frozen
        prefix = frozen.encoder.wte(prefix_tokens)
        pieces = {(1,0): idx}
        for n in range(1,8):
            history = {k: pieces[self.layout.ancestor(n,k), k]
                       for k in range(max(1, self.layout.levels(n)[0]))}
            result = self.stages[n.bit_length()-1].run_node(
                frozen.vq,n,prefix,history,seed=seed,sampling=sampling)
            pieces.update({(n,k): ids for k,ids in result.items()})
        return merge_levels(self.layout,pieces)

    def entry_blocks(self):
        return list(dict.fromkeys(stage.blocks[0] for stage in self.stages))

    def active_counts(self):
        # Per prediction: one code head, projection, level embeddings, final norm and block stack.
        return {k+1: sum(p.numel() for module in (s.blocks,s.wte,s.wle,s.norm,s.heads[str(k)])
                          for p in module.parameters())
                for s in self.stages for k in self.layout.levels(2**s.depth) if k}


def build_ncm(frozen, config):
    return TreeNCM(frozen,config) if config.get('tree') else NextConceptTransformer(frozen,config)
