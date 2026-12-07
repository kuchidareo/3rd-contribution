# Tree NCM on TinyStories

Use [notebook 4](../notebooks/04_tree_ncm_kaggle.ipynb) after pushing this code
to the repository revision selected in the clone cell. Enable GPU and Internet. Attach
the same prepared data, code cache and frozen tokenizer used by notebook 2. Enter
your small AR and shared NCM files or unpacked Kaggle Model directories in
`CHECKPOINTS`. Select `TRAIN_VARIANTS = ['v1']` or `['v2']` for separate sessions.
Attach a previous training output and set `RESUME[variant]` to its latest.pt to
continue. Keep best.pt alongside latest.pt. To evaluate saved models, select an
empty training list and set all four checkpoint paths. Choose a new work folder
when changing the logical tree.

The small training profile supplies the original seed, global batch 64, microbatch
2, 100-step warmup, 50,000-update ceiling, optimizer, corruption rates and loss
exponent. Notebook 2's monitoring settings apply, including early stopping and
saving every 100 updates. Both variants initialize the generator from scratch.
Each training example uses the same clean target IDs and corrupted conditioning
IDs as the shared generator. Each predicted token retains its original level
weight after reassembling logits. For the default level schedule the root predicts
3 levels, each branch 4 and each leaf 4. The empirical prior supplies level 1.

## What crosses a boundary

Heap indices 1, 2–3 and 4–7 identify the root, halves and quarters. At a level
of width L, node i (zero-based within a depth of N nodes) owns positions
`[floor(i*L/N), floor((i+1)*L/N))`. The same rule on the finest grid defines
the latent canvas. A child reconstructs parent contributions at each ancestor's
own width, crops the cumulative canvas, then interpolates and applies residual
convolutions inside its own interval. The root still uses the trained level-1
upsampler. The wire message contains the history on that ancestor path. A child
never receives another branch's IDs. Full-sequence decoding merges every predicted
slice in level and spatial order and runs the existing global VQ reconstruction
and text decoder once.

During training, the model packs the levels **of one node** together. Dense and
Flex attention use the same visibility predicate. A target sees only its local
same-level positions and the EOS prefix. The prefix attends to itself. Absolute
positions within each VQ level index the original RoPE tables, including the
offsets of right-hand regions. During generation, a node predicts one local level
at a time using the same conditioning generator. v1 shares the six blocks at all
depths. v2 assigns two blocks to each depth. Input projection, level embeddings
and final normalization are shared; output heads remain level-specific.

## Four-model comparison

Notebook 4 evaluates all selected checkpoints on three seeds, 128 samples per seed
and generation batch four by default. These are evaluation settings. It uses
the existing GPT-2-large scorer, synchronized timing and sample files. The
CSV includes checkpoint step, text-position exposure, parameter counts, quality,
latency, tokens/s and peak allocated GPU bytes. Active generator counts include
the parameter tensors of the modules participating at a predicted level, including
the resident embedding table; the frozen tokenizer is reported separately.
A baseline forward and a tree node forward can have different spatial widths.
Compare wall time as well as forward calls. Check training exposure, scorer revision,
precision and GPU before interpreting quality differences. An independently selected
best checkpoint can be from a different update.

## Deploy an export

The export includes manifest.json, stage0.pt, stage1.pt, stage2.pt and decode.pt.
These are trusted local PyTorch module bundles requiring the matching source revision.
Each stage has its own inference-only VQ reconstruction weights and its EOS prefix.
Leaves at the same depth load the same stage artifact. The decoder bundle contains
the decoder and the frozen operators used for full-sequence reconstruction.
Keep text-vocab.json on the coordinator for decoding token IDs to UTF-8.
Each process loads only the distinct stage/decode files needed by its allocated
tasks. Co-located v1 stages share their block weights in memory. Copy the manifest and those files to its bundle directory. Compare artifact
hashes with the manifest. For a CLI export from a training checkpoint run

```bash
python -m tree_ncm.edge export --config runs/v2/experiment.yaml --checkpoint runs/v2/best.pt --out bundle
```

On each device clone this repository at the training revision, enter
`261119-NCM-replicating/ncm/`, install a compatible PyTorch build for that device
and the project requirements. Copy the generated devices-4.json to all devices.
Set each device's torch device and precision (for example cpu/fp32), URL and
logical task assignments. Task 0 holds the decoder. Device d1 coordinates in
the example. Each remote service is single-slot. Expose it on a trusted private
network or use SSH forwarding with the default loopback bind. For instance, on
devices d2, d3 and d4 respectively run

```bash
python -m tree_ncm.edge serve --bundle bundle --placement devices-4.json --name d2 --port 8091
python -m tree_ncm.edge serve --bundle bundle --placement devices-4.json --name d3 --port 8092
python -m tree_ncm.edge serve --bundle bundle --placement devices-4.json --name d4 --port 8093
```

Forward those ports on d1 to the corresponding remote loopback ports (e.g.
`ssh -N -L 8091:127.0.0.1:8091 user@device2`). Then on d1 run

```bash
python -m tree_ncm.edge run --bundle bundle --placement devices-4.json --seed 42 --batch 1 --out measured-four.json
```

The coordinator executes its assigned nodes locally, samples level 1, releases
children as soon as the parent completes, and relays ancestor IDs to remote workers.
Requests and replies carry little-endian uint16 IDs with a length-prefixed JSON
header. The decoder receives the merged codes and returns text-token IDs. The result
contains generated text, code and text IDs, checkpoint identity, assignments, per-task timings
and communication counts. Load measured-four.json in notebook 4's last cell to
compare against the same seed/batch on one device. Each node uses its own seeded
random stream. Different floating-point kernels or precision on heterogeneous devices
can change individual sampled IDs; the comparison reports actual agreement.

## Interpret the simulation

Notebook 4 measures a single-device execution with codec instrumentation, then
estimates latency for one to four configurable placements. Set capacity relative
to the profiled compute device (1.0 is its measured speed), link bandwidth in
megabits/s and RTT in milliseconds. Each remote request/reply costs one RTT plus
body bytes divided by bandwidth plus measured serialization time. Device slots
serialize tasks; separate links and devices can overlap. The model includes prior
sampling and code merge, excludes model loading, and uses shard file bytes as a
planning proxy for memory, without estimating activation memory.
The timeline and critical path include both dependency and device-queue waits.
The default capacities/links are illustrative assumptions, not hardware measurements.

Measured network metrics report application-level ping RTT, request/reply **body**
bytes/messages (excluding HTTP/TCP overhead), CPU serialization/deserialization
and synchronized reconstruction time. Per-task elapsed time also includes compute
and transport. Summing all node durations overstates end-to-end time when nodes
overlap. For comparison with the simulation use measured coordinator latency.
Single-device profiling performs extra local packet serialization to size hypothetical
remote transfers. For generation throughput use the separate uninstrumented benchmark.

The structure builds on [NCM](https://arxiv.org/abs/2610.14162) and its
[official implementation](https://github.com/HazyResearch/ncm). Related approaches
include [PHOTON](https://aclanthology.org/2026.acl-long.1778/) and
[EdgeShard](https://arxiv.org/abs/2405.14371). The tree conditioning and allocation
experiments here are new variants.
