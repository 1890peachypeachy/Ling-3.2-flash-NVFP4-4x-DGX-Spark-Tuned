# Ling-3.2-flash (NVFP4) on 4× NVIDIA DGX Spark — Tuned for Agentic Prefill, Decode & Concurrency

A 12-iteration, A/B-benchmarked performance tuning recipe for serving [inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash) (560B total / 25B active hybrid KDA + MLA MoE) across four NVIDIA DGX Spark (GB10, `sm_121`) nodes using vLLM TP4.

> **Credit & Upstream Foundation**
> This repo builds directly on **Tony D2Wild's (`tonyd2wild`)** groundbreaking work and the DGX Spark RoCE collective community:
> - Upstream recipe, GB10 patches, and NVFP4 converter: **[tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark](https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark)** (base commit `c61526e`)
> - NVFP4 weights: **[Tech2wild/Ling-3.2-flash-NVFP4](https://huggingface.co/Tech2wild/Ling-3.2-flash-NVFP4)** (`331.5 GB`, routed experts NVFP4A16, rest byte-identical FP8, MTP enabled)
> - Sibling GB10 FP8-KV & allocator patches: **[tonyd2wild/Ling-3.2-air-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Ling-3.2-air-NVFP4-DGX-Spark)**
> - One-shot RoCE collectives (`sparknet v0.6.0`): **[christopherowen/dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking)** (adapted via **[mjjjjaazing/spark-ergo](https://github.com/mjjjjaazing/spark-ergo)**)
>
> All weight quantization and the three core GB10 vLLM patches (`fp8_nvfp4a16.patch`, `triton_decode_attention.patch`, `extensible_kv_cache.patch`) come from Tony's repo. Our contribution is a 12-iteration hill-climb targeting real-world multi-turn agentic workloads (prefill speed, hybrid KDA prefix caching, decode throughput, one-shot RoCE collectives, concurrency scaling, and long-context stability at 100K+ tokens).

---

## Headline Speedups (Upstream Baseline → Tuned `v12c` Champion)

| Metric | Upstream Recipe (`1M FP8 KV, SEQS=8, MTP=3`) | Tuned `v11` (PyNCCL) | **Tuned `v12c` (`sparknet` Direct One-Shot RoCE)** | Speedup vs Upstream |
|---|---:|---:|---:|---|
| **Cold Prefill (18.8K prompt)** | `~475 tok/s` | `1,745.6 tok/s` (`10.77s`) | **`1,758.6 tok/s`** (`10.69s` TTFT) | **3.70× faster** |
| **Warm Multi-Turn TTFT (18.8K)** | uncached (`~40s`) | `0.52s` TTFT | **`0.54s` TTFT** (`1,024`-token KDA/MLA blocks) | **~74× faster** |
| **Single-Stream Mean (4 types)** | `32.3 tok/s` | `41.8 tok/s` | **`47.6 tok/s`** (JSON **`50.3`**, Math `48.2`, Explain `46.5`, Code `45.6`) | **+47.5%** (`+14.1%` vs `v11`) |
| **4 Concurrent Streams** | `64.4 tok/s` | `91.4 tok/s` | **`101.0 tok/s`** (`25.3 tok/s`/stream, **`0.31s` TTFT**) | **+56.8%** (`+10.5%` vs `v11`) |
| **8 Concurrent Streams** | `82.3–97.7 tok/s` | `130.4 tok/s` | **`141.2 tok/s`** (`17.6 tok/s`/stream, **`0.56s` TTFT**) | **+44.5% to +71.6%** (`+8.3%` vs `v11`) |
| **16 Concurrent Streams** | capped at 8 | `187.7 tok/s` | **`184.1 tok/s`** (`11.5 tok/s`/stream, **`0.76s` TTFT**) | **2× concurrency** |
| **BF16 KV Cache Pool** | `775K` tokens | `1,384,588` tokens | **`1,490,887` tokens** (`5.69×` full 262K concurrency) | **+92.4% KV capacity** |
| **Precision & Stability** | FP32 SSM | FP32 SSM + BF16 KV | **100% Lossless FP32 KDA SSM + BF16 KV + Native 262K RoPE** | Zero `bf16` drift @ 133K+ |

---

## What Actually Moved the Needle (Summary of 12 Iterations)

Full per-iteration data, raw logs, and rejected experiments are in **[docs/HILLCLIMB.md](docs/HILLCLIMB.md)**.

### Kept (Verified Wins)
1. **Dual-HCA 200G Lossless RoCE (`rocep1s0f1,roceP2p1s0f1`, `NCCL_IB_TC=106`, `NCCL_IB_SL=3`, 4 channels):** Unlocks both PCIe Gen5 x4 ConnectX-7 halves (~196 Gb/s RDMA) with DSCP 26 / PFC TC3 lossless flow control.
2. **`--async-scheduling` + `--enable-prefix-caching` + `--enable-mamba-shared-prefix-checkpoint`:** Massive +22–34% jump across C1–C8 decode and **87–93.6% live prefix cache hit rates** on 33K–80K-token multi-turn agent loops.
3. **Native 262K Context + BF16 KV (`KVDTYPE=auto`, no YaRN):**
   - Avoids GB10's 101 KB shared-memory cap that forces FP8 MLA decode down to `num_stages=1` (BF16 KV runs `num_stages=2` → **+20.3% faster real-world decode** on 80K-token live sessions, `92.4 ms/step` vs `108.8 ms/step`).
   - Halves the aligned KDA/MLA prefix-cache block size from **`2,048` → `1,024` tokens**, cutting uncached tail tokens per turn in half.
4. **`MTP=2` (instead of `MTP=3` or `MTP=4`):** Live telemetry across 150K+ real steps showed `81–84%` acceptance at pos 0, `43–46%` at pos 1, and only `19%` at pos 2. Dropping to `MTP=2` cut verify width by 25%/step, boosting C4–C32 throughput by **+8% to +17%** and cutting TTFT by **33–35%** with negligible C1 delta.
5. **`MAX_BATCHED=4096` + `SEQS=16` (8-Agent Sweet Spot):**
   - Counterintuitively, `MAX_BATCHED=4096` **beat `16384` on cold prefill (`1,745.6` vs `1,571–1,586 tok/s`)** because 4K activation tiles stay L2-resident on GB10 instead of spilling to unified LPDDR5X—while also cutting decode-stutter pauses by 4× when one agent prefills while 5–7 others decode.
   - Right-sizing `SEQS=16` freed ~2.5 GiB of CUDA graph/workspace memory, expanding the BF16 KV pool to **1,384,588 tokens** (`5.28×` 262K) and leaving extra `MemAvail` safety margin.
6. **MLA `pass_config` Graph Fusions:** `fuse_mla_dual_rms_norm`, `fuse_rope_kvcache_cat_mla`, `fuse_attn_quant`.
7. **`sparknet v0.6.0` Direct One-Shot RoCE Collectives (`v12c`, switched 200G fabric):** Installs `christopherowen/dgx-spark-networking` + a minimal `vllm.general_plugins` hook (`docker/ling32_sparknet`) that routes `<=256 KB` decode all-reduces and all-gathers over 1-hop `libibverbs` RDMA (`SPARKNET_ROCE_TOPOLOGY=direct`, `SPARKNET_TRANSPORT=oneshot-switched`, `TC=106`) while keeping large prefill collectives on dual-rail PyNCCL. Delivers **+14.1% C1 (`47.6 tok/s`, JSON `50.3`)**, **+10.5% C4 (`101.0`)**, **+8.3% C8 (`141.2`)**, and **+106K BF16 KV tokens** (`1.49M` total).

### Tested & Rejected (and Why)
- **`SPARKNET_ROCE_TOPOLOGY=ring4` on a switched fabric (`v12b`):** Forces a 2-hop software relay on a 4-node switched RoCE fabric, regressing C1–C8 by `-11% to -29%`. Always use `direct` on switched fabrics (`ring4` is only for switchless direct-cabled rings).
- **`VLLM_USE_RUST_FRONTEND=1` (`v12a`):** Crashes on startup in vLLM nightly `eff4de9` (`Failed frontend proc(s): {'RustFrontend': 1}`). Keep `VLLM_USE_RUST_FRONTEND=0`.
- **`MTP=4`:** Regressed decode `-3% to -7%` across C1–C12 (verify bandwidth outweighs <8% pos-3 acceptance).
- **`EP=1` (`--enable-expert-parallel`):** `+2.3%` prefill, but `-5% to -12%` decode regression across C1–C32 due to 512-expert load imbalance across 4 ranks.
- **`--mamba-ssm-cache-dtype bfloat16` & `FlashKDA` (`torch.ops._flashkda_C.fwd`):** Both boosted benchmarks (FlashKDA hit `1,590 tok/s` on a 34K needle, `bf16` SSM hit `252.6 tok/s` at C32), **but** live production telemetry caught a repetition loop (`1.000` pos-0 MTP acceptance for 80s) at **~133K context** caused by 7-bit mantissa `bf16` KDA recurrent-state accumulation over >100K steps. Reverting to **FP32 KDA SSM + stock Triton `chunk_kda`** with `MAX_BATCHED=4096` eliminated the drift AND beat FlashKDA's cold prefill (`1,745.6` vs `1,586 tok/s`). *(Our FlashKDA patch for `bailing_moe_v3.py` is still included in `patches/bailing_moe_v3_flashkda.patch` as an experimental reference.)*
- **`FP8FIX_MLA_BLOCK_N=32` + `NUM_STAGES=2`:** Still exceeded GB10's `101,376 B` shared-memory limit (`102,400 B` required).
- **`--moe-backend b12x`:** Rejected at startup—`B12xExperts` in this vLLM nightly does not yet implement `MoEActivation.SWIGLUSTEP`.

---

## Quick Start (4× DGX Spark)

### 1. Pull Image & Prepare Tony's GB10 Patches (all 4 nodes)
```bash
docker pull vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219
git clone https://github.com/1890peachypeachy/Ling-3.2-flash-NVFP4-4x-DGX-Spark-Tuned.git
cd Ling-3.2-flash-NVFP4-4x-DGX-Spark-Tuned
./patches/prepare.sh
```

### 2. Stage Weights (331.5 GB)
Download [`Tech2wild/Ling-3.2-flash-NVFP4`](https://huggingface.co/Tech2wild/Ling-3.2-flash-NVFP4) (revision `cbea2ab5feb82efd3488f2e0b3045929c5ad2ab8`) on rank 0 and export read-only over NFS to ranks 1–3 (or keep a local copy on each node).

### 3. Build `ling32-vllm:v12-sparknet` (all 4 nodes, ~25s — optional for `v12c`)
To enable `sparknet v0.6.0` one-shot RoCE collectives (`+14.1%` C1, `+10.5%` C4, `+8.3%` C8), build the thin overlay image on each node:
```bash
docker build -t ling32-vllm:v12-sparknet -f docker/Dockerfile.sparknet docker/
```
*(Skip this step if you prefer the stock vLLM image with `./launch-v11-262k-bf16kv.sh`.)*

### 4. Launch `v12c` (workers 3, 2, 1 first; head 0 last)
Export the same cluster variables on all 4 nodes:
```bash
export NODE_IPS="<head-ip> <worker1-ip> <worker2-ip> <worker3-ip>"
export MODEL_DIR="/var/tmp/models/Ling-3.2-flash-NVFP4"
export IB_HCA="rocep1s0f1,roceP2p1s0f1"      # or single HCA: rocep1s0f0
export NET_IF="enp1s0f1np1"                 # matching netdev
export FABRIC_CIDR="10.0.0.0/22"            # cover both HCA subnets if dual-HCA
export PORT=8888
export SERVED_MODEL_NAME="ling-3.2-flash"   # accepts space-separated aliases

# On ranks 3, 2, 1, then 0:
./launch-v12-sparknet.sh <rank>             # v12c (recommended, requires sparknet image)
# or: ./launch-v11-262k-bf16kv.sh <rank>    # v11 (stock vLLM image, PyNCCL)
```

### 5. Benchmark & Verify
```bash
python3 bench/hc_bench.py http://localhost:8888 my-run ling-3.2-flash
```

Stop all 4 nodes cleanly before relaunching:
```bash
./stop.sh
```

---

## Credits & License
- **Upstream recipe, GB10 patches & NVFP4 weights:** [Tony D2Wild (`tonyd2wild`)](https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark) / [`Tech2wild/Ling-3.2-flash-NVFP4`](https://huggingface.co/Tech2wild/Ling-3.2-flash-NVFP4)
- **One-shot RoCE collectives (`sparknet v0.6.0`):** [christopherowen/dgx-spark-networking](https://github.com/christopherowen/dgx-spark-networking) & [mjjjjaazing/spark-ergo](https://github.com/mjjjjaazing/spark-ergo)
- **Base model:** [inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash) (MIT)
- **FlashKDA kernel:** [MoonshotAI/FlashKDA](https://github.com/MoonshotAI/FlashKDA)
- **Engine:** [vLLM](https://github.com/vllm-project/vllm)

Scripts and docs are MIT (`LICENSE`). Patches in `patches/*.patch` are offered under Apache 2.0 to match vLLM.
