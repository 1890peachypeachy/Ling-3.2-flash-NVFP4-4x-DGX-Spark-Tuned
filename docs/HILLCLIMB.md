# Hill-Climb Log: Ling-3.2-flash NVFP4 on 4× DGX Spark (GB10)

Every iteration below was measured on the same 4× DGX Spark (GB10 `sm_121`, 128 GB unified memory each, 200G dual-HCA ConnectX-7 RoCE v2 over a lossless PFC switch) using the pinned vLLM nightly `vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219` and [`Tech2wild/Ling-3.2-flash-NVFP4`](https://huggingface.co/Tech2wild/Ling-3.2-flash-NVFP4) (base recipe: [`tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark`](https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark)).

All runs from `v2` onward were benchmarked with [`bench/hc_bench.py`](../bench/hc_bench.py):
- **Quality gates:** deterministic arithmetic (`17 * 23 = 391`) + function tool call (`get_weather`), plus multi-step reasoning (`enable_thinking=true`) and 34K needle-in-a-haystack spot checks.
- **C1 decode:** 4 prompt types (`code`, `json`, `math`, `explain`), 256 output tokens, MTP acceptance read from `/metrics`.
- **Prefill + Prefix Cache:** 18,798-token salted cold prompt (`PF16K` cold) followed immediately by a multi-turn follow-up (`warm`).
- **Concurrency:** `C=4, 8, 16, 32` simultaneous streams, 192 output tokens each.

---

## Full Iteration Ledger (`v0` → `v11`)

| Iter | Key Config Changes | C1 Mean | 18.8K Cold PF | 18.8K Warm TTFT | C=4 | C=8 | C=16 | C=32 | KV Pool | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Upstream** | Stock `launch-tp4-1m-fp8kv.sh`: 1×HCA, `SEQS=8`, `BATCH=8192`, `MTP=3`, FP8 KV 1M | `32.3` | `~475 tok/s` | uncached | `64.4` | `82.3–97.7` | — | — | `1.78M` (FP8) | Baseline |
| **v0** | `+ --enable-prefix-caching`, `SEQS=16`, `BATCH=2048`, 1×HCA, `MTP=3` | `40.5` *(code)* | `895 tok/s` *(8.4K)* | `0.52s` | `69.7` | `103.0` | — | — | `1.81M` (FP8) | Initial bring-up |
| **v1** | Dual-HCA 200G + `TC=106`/`SL=3`/4ch, `SEQS=32`, `BATCH=8192`, `GMU=0.82`, `MTP=4` | `37.9` *(code)* | `1,627 tok/s` *(8.4K)* | `0.52s` | `68.0` | `95.6` | `132.9` | — | `1.61M` (FP8) | **Split:** keep 200G/SEQS/BATCH, **reject `MTP=4`** (-3 to -7% decode) |
| **v2 (ctrl)** | `v1` levers with `MTP=3` restored (standardized `hc_bench.py` baseline) | `30.9` | `1,145 tok/s` (`16.42s`) | `0.73s` | `64.6` | `97.3` | `146.7` | `167.6` | `1.61M` (FP8) | Control |
| **v3a** | `+ --async-scheduling`, `--enable-mamba-shared-prefix-checkpoint`, `BATCH=16384`, `SEQS=64`, `GMU=0.82` | — | — | — | — | — | — | — | `4.67 GiB < 6.09 GiB` | **OOM at KV plan** (fell 1.42 GiB short of 1M KV) |
| **v3b** | Same as `v3a` with `GMU=0.84`, `SEQS=48` | `41.6` | `1,574 tok/s` (`11.95s`) | `0.85s` | `84.7` | `119.3` | `165.3` | `177.6` | `1.39M` (FP8) | **KEPT** (+12% to +37% across every metric) |
| **v4** | `v3b` + `EP=1` (`--enable-expert-parallel`, 128 whole experts/rank) | `37.7` | `1,611 tok/s` (`11.67s`) | `0.53s` | `74.7` | `113.6` | `152.0` | `162.5` | `1.35M` (FP8) | **REJECTED** (-5% to -12% decode from 512-expert load imbalance) |
| **v5** | `v3b` + `--mamba-ssm-cache-dtype bfloat16` + MLA `pass_config` fusions | **`42.8`** | `1,572 tok/s` (`11.96s`) | **`0.50s`** | `86.2` | `116.2` | `161.6` | `224.2` | `1.78M` (FP8) | **KEPT** (+26% C32, 4.8× lower C32 TTFT; 34K needle PASS in `22.52s`) |
| **v6** | `v5` + `FP8FIX_MLA_BLOCK_N=32`, `FP8FIX_MLA_NUM_STAGES=2` | — | — | — | — | — | — | — | — | **REJECTED** (`OutOfResources`: `102,400 B > 101,376 B` GB10 smem) |
| **v7** | `v5` + `MTP=2` (cuts 19%-accept pos-2 verify overhead by 25%/step) | `41.8` | `1,571 tok/s` (`11.97s`) | `0.51s` | `92.7` | `132.5` | `188.2` | `246.3` | `1.87M` (FP8) | **KEPT** (+8–17% C4–C32, -33–35% TTFT) |
| **v8** | `v7` + `KVDTYPE=auto` (BF16 KV, `num_stages=2` MLA), `MAXLEN=262144`, no YaRN | `42.6` | `1,465 tok/s` (`12.83s`) | `0.52s` | **`93.3`** | `128.9` | `185.6` | **`252.6`** | `993K` (BF16) | **KEPT** (halved block size `2048→1024`; **+20.3% live decode** overnight) |
| **v9** | `v8` + `--moe-backend b12x` | — | — | — | — | — | — | — | — | **REJECTED** (`B12xExperts` lacks `MoEActivation.SWIGLUSTEP`) |
| **v10b** | `v8` + custom `bailing_moe_v3.py` patch wiring vLLM's built-in `torch.ops._flashkda_C.fwd` (Moonshot FlashKDA) | `41.7` | `1,586 tok/s` (`11.85s`) | `0.50s` | `85.9` | **`133.0`** | **`188.2`** | `246.7` | `1.05M` (BF16) | **Experimental** (34K needle PASS `21.41s`; later looped at 133K live) |
| **`v11` (LIVE)** | **FP32 KDA SSM + stock Triton `chunk_kda` (`BAILING_FLASHKDA=0`), `SEQS=16`, `MAX_BATCHED=4096`, BF16 KV 262K, `MTP=2`, 200G dual-HCA, `--async-scheduling`, MLA fusions** | **`41.8`** | **`1,745.6 tok/s` (`10.77s`)** | **`0.52s`** | **`91.4`** (`0.33s`) | **`130.4`** (`0.64s`) | **`187.7`** (`0.82s`) | `179.4` *(queued >16)* | **`1.38M` (BF16)** | **PRODUCTION CHAMPION** |

---

## Key Production Findings (Real Multi-Agent Telemetry)

### 1. Overnight Production Comparison (`v7` FP8 KV 1M vs `v8` BF16 KV 262K)
Over 6.5 hours of live multi-turn agent traffic (294 turns, 23.4M prompt tokens, **79.7K avg prompt length**):
- **Step latency (ITL):** dropped from `108.8 ms/step` (`v7` @ 33.3K avg) → **`92.4 ms/step`** (`v8` @ 79.7K avg) — **15.1% faster per step despite 2.4× longer contexts**.
- **Effective per-stream decode:** jumped from `20.7 tok/s` → **`24.9 tok/s` (+20.3%)** thanks to `num_stages=2` BF16 MLA decode.
- **Prefix cache hit rate:** rose from `92.6%` (`2,048`-tok blocks) → **`93.6%`** (`21.95M / 23.45M` tokens with `1,024`-tok blocks).
- **MTP=2 acceptance:** rose from `81.3% / 43.4%` (`2.25` len) → **`84.2% / 45.5%` (`2.30` len)** with native 262K RoPE + BF16 KV.

### 2. Why We Reverted `bf16` KDA SSM & FlashKDA After Live 133K Testing
Both `--mamba-ssm-cache-dtype bfloat16` and Moonshot's FlashKDA (`SharedStorageK2::state_acc` in `cutlass::bfloat16_t`) passed short quality gates and 34K needle-in-a-haystack checks cleanly. However, during a live multi-agent session at **~133K context**, `/metrics` caught a textbook repetition loop:
- Position-0 MTP acceptance pinned at **`1.000` (100.0%) for 80 consecutive seconds** on a single 133K-token request.
- Root cause: KDA updates its `128×128` recurrent state matrix on every token; 7-bit `bf16` mantissa accumulation over >100K recurrent steps can drift into a repetitive attractor.
- Returning to **FP32 KDA recurrent state** (`mamba_ssm_cache_dtype=auto`) + stock Triton `chunk_kda` eliminated the drift completely.

### 3. Why `MAX_BATCHED=4096` Beat `16384` on GB10 Prefill
With 5–7 live concurrent agents (~80–105K context each), `MAX_BATCHED=16384` caused ~7-second decode stutters (`89.9 → 25.8 tok/s`) whenever one agent ingested a large uncached tool output. Dropping to `MAX_BATCHED=4096` + `SEQS=16`:
1. Cut max decode-stall per chunk by **4×**.
2. Kept prefill activation tiles **L2-cache resident** on GB10, lifting 18.8K cold prefill to our **all-time record `1,745.6 tok/s`** (`10.77s`, **3.67× upstream**).
3. Freed ~2.5 GiB of workspace/graph RAM, expanding the BF16 KV pool to **`1,384,588` tokens (`5.28×` 262K)**.

---

## Iteration 12: `sparknet v0.6.0` One-Shot RoCE Collectives (Ported from `spark-ergo`)

Ported [`christopherowen/dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (`sparknet v0.6.0`) via a minimal `vllm.general_plugins` hook (`docker/ling32_sparknet/__init__.py`) inspired by [`mjjjjaazing/spark-ergo`](https://github.com/mjjjjaazing/spark-ergo):

| Iter | Key Config Changes | C1 Mean | 18.8K Cold PF | 18.8K Warm TTFT | C=4 | C=8 | C=16 | KV Pool | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **v12a** | `VLLM_USE_RUST_FRONTEND=1` + `sparknet` | — | — | — | — | — | — | — | **REJECTED** (`RustFrontend` exits at startup on `eff4de9`) |
| **v12b** | `sparknet` `SPARKNET_ROCE_TOPOLOGY=ring4` (2-hop relay), `2 MiB` dispatch cap | `36.9` | `1,659 tok/s` | `0.64s` | `80.3` | `116.7` | `132.5` | `1.51M` | **REJECTED** (-11% to -29%: 2-hop software relay on switched fabric) |
| **`v12c` (LIVE)** | **`sparknet` `SPARKNET_ROCE_TOPOLOGY=direct` (1-hop switched all-to-all), `TC=106`, `256 KB` AR/AG cap + subnet-aware dual-rail PyNCCL** | **`47.6`** *(JSON `50.3`!)* | **`1,758.6 tok/s`** (`10.69s`) | **`0.54s`** | **`101.0`** (`0.31s`) | **`141.2`** (`0.56s`) | **`184.1`** (`0.76s`) | **`1.49M`** (`5.69×`) | **NEW PRODUCTION CHAMPION (+14.1% C1, +10.5% C4, +8.3% C8 vs v11; +47.5% C1 & 3.70× PF vs upstream)** |
