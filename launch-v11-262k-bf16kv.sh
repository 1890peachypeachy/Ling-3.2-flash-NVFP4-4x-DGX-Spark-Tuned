#!/usr/bin/env bash
# launch-v11-262k-bf16kv.sh <0|1|2|3>: Tuned v11 production profile for 4x DGX Spark (GB10).
#
# Profile highlights (see docs/HILLCLIMB.md for full A/B ledger):
#   - 1,745.6 tok/s cold prefill (3.67x upstream ~475 tok/s) via L2-resident MAX_BATCHED=4096 + 200G dual-HCA RoCE
#   - 0.52s warm multi-turn TTFT (87-93.6% live prefix hit rate) via 1,024-token aligned KDA/MLA blocks
#   - 41.8 tok/s C1 mean, 91.4 tok/s C4 (0.33s TTFT), 130.4 tok/s C8, 187.7 tok/s C16
#   - 1,384,588 BF16 KV tokens (5.28x full 262K concurrency)
#   - 100% lossless FP32 KDA recurrent state + BF16 KV + native 262K RoPE (no YaRN, no 133K bf16-SSM drift)
#
# Export NODE_IPS, MODEL_DIR, IB_HCA, NET_IF, FABRIC_CIDR (and optional PORT / SERVED_MODEL_NAME) on all 4 nodes.
# Launch workers first (3, 2, 1), then head (0) last.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

export KVDTYPE="${KVDTYPE:-auto}"
export MAXLEN="${MAXLEN:-262144}"
export HF_OVERRIDES="${HF_OVERRIDES:-}"
export GMU="${GMU:-0.84}"
export SEQS="${SEQS:-16}"
export MAX_BATCHED="${MAX_BATCHED:-4096}"
export MTP="${MTP:-2}"
export EP="${EP:-0}"
export EXTRA_DOCKER_ENV="${EXTRA_DOCKER_ENV:--e BAILING_FLASHKDA=0}"
export VLLM_EXTRA="${VLLM_EXTRA:---enable-prefix-caching --async-scheduling --enable-mamba-shared-prefix-checkpoint --compilation-config {\"pass_config\":{\"fuse_mla_dual_rms_norm\":true,\"fuse_rope_kvcache_cat_mla\":true,\"fuse_attn_quant\":true}}}"

exec "$HERE/launch-tp4.sh" "$@"
