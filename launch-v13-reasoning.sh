#!/usr/bin/env bash
# launch-v13-reasoning.sh <0|1|2|3>: Production v12c champion (v11 + sparknet v0.6.0 1-hop switched direct RoCE).
# Build image first on all 4 nodes: docker build -f docker/Dockerfile.sparknet -t ling32-vllm:v12-sparknet docker/
# Export NODE_IPS, MODEL_DIR, IB_HCA, NET_IF, FABRIC_CIDR, SPARKNET_ROCE_SUBNETS on all 4 nodes.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

export IMAGE="${IMAGE:-ling32-vllm:v12-sparknet}"
export KVDTYPE="${KVDTYPE:-auto}"
export MAXLEN="${MAXLEN:-262144}"
export HF_OVERRIDES="${HF_OVERRIDES:-}"
export GMU="${GMU:-0.84}"
export SEQS="${SEQS:-16}"
export MAX_BATCHED="${MAX_BATCHED:-4096}"
export MTP="${MTP:-2}"
export EP="${EP:-0}"
SPARKNET_ROCE_SUBNETS="${SPARKNET_ROCE_SUBNETS:-}"
SUBNET_ENV=""
[ -n "$SPARKNET_ROCE_SUBNETS" ] && SUBNET_ENV="-e SPARKNET_ROCE_SUBNETS=$SPARKNET_ROCE_SUBNETS"

export EXTRA_DOCKER_ENV="-v $HERE/patches/patched/protocol.py:/usr/local/lib/python3.14/dist-packages/vllm/entrypoints/openai/chat_completion/protocol.py:ro -e VLLM_REASONING_EFFORT_BUDGETS=minimal:512,low:1024,medium:2048,high:4096,xhigh:16384 -e BAILING_FLASHKDA=0 -e VLLM_USE_RUST_FRONTEND=0 -e LING32_SPARKNET=1 -e SPARKNET_ROCE_TOPOLOGY=direct -e SPARKNET_TRANSPORT=oneshot-switched -e SPARKNET_ROCE_HCA=${IB_HCA:-rocep1s0f1,roceP2p1s0f1} -e SPARKNET_ROCE_TRAFFIC_CLASS=106 -e SPARKNET_ROCE_PROXY_CPU=fast -e SPARKNET_ROCE_TIMEOUT_MS=30000 -e SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=524288 -e SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=262144 -e SPARKNET_ROCE_ALLGATHER_MAX_BYTES=262144 $SUBNET_ENV -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_ALGO=Ring -e NCCL_PROTO=^LL128 -e NCCL_BUFFSIZE=4194304 -e NCCL_P2P_NET_CHUNKSIZE=524288 -e NCCL_NCHANNELS_PER_NET_PEER=2"
export VLLM_EXTRA="${VLLM_EXTRA:---enable-prefix-caching --async-scheduling --enable-mamba-shared-prefix-checkpoint --compilation-config {\"pass_config\":{\"fuse_mla_dual_rms_norm\":true,\"fuse_rope_kvcache_cat_mla\":true,\"fuse_attn_quant\":true}}}"

export REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"\\n\\nI should stop thinking and answer directly now.\\n</think>"}'

exec "$HERE/launch-tp4.sh" "$@"
