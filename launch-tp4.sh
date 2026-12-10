#!/usr/bin/env bash
# launch-tp4.sh <rank>: Ling-3.2-flash NVFP4 at tensor parallel 4 across four DGX Spark (GB10) nodes.
# Based on tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark (c61526e), extended with:
#   - Dual-HCA 200G lossless RoCE QoS (NCCL_IB_TC=106, NCCL_IB_SL=3, 4 channels)
#   - Configurable SERVED_MODEL_NAME (supports multiple space-separated aliases)
#   - Optional EXTRA_DOCKER_ENV and optional patches/patched/bailing_moe_v3.py mount
#
# Run on every node with the SAME settings: workers first (3, 2, 1), head (0) last.
set -euo pipefail
NODE_RANK="${1:?usage: launch-tp4.sh <0|1|2|3>}"
HERE="$(cd "$(dirname "$0")" && pwd)"

# ---- cluster config (override via environment on all 4 nodes) ----
NODE_IPS="${NODE_IPS:-}"                                       # e.g. "10.0.0.1 10.0.0.2 10.0.0.3 10.0.0.4" (rank 0 = head)
MODEL_DIR="${MODEL_DIR:-$HOME/models/Ling-3.2-flash-NVFP4}"
IB_HCA="${IB_HCA:-rocep1s0f1,roceP2p1s0f1}"                     # Dual-HCA 200G; single-HCA fallback: rocep1s0f0
NET_IF="${NET_IF:-enp1s0f1np1}"                                # Netdev for NCCL/Gloo/TP sockets
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-ling-3.2-flash}"       # Space-separated aliases allowed
# ------------------------------------------------------------------

IMAGE="${IMAGE:-vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219}"
GMU="${GMU:-0.84}"
MAXLEN="${MAXLEN:-262144}"
SEQS="${SEQS:-16}"
MAX_BATCHED="${MAX_BATCHED:-4096}"
KVDTYPE="${KVDTYPE:-auto}"
MTP="${MTP:-2}"
EP="${EP:-0}"
EAGER="${EAGER:-0}"
GROWTH_CAP_GIB="${GROWTH_CAP_GIB-10}"
DEEPGEMM="${DEEPGEMM:-0}"
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-105}"
VLLM_EXTRA="${VLLM_EXTRA:-}"
HF_OVERRIDES="${HF_OVERRIDES:-}"
EXTRA_DOCKER_ENV="${EXTRA_DOCKER_ENV:-}"

# RoCE QoS defaults (DSCP 26 -> TC 106 / SL 3 for lossless PFC; set empty to disable)
NCCL_IB_TC="${NCCL_IB_TC:-106}"
NCCL_IB_SL="${NCCL_IB_SL:-3}"
NCCL_CHANNELS="${NCCL_CHANNELS:-4}"

NAME="${NAME:-vllm_ling32flash}"
MODEL_NAME="Ling-3.2-flash-NVFP4"
MPORT="${MPORT:-29551}"
PORT="${PORT:-8000}"
SITE="/usr/local/lib/python3.14/dist-packages/vllm"
KIT="${KIT:-$HERE/patches/patched}"
CACHE_HOST_PATH="${CACHE_DIR:-/var/tmp/ling32flash-vllm-cache}"

read -r -a IPS <<<"$NODE_IPS"
[ "${#IPS[@]}" -eq 4 ] || { echo "set NODE_IPS to the four link IPs, rank 0 first" >&2; exit 2; }
HEAD_IP="${IPS[0]}"
FABRIC_CIDR="${FABRIC_CIDR:-${HEAD_IP%.*}.0/24}"
case "$NODE_RANK" in
  0)     HOST_IP="${IPS[0]}"; HEADLESS="" ;;
  1|2|3) HOST_IP="${IPS[$NODE_RANK]}"; HEADLESS="--headless" ;;
  *) echo "rank must be 0-3" >&2; exit 2 ;;
esac

# ---- preflight ----
test -f "$MODEL_DIR/config.json" || { echo "MODEL MISSING at $MODEL_DIR" >&2; exit 3; }
test -f "$MODEL_DIR/model-00054-of-00054.safetensors" || { echo "MODEL INCOMPLETE at $MODEL_DIR (shard 54 missing)" >&2; exit 3; }
test -f "$KIT/fp8.py" || { echo "PATCH MISSING: $KIT/fp8.py (run ./patches/prepare.sh)" >&2; exit 3; }
grep -q "ling32flash-nvfp4 patch" "$KIT/fp8.py" || { echo "WRONG fp8.py in $KIT" >&2; exit 3; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "IMAGE MISSING: $IMAGE (docker pull it first)" >&2; exit 3; }
if [ "$NODE_RANK" = 0 ] && ss -ltn "sport = :$PORT" | grep -q LISTEN; then echo "port $PORT busy on the head" >&2; exit 4; fi
if [ "$NODE_RANK" = 0 ] && ss -ltn "sport = :$MPORT" | grep -q LISTEN; then echo "master port $MPORT busy" >&2; exit 4; fi
mkdir -p "$CACHE_HOST_PATH"
docker rm -f "$NAME" 2>/dev/null || true
sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null || true
AVAIL_GB=$(( $(grep MemAvailable /proc/meminfo | awk '{print $2}') / 1048576 ))
[ "$AVAIL_GB" -ge "$MIN_AVAIL_GIB" ] || { echo "MemAvailable ${AVAIL_GB} GiB < ${MIN_AVAIL_GIB} GiB, refusing to boot" >&2; exit 4; }

PATCH_MOUNTS="-v $KIT/fp8.py:$SITE/model_executor/layers/quantization/fp8.py:ro"
[ -f "$KIT/bailing_moe_v3.py" ] && PATCH_MOUNTS="$PATCH_MOUNTS -v $KIT/bailing_moe_v3.py:$SITE/model_executor/models/bailing_moe_v3.py:ro"
GROWTH_ENV=""
if [ -n "$GROWTH_CAP_GIB" ] && [ -f "$KIT/extensible_kv_cache.py" ]; then
  PATCH_MOUNTS="$PATCH_MOUNTS -v $KIT/extensible_kv_cache.py:$SITE/v1/worker/extensible_kv_cache.py:ro"
  GROWTH_ENV="-e FP8FIX_TORCH_GROWTH_GIB=$GROWTH_CAP_GIB"
fi
if [[ "$KVDTYPE" == fp8* ]]; then
  test -f "$KIT/triton_decode_attention.py" || { echo "FP8 KV needs $KIT/triton_decode_attention.py (GB10 smem fix)" >&2; exit 3; }
  PATCH_MOUNTS="$PATCH_MOUNTS -v $KIT/triton_decode_attention.py:$SITE/v1/attention/ops/triton_decode_attention.py:ro"
fi

HF_ARGS=(); [ -n "$HF_OVERRIDES" ] && HF_ARGS=(--hf-overrides "$HF_OVERRIDES")
SPEC_ARGS=(); [ "$MTP" != "0" ] && SPEC_ARGS=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}")
RC_ARGS=(); [ -n "${REASONING_CONFIG:-}" ] && RC_ARGS=(--reasoning-config "$REASONING_CONFIG")
EP_ARGS=""; [ "$EP" = "1" ] && EP_ARGS="--enable-expert-parallel"
EAGER_ARGS=""; [ "$EAGER" = "1" ] && EAGER_ARGS="--enforce-eager"
if [ "$DEEPGEMM" = "1" ]; then
  DG_ENV="-e VLLM_DEEP_GEMM_WARMUP=skip"
else
  DG_ENV="-e VLLM_DEEP_GEMM_WARMUP=skip -e VLLM_MOE_USE_DEEP_GEMM=0 -e VLLM_DISABLED_KERNELS=DeepGemmFp8BlockScaledMMKernel,CutlassFp8BlockScaledMMKernel,FlashInferFp8DeepGEMMDynamicBlockScaledKernel"
fi
QOS_ENV=""
[ -n "$NCCL_IB_TC" ] && QOS_ENV="$QOS_ENV -e NCCL_IB_TC=$NCCL_IB_TC"
[ -n "$NCCL_IB_SL" ] && QOS_ENV="$QOS_ENV -e NCCL_IB_SL=$NCCL_IB_SL"
[ -n "$NCCL_CHANNELS" ] && QOS_ENV="$QOS_ENV -e NCCL_MIN_NCHANNELS=$NCCL_CHANNELS -e NCCL_MAX_NCHANNELS=$NCCL_CHANNELS"

# shellcheck disable=SC2086
docker run --gpus all -d --name "$NAME" --restart no \
  --network host --ipc host --shm-size 32g --memory 112g --memory-swap 112g \
  --ulimit memlock=-1:-1 --cap-add IPC_LOCK --device /dev/infiniband:/dev/infiniband \
  --oom-score-adj 500 \
  -v "$MODEL_DIR:/models/$MODEL_NAME:ro" \
  -v "$CACHE_HOST_PATH:/cache" \
  $PATCH_MOUNTS $GROWTH_ENV $DG_ENV $QOS_ENV $EXTRA_DOCKER_ENV \
  -e VLLM_HOST_IP=$HOST_IP -e HF_HOME=/cache/huggingface -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_CACHE_ROOT=/cache/vllm -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e NCCL_NET=IB -e NCCL_IB_DISABLE=0 -e NCCL_IB_HCA=$IB_HCA -e NCCL_IB_GID_INDEX=3 \
  -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET -e NCCL_IB_ADDR_RANGE=$FABRIC_CIDR \
  -e NCCL_SOCKET_IFNAME=$NET_IF -e GLOO_SOCKET_IFNAME=$NET_IF -e TP_SOCKET_IFNAME=$NET_IF \
  -e NCCL_NVLS_ENABLE=0 -e NCCL_CROSS_NIC=0 -e NCCL_IB_MERGE_NICS=0 -e NCCL_CUMEM_ENABLE=0 \
  -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_DEBUG=WARN -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  --entrypoint vllm "$IMAGE" serve "/models/$MODEL_NAME" \
    --served-model-name $SERVED_MODEL_NAME --host 0.0.0.0 --port "$PORT" \
    --trust-remote-code \
    --tensor-parallel-size 4 --distributed-executor-backend mp --nnodes 4 --node-rank "$NODE_RANK" \
    --master-addr "$HEAD_IP" --master-port "$MPORT" $HEADLESS \
    --gpu-memory-utilization "$GMU" --max-model-len "$MAXLEN" \
    --max-num-seqs "$SEQS" --max-num-batched-tokens "$MAX_BATCHED" \
    --kv-cache-dtype "$KVDTYPE" \
    --reasoning-parser ling3 --enable-auto-tool-choice --tool-call-parser ling3 \
    "${SPEC_ARGS[@]}" "${HF_ARGS[@]}" "${RC_ARGS[@]}" $EP_ARGS $EAGER_ARGS $VLLM_EXTRA

echo "launched $NAME rank=$NODE_RANK hf_overrides=${HF_OVERRIDES:+yes} image=$IMAGE gmu=$GMU maxlen=$MAXLEN seqs=$SEQS max_batched=$MAX_BATCHED kv=$KVDTYPE mtp=$MTP ep=$EP eager=$EAGER avail=${AVAIL_GB}GiB"
sleep 3
docker ps --format '{{.Names}} {{.Status}}' | grep "$NAME" || { echo "$NAME exited" >&2; docker logs --tail 40 "$NAME" >&2; exit 1; }
