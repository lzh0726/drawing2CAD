source /data/lzh/vllm_rft/env_vllm.sh
export HOME=/data/lzh/runs/sim_sft_v1/home
export TMPDIR=/data/lzh/cache/sim_sft_v1/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" RAY_TMPDIR="$TMPDIR/ray"
export MPLCONFIGDIR=/data/lzh/cache/matplotlib NUMBA_CACHE_DIR=/data/lzh/cache/numba
export TIKTOKEN_CACHE_DIR=/data/lzh/cache/tiktoken HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
mkdir -p "$HOME" "$TMPDIR" "$RAY_TMPDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$TIKTOKEN_CACHE_DIR"
