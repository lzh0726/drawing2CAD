umask 077
. /data/lzh/vllm_rft/env_vllm.sh
export HOME=/data/lzh/runs/cad_evoopt_v1/home
export TMPDIR=/data/lzh/cache/cad_evoopt_v1/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" RAY_TMPDIR="$TMPDIR/ray"
export MPLCONFIGDIR=/data/lzh/cache/cad_evoopt_v1/mpl
export NUMBA_CACHE_DIR=/data/lzh/cache/cad_evoopt_v1/numba
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MALLOC_ARENA_MAX=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
mkdir -p -- "$HOME" "$TMPDIR" "$RAY_TMPDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
