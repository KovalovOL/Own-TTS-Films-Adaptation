#!/bin/sh
# Run a heavy ML step without freezing the laptop:
#   tools/heavy.sh .runtime/holos/bin/python -I tools/film_dub.py data/film/nold
# - lowest CPU priority (nice 19): the UI always wins, the job only takes idle CPU;
# - at most TTS_THREADS compute threads (default 7 of 10 cores, ~70-80%);
# - MPS (Mac GPU) may use at most 80% of the memory it could take. macOS has no cap on GPU *utilization*:
#   priority is what keeps the UI responsive.
export TTS_THREADS="${TTS_THREADS:-7}"
export OMP_NUM_THREADS="$TTS_THREADS" MKL_NUM_THREADS="$TTS_THREADS" VECLIB_MAXIMUM_THREADS="$TTS_THREADS"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.8}"
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.6}"  # must stay below the high one (default 1.4)
exec nice -n 19 "$@"
