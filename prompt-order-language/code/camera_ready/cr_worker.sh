#!/bin/bash
# Job worker (worker2.sh of the paper + cache paths under $ROOT). Usage: bash cr_worker.sh <gpu_index> <worker_id>
R=$ROOT; cd $R; source venv/bin/activate
mkdir -p $R/home; export HOME=$R/home MPLCONFIGDIR=$R/home/mpl
export HF_HOME=$R/hf_cache TORCH_HOME=$R/hf_cache/torch XDG_CACHE_HOME=$R/hf_cache/xdg TMPDIR=$R/tmp CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=1
G=$1; W=$2; mkdir -p jobs/claimed; idle=0
while [ ! -f jobs/STOP ] && [ ! -f jobs/STOP_g$G ]; do   # jobs/STOP_g<i>: keep this worker off GPU i (shared node)
  got=0
  for f in $(ls jobs/*.sh 2>/dev/null | sort); do
    n=$(basename $f .sh)
    if mkdir jobs/claimed/$n 2>/dev/null; then
      got=1; idle=0
      echo "[$(date +%H:%M:%S)] gpu$G/w$W start $n" >> logs/worker.log
      bash $f >> logs/worker_g${G}_w$W.log 2>&1; rc=$?
      echo "[$(date +%H:%M:%S)] gpu$G/w$W done $n rc=$rc" >> logs/worker.log
      break
    fi
  done
  if [ $got = 0 ]; then idle=$((idle+1)); [ $idle -gt 240 ] && break; sleep 30; fi
done
echo "[$(date +%H:%M:%S)] gpu$G/w$W exit" >> logs/worker.log
