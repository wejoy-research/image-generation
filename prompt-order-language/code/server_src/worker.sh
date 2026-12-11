# Dynamic job worker. Usage: bash worker.sh <physical_gpu_index> [wait_for_done_file]
cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=$1; G=$1
[ -n "$2" ] && until [ -f "$2" ]; do sleep 20; done
mkdir -p jobs/claimed
idle=0
while [ ! -f jobs/STOP ]; do
  got=0
  for f in $(ls jobs/*.sh 2>/dev/null | sort); do
    n=$(basename $f .sh)
    if mkdir jobs/claimed/$n 2>/dev/null; then
      got=1; idle=0
      if grep -q "#EVAL" $f; then while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 4500 ]; do sleep 20; done; fi
      echo "[$(date +%H:%M:%S)] gpu$G start $n" >> logs/worker.log; bash $f >> logs/worker_g$G.log 2>&1; echo "[$(date +%H:%M:%S)] gpu$G done $n" >> logs/worker.log
      break
    fi
  done
  if [ $got = 0 ]; then idle=$((idle+1)); [ $idle -gt 60 ] && break; sleep 30; fi
done
