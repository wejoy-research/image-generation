# Dynamic job worker v2 (evaluations serialised per GPU with flock). Usage: bash worker2.sh <physical_gpu_index> [wait_for_done_file]
cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=$1; G=$1
[ -n "$2" ] && until [ -f "$2" ]; do sleep 20; done
mkdir -p jobs/claimed
idle=0
while [ ! -f jobs/STOP2 ]; do
  got=0
  for f in $(ls jobs/*.sh 2>/dev/null | sort); do
    n=$(basename $f .sh)
    if mkdir jobs/claimed/$n 2>/dev/null; then
      got=1; idle=0
      echo "[$(date +%H:%M:%S)] gpu$G start $n" >> logs/worker.log
      if grep -q "#EVAL" $f; then flock /tmp/evallock_gpu$G bash $f >> logs/worker_g$G.log 2>&1; else bash $f >> logs/worker_g$G.log 2>&1; fi
      echo "[$(date +%H:%M:%S)] gpu$G done $n" >> logs/worker.log
      break
    fi
  done
  if [ $got = 0 ]; then idle=$((idle+1)); [ $idle -gt 120 ] && break; sleep 30; fi
done
