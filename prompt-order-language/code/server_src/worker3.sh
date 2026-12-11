# Training-only worker: claims jobs whose file name contains "train". Usage: bash worker3.sh <gpu>
cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=$1; G=$1
mkdir -p jobs/claimed; idle=0
while [ ! -f jobs/STOP2 ]; do
  got=0
  for f in $(ls jobs/*train*.sh 2>/dev/null | sort); do
    n=$(basename $f .sh)
    if mkdir jobs/claimed/$n 2>/dev/null; then
      got=1; idle=0; echo "[$(date +%H:%M:%S)] gpu$G(train) start $n" >> logs/worker.log
      bash $f >> logs/worker_g$G.log 2>&1; echo "[$(date +%H:%M:%S)] gpu$G(train) done $n" >> logs/worker.log; break
    fi
  done
  if [ $got = 0 ]; then idle=$((idle+1)); [ $idle -gt 20 ] && break; sleep 30; fi
done
