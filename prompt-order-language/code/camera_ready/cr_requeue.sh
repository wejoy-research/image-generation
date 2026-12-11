#!/bin/bash
# Safety net for the camera-ready queue (8 Dec): every 2 min, an evaluation job (2xxx-9xxx) whose last run failed is given the GPU lock header and
# re-queued (claimed marker removed), at most 3 attempts per job; training jobs are never touched. Log: logs/requeue.log
R=$ROOT; cd $R || exit 1
HDR='# GPU-LOCK (8 Dec): one evaluation at a time per GPU, started only when the GPU has room (two evaluations do not fit in 11 GB)
exec 9>$ROOT/jobs/locks/gpu${CUDA_VISIBLE_DEVICES:-x}.lock; flock 9
for _w in $(seq 1 90); do _u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0} 2>/dev/null | head -n 1); [ -n "$_u" ] && [ "$_u" -lt 4000 ] && break; sleep 20; done'
wrap() {
  f=$1; grep -q '^# GPU-LOCK' "$f" && return 1
  t=$(mktemp jobs/.tmp_XXXXXX) || return 1
  if head -n 1 "$f" | grep -q '^#'; then { head -n 1 "$f"; printf '%s\n' "$HDR"; tail -n +2 "$f"; } > "$t"; else { printf '%s\n' "$HDR"; cat "$f"; } > "$t"; fi
  mv "$t" "$f"; return 0
}
for it in $(seq 1 200); do
  for f in jobs/[2-9]*.sh; do n=$(basename "$f" .sh); [ -d "jobs/claimed/$n" ] && continue; wrap "$f" && echo "[$(date +%H:%M:%S)] wrapped $n" >> logs/requeue.log; done
  for n in $(grep -o 'done [^ ]* rc=[1-9][0-9]*' logs/worker.log | awk '{print $2}' | sort -u); do
    case $n in 1*) continue;; esac
    ev=$(grep -E " (start $n\$|done $n rc=)" logs/worker.log | tail -n 1)          # latest event of this job: only a failed 'done' with no later 'start' is idle
    case "$ev" in *" done $n rc=0"*|*" start $n") continue;; esac
    nf=$(grep -c " done $n rc=[1-9]" logs/worker.log)
    if [ "$nf" -lt 3 ] && [ -d "jobs/claimed/$n" ]; then wrap "jobs/$n.sh"; rmdir "jobs/claimed/$n" && echo "[$(date +%H:%M:%S)] re-queued $n (failures so far: $nf)" >> logs/requeue.log
    elif [ "$nf" -ge 3 ] && ! grep -q "gave up $n" logs/requeue.log 2>/dev/null; then echo "[$(date +%H:%M:%S)] gave up $n after $nf failures" >> logs/requeue.log; fi
  done
  [ -f jobs/STOP ] && break
  sleep 120
done
echo "[$(date +%H:%M:%S)] requeue loop exit" >> logs/requeue.log
