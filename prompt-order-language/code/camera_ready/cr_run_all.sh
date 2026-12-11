#!/bin/bash
# Camera-ready orchestrator: setup -> prep (with identity checks against the paper's captions/split) -> job list -> 2 workers per GPU.
R=$ROOT; cd $R; mkdir -p $R/home; export HOME=$R/home
echo "setup $(date)" > logs/cr_status.txt
bash src/cr_setup.sh > logs/cr_setup.log 2>&1 || { echo "FAIL setup $(date)" >> logs/cr_status.txt; exit 1; }
echo "prep $(date)" >> logs/cr_status.txt
bash src/cr_prep.sh > logs/cr_prep.log 2>&1 || { echo "FAIL prep $(date)" >> logs/cr_status.txt; exit 1; }
bash src/cr_mkjobs.sh > logs/cr_mkjobs.log 2>&1
for g in 0 1 2; do for w in 1 2; do setsid nohup bash src/cr_worker.sh $g $w > /dev/null 2>&1 < /dev/null & done; done
echo "RUNNING $(date)" >> logs/cr_status.txt
