flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name pfirst_s42 --order pfirst --temp 0.8 --tag _T08 >> logs/eval_Tsweep.log 2>&1
