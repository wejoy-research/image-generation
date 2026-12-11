flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name pfirst_s42 --order pfirst --temp 0.6 --tag _T06 >> logs/eval_Tsweep.log 2>&1
