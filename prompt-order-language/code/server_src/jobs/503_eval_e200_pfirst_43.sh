until [ -f ckpt/ar_pfirst_e200_s43.pt ]; do sleep 30; done
flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name pfirst_e200_s43 --order pfirst --samp_seed 43 >> logs/eval_e200.log 2>&1
