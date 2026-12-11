until [ -f ckpt/ar_pfirst_s42.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name pfirst_s42 --order pfirst --samp_seed 3 --tag _ss3 >> logs/eval_ss.log 2>&1
