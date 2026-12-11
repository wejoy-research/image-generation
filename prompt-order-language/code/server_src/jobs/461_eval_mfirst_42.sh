until [ -f ckpt/ar_mfirst_s42.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name mfirst_s42 --order mfirst --samp_seed 42 >> logs/eval_ctrl.log 2>&1
