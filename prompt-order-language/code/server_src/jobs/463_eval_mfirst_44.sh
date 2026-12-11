until [ -f ckpt/ar_mfirst_s44.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name mfirst_s44 --order mfirst --samp_seed 44 >> logs/eval_ctrl.log 2>&1
