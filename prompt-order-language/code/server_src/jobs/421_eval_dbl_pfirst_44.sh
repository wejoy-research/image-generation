until [ -f ckpt/ar_pfirst_dbl_s44.pt ]; do sleep 30; done
AR_DBL=1 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name pfirst_dbl_s44 --order pfirst --samp_seed 44 >> logs/eval_dbl.log 2>&1
