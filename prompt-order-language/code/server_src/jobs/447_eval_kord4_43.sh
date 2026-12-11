until [ -f ckpt/ar_kord4_s43.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name kord4_s43 --order kord4 --samp_seed 43 >> logs/eval_kord.log 2>&1
