until [ -f ckpt/ar_kord16_s44.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name kord16_s44 --order kord16 --samp_seed 44 >> logs/eval_kord.log 2>&1
