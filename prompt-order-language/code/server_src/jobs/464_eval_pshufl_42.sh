until [ -f ckpt/ar_pshufl_s42.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name pshufl_s42 --order pshufl --samp_seed 42 >> logs/eval_ctrl.log 2>&1
