flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/ml_eval.py --name ml_mixed_s43 --temp 0.7 --tag t07 >> logs/mleval_t07.log 2>&1
