flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/ml_eval.py --name ml_en_s43 --embfile ml_text_emb_m3.npy --langs hi,bn --temp 0.7 --tag m3t07 >> logs/mleval_t07.log 2>&1
