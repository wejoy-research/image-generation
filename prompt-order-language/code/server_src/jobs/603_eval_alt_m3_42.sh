until [ -f data/ml_text_emb_alt_m3.npy ]; do sleep 30; done
flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/ml_eval.py --name ml_en_s42 --embfile ml_text_emb_alt_m3.npy --langs hi,bn --tag m3alt >> logs/mleval_alt.log 2>&1
