#EVAL
until [ -f data/ml_text_emb_m3.npy ]; do sleep 10; done
python src/ml_eval.py --name ml_en_s42 --reps 3 --adapt 1.0,1.5,0.2 --tag a1.0_0.2_1.5 >> logs/mlsweep_jobs.log 2>&1
