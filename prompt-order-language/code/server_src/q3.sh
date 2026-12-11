cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=2
python src/patch_train.py
python src/make_ctrl_emb.py
python src/ml_samples.py 1.0 > logs/ml_samples_T10.log 2>&1
python src/ml_samples.py 0.7 > logs/ml_samples_T07.log 2>&1
for s in 42 43 44; do python src/ml_train.py --mode null --seed $s > logs/ml_null_$s.log 2>&1; done
for s in 42 43 44; do python src/ml_eval.py --name ml_null_s$s --embfile ml_text_emb_null.npy --langs en --tag null >> logs/mleval_null.log 2>&1; done
for s in 42 43 44; do python src/ml_eval.py --name ml_en_s$s --embfile ml_text_emb_ctrl.npy --langs en --tag shuf >> logs/mleval_shuf.log 2>&1; done
until [ -f data/ml_text_emb_m3.npy ]; do sleep 20; done
python src/ml_analysis.py > logs/ml_analysis.log 2>&1
echo Q3_DONE > logs/q3_done.txt
