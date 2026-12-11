cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=0
until [ -f logs/q0_done.txt ] && [ -f logs/q3a_done.txt ]; do sleep 30; done
for s in 42 43 44; do python src/ml_eval.py --name ml_null_s$s --embfile ml_text_emb_null.npy --langs en --tag null >> logs/mleval_null.log 2>&1; done
for s in 42 43 44; do python src/ml_eval.py --name ml_en_s$s --embfile ml_text_emb_ctrl.npy --langs en --tag shuf >> logs/mleval_shuf.log 2>&1; done
python src/ml_analysis.py > logs/ml_analysis.log 2>&1
echo Q3B_DONE > logs/q3b_done.txt
