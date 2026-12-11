cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=0
python src/translate_back.py hi > logs/tb_hi.log 2>&1
until [ -f data/captions_bn2en.json ]; do sleep 10; done
python src/ml_embed_m3.py > logs/ml_embed_m3.log 2>&1
for s in 42 43 44; do python src/ml_eval.py --name ml_en_s$s --embfile ml_text_emb_m3.npy --langs hi,bn --tag m3 >> logs/mleval_m3.log 2>&1; done
ev(){ python src/ml_eval.py --name ml_en_s42 --reps 3 "$@" >> logs/mlsweep_q0.log 2>&1; }
ev --adapt 1.0,3,0.1 --tag a1.0_0.1
ev --adapt 2.5,3,0.1 --tag a2.5_0.1
ev --adapt 1.0,3,0.3 --tag a1.0_0.3
echo Q0_DONE > logs/q0_done.txt
