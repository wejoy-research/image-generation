cd $ROOT; source venv/bin/activate
g=0; for s in 42 43 44; do
 ( for md in en mixed; do CUDA_VISIBLE_DEVICES=$g python src/ml_eval.py --name ml_${md}_s$s --tag t1 >> logs/mleval_g$g.log 2>&1; done ) &
 g=$((g+1)); done; wait; echo done > logs/ml_gate_eval_done.txt
