cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=2
for o in raster random centre pfirst plast pshuf; do python src/evaluate.py --name ${o}_s42 --order $o --temp 0.7 --tag _T07 >> logs/eval_T07.log 2>&1; done
ev(){ python src/ml_eval.py --name ml_en_s42 --reps 3 "$@" >> logs/mlsweep_q2.log 2>&1; }
ev --adapt 2.5,3,0.3 --tag a2.5_0.3
ev --adapt 1.0,3,0.4 --tag a1.0_0.4
echo Q2_DONE > logs/q2_done.txt
