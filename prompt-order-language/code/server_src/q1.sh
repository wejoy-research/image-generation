cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=1
python src/translate_back.py bn > logs/tb_bn.log 2>&1
ev(){ python src/ml_eval.py --name ml_en_s42 --reps 3 "$@" >> logs/mlsweep_q1.log 2>&1; }
ev --temp 0.4 --tag f04
ev --temp 0.5 --tag f05
ev --temp 0.6 --tag f06
ev --temp 1.0 --tag f10
ev --adapt 1.0,3,0.2 --tag a1.0_0.2
ev --adapt 2.5,3,0.2 --tag a2.5_0.2
echo Q1_DONE > logs/q1_done.txt
