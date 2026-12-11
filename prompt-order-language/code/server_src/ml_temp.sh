cd $ROOT; source venv/bin/activate
run(){ g=$1; shift; CUDA_VISIBLE_DEVICES=$g python src/ml_eval.py --name ml_en_s42 --reps 3 "$@" >> logs/mltemp_g$g.log 2>&1; }
( run 0 --temp 0.8 --tag f08; run 0 --adapt 2.5,3,0.4 --tag aB ) &
( run 1 --temp 0.9 --tag f09; run 1 --adapt 4,3,0.4 --tag aC ) &
( run 2 --adapt 2.5,3,0.6 --tag aA; run 2 --temp 0.7 --tag f07 ) &
wait; echo done > logs/ml_temp_done.txt
