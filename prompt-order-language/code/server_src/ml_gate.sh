cd $ROOT; source venv/bin/activate
g=0; for s in 42 43 44; do
 ( CUDA_VISIBLE_DEVICES=$g python src/ml_train.py --mode en --seed $s > logs/ml_en_$s.log 2>&1; CUDA_VISIBLE_DEVICES=$g python src/ml_train.py --mode mixed --seed $s > logs/ml_mixed_$s.log 2>&1 ) &
 g=$((g+1)); done; wait; echo GATE_TRAIN_DONE > logs/ml_gate_done.txt
