env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/ml_train.py --mode mixed --seed 42 --epochs 20 --tag _big20 > logs/ml_mixed_big20_42.log 2>&1
flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/ml_eval.py --name ml_mixed_big20_s42 --tag t1 >> logs/mleval_big20.log 2>&1
