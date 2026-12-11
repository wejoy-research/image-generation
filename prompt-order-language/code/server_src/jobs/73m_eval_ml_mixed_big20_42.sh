until [ -f ckpt/ar_ml_mixed_big20_s42.pt ]; do sleep 30; done
flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/ml_eval.py --name ml_mixed_big20_s42 --tag t1 >> logs/mleval_big20.log 2>&1
