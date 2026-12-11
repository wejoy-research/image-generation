env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/ar.py --order pshuf --seed 44 --epochs 20 --tag _big20 > logs/ar_pshuf_big20_44.log 2>&1
flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/evaluate.py --name pshuf_big20_s44 --order pshuf --samp_seed 44 >> logs/eval_big20.log 2>&1
