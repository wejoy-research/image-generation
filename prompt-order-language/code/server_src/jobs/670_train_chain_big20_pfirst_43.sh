env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/ar.py --order pfirst --seed 43 --epochs 20 --tag _big20 > logs/ar_pfirst_big20_43.log 2>&1
flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/evaluate.py --name pfirst_big20_s43 --order pfirst --samp_seed 43 >> logs/eval_big20.log 2>&1
