cd $ROOT; BIG="AR_D=256 AR_L=6 AR_H=8 AR_FF=1024"; n=200
for o in raster pfirst pshuf; do n=$((n+1)); printf '%s\n' "env $BIG python src/ar.py --order $o --seed 42 --tag _big > logs/ar_${o}_big_42.log 2>&1" > jobs/${n}_train_${o}_big.sh; done
for md in en mixed; do n=$((n+1)); printf '%s\n' "env $BIG python src/ml_train.py --mode $md --seed 42 --tag _big > logs/ml_${md}_big_42.log 2>&1" > jobs/${n}_train_ml_${md}_big.sh; done
for o in raster pfirst pshuf; do n=$((n+1)); printf '%s\n' "#EVAL" "until [ -f ckpt/ar_${o}_big_s42.pt ]; do sleep 30; done" "env $BIG python src/evaluate.py --name ${o}_big_s42 --order $o >> logs/eval_big.log 2>&1" > jobs/${n}_eval_${o}_big.sh; done
for md in en mixed; do n=$((n+1)); printf '%s\n' "#EVAL" "until [ -f ckpt/ar_ml_${md}_big_s42.pt ]; do sleep 30; done" "env $BIG python src/ml_eval.py --name ml_${md}_big_s42 --tag t1 >> logs/mleval_big.log 2>&1" > jobs/${n}_eval_ml_${md}_big.sh; done
ls jobs | tail -12
