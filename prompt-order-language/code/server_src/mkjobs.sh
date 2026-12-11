cd $ROOT; mkdir -p jobs
n=100
tr(){ n=$((n+1)); printf '%s\n' "python src/ar.py --order $1 --seed $2 > logs/ar_$1_$2.log 2>&1" > jobs/${n}_train_$1_$2.sh; }
ev(){ n=$((n+1)); printf '%s\n' "#EVAL" "until [ -f ckpt/ar_$1_s$2.pt ]; do sleep 20; done" "python src/evaluate.py --name $1_s$2 --order $1 $3 >> logs/eval_prand.log 2>&1" > jobs/${n}_eval_$1_$2$4.sh; }
tr prand 44; tr prand_dyn 42; tr prand_dyn 43; tr prand_dyn 44
for o in prand prand_dyn; do for s in 42 43 44; do ev $o $s "" ""; done; done
for o in prand prand_dyn; do ev $o 42 "--temp 0.7 --tag _T07" "_T07"; done
ls jobs
