cd $ROOT; n=130
for s in 42 43 44; do n=$((n+1)); printf '%s\n' "python src/ar.py --order pshuf2 --seed $s > logs/ar_pshuf2_$s.log 2>&1" > jobs/${n}_train_pshuf2_$s.sh; done
for s in 42 43 44; do n=$((n+1)); printf '%s\n' "#EVAL" "until [ -f ckpt/ar_pshuf2_s$s.pt ]; do sleep 20; done" "python src/evaluate.py --name pshuf2_s$s --order pshuf2 >> logs/eval_pshuf2.log 2>&1" > jobs/${n}_eval_pshuf2_$s.sh; done
ls jobs | grep 13
