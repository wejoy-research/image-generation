cd $ROOT; n=120
ml(){ n=$((n+1)); printf '%s\n' "#EVAL" "until [ -f data/ml_text_emb_m3.npy ]; do sleep 10; done" "python src/ml_eval.py --name ml_en_s42 --reps 3 $1 >> logs/mlsweep_jobs.log 2>&1" > jobs/${n}_sweep_$2.sh; }
ml "--adapt 2.5,1.5,0.2" a2.5_0.2_1.5; ml "--adapt 2.5,6,0.2" a2.5_0.2_6; ml "--adapt 1.0,1.5,0.2" a1.0_0.2_1.5; ml "--adapt 1.0,6,0.2" a1.0_0.2_6
sed -i 's/--tag a[^ ]*//' jobs/12*_sweep_*.sh 2>/dev/null
for f in jobs/12*_sweep_*.sh; do t=$(basename $f .sh | sed 's/^[0-9]*_sweep_//'); sed -i "s|>> logs/mlsweep_jobs.log|--tag $t >> logs/mlsweep_jobs.log|" $f; done
cat jobs/121_sweep_a2.5_0.2_1.5.sh; ls jobs | tail -5
