#!/bin/bash
# Camera-ready job list (consumed in name order by cr_worker.sh). All runs use the architecture, optimiser and 50 epochs of the paper.
# E1 order study re-run + CAPTION-level shuffled controls (review W1), test at T=1 and T=0.7, temperature grid on val and test (W3, best T per order).
# E2 language study re-run with per-sample outputs for every seed (unseen-caption analysis on all seeds, W2).
# E3 decoding sweep selected on the VALIDATION prompts, confirmed on the test prompts with a paired bootstrap (W3).
# E4 caption-disjoint training set: every training image whose caption occurs in the test split removed (W2).
R=$ROOT; cd $R; mkdir -p jobs/claimed
SEEDS="42 43 44"; ORD="raster pfirst pshuf pshufc plast pshufl pshuflc"; CORE="raster pfirst pshuf pshufc"
job(){ printf '%s\n' "${@:2}" > jobs/$1.sh; }
wt(){ echo "until grep -q AR_DONE logs/$1.log 2>/dev/null; do sleep 20; done"; }
n=1000
for s in $SEEDS; do for o in $ORD; do n=$((n+1)); job ${n}_tr_${o}_$s "python src/ar.py --order $o --seed $s > logs/ar_${o}_$s.log 2>&1"; done; done
for s in $SEEDS; do for md in en mixed null; do n=$((n+1)); job ${n}_tr_ml_${md}_$s "python src/ml_train_cr.py --mode $md --seed $s > logs/ar_ml_${md}_$s.log 2>&1"; done; done
for s in $SEEDS; do for md in en mixed; do n=$((n+1)); job ${n}_tr_ml_${md}_disj_$s "python src/ml_train_cr.py --mode $md --seed $s --train_subset disjoint --tag _disj > logs/ar_ml_${md}_disj_$s.log 2>&1"; done; done
EV="python src/evaluate_cr.py"; ML="python src/ml_eval_cr.py"
n=2000   # E1: T=1 and T=0.7 on the test prompts (sampling stream 0, as the paper's main runs)
for s in $SEEDS; do for o in $ORD; do
  n=$((n+1)); job ${n}_ev_${o}_${s}_T1 "#EVAL" "$(wt ar_${o}_$s)" "$EV --name ${o}_s$s --order $o >> logs/eval_cr.log 2>&1"
  n=$((n+1)); job ${n}_ev_${o}_${s}_T07 "#EVAL" "$(wt ar_${o}_$s)" "$EV --name ${o}_s$s --order $o --temp 0.7 --tag _T07 >> logs/eval_cr.log 2>&1"
done; done
n=3000   # E2: language study, test prompts, 5 samples per prompt; plus 20 samples per unseen-caption prompt (recall only)
for s in $SEEDS; do
  n=$((n+1)); job ${n}_ml_en_t1_$s "#EVAL" "$(wt ar_ml_en_$s)" "$ML --name ml_en_s$s --tag t1 >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_ml_en_m3_$s "#EVAL" "$(wt ar_ml_en_$s)" "$ML --name ml_en_s$s --embfile ml_text_emb_m3.npy --langs hi,bn --tag m3 >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_ml_mixed_t1_$s "#EVAL" "$(wt ar_ml_mixed_$s)" "$ML --name ml_mixed_s$s --tag t1 >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_ml_en_shuf_$s "#EVAL" "$(wt ar_ml_en_$s)" "$ML --name ml_en_s$s --embfile ml_text_emb_ctrl.npy --langs en --tag shuf >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_ml_null_$s "#EVAL" "$(wt ar_ml_null_$s)" "$ML --name ml_null_s$s --embfile ml_text_emb_null.npy --langs en --tag null >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_ml_en_unseen_$s "#EVAL" "$(wt ar_ml_en_$s)" "$ML --name ml_en_s$s --subset unseen --reps 20 --no_fid --tag unseen20 >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_ml_en_m3unseen_$s "#EVAL" "$(wt ar_ml_en_$s)" "$ML --name ml_en_s$s --embfile ml_text_emb_m3.npy --langs hi,bn --subset unseen --reps 20 --no_fid --tag m3unseen20 >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_ml_mixed_unseen_$s "#EVAL" "$(wt ar_ml_mixed_$s)" "$ML --name ml_mixed_s$s --subset unseen --reps 20 --no_fid --tag unseen20 >> logs/mleval_cr.log 2>&1"
done
n=4000   # E3: decoding sweep on the VALIDATION prompts (3 samples per prompt), all three M1 seeds; cr_select.py then queues the test confirmation
FIX="04 05 06 07 08 09 10"
ADA="aA:2.5,3,0.6 aB:2.5,3,0.4 aC:4,3,0.4 a1.0_0.1:1,3,0.1 a2.5_0.1:2.5,3,0.1 a1.0_0.2:1,3,0.2 a2.5_0.2:2.5,3,0.2 a1.0_0.3:1,3,0.3 a2.5_0.3:2.5,3,0.3 a1.0_0.4:1,3,0.4 a2.5_0.2_1.5:2.5,1.5,0.2 a2.5_0.2_6:2.5,6,0.2 a1.0_0.2_1.5:1,1.5,0.2 a1.0_0.2_6:1,6,0.2"
for s in $SEEDS; do
  for t in $FIX; do n=$((n+1)); job ${n}_val_f${t}_$s "#EVAL" "$(wt ar_ml_en_$s)" "$ML --name ml_en_s$s --split val --reps 3 --temp $(python3 -c "print(int('$t')/10)") --tag val_f$t >> logs/mlsweep_cr.log 2>&1"; done
  for c in $ADA; do k=${c%%:*}; v=${c#*:}; n=$((n+1)); job ${n}_val_${k}_$s "#EVAL" "$(wt ar_ml_en_$s)" "$ML --name ml_en_s$s --split val --reps 3 --adapt $v --tag val_$k >> logs/mlsweep_cr.log 2>&1"; done
done
job 4900_select "python src/cr_select.py > logs/cr_select.log 2>&1"
n=6000   # E1 temperature grid: test and validation prompts, T in {0.5,0.6,0.7,0.8,1} (best temperature per order chosen on validation)
for s in $SEEDS; do for o in $CORE; do
  for t in 05 06 08; do n=$((n+1)); job ${n}_ev_${o}_${s}_T$t "#EVAL" "$(wt ar_${o}_$s)" "$EV --name ${o}_s$s --order $o --temp $(python3 -c "print(int('$t')/10)") --tag _T$t >> logs/eval_cr.log 2>&1"; done
  for t in 05 06 07 08 10; do n=$((n+1)); job ${n}_val_${o}_${s}_T$t "#EVAL" "$(wt ar_${o}_$s)" "$EV --name ${o}_s$s --order $o --split val --temp $(python3 -c "print(int('$t')/10)") --tag _val_T$t >> logs/eval_cr.log 2>&1"; done
done; done
n=7000   # E4: caption-disjoint training set, test prompts
for s in $SEEDS; do
  n=$((n+1)); job ${n}_disj_en_t1_$s "#EVAL" "$(wt ar_ml_en_disj_$s)" "$ML --name ml_en_disj_s$s --tag t1 >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_disj_en_m3_$s "#EVAL" "$(wt ar_ml_en_disj_$s)" "$ML --name ml_en_disj_s$s --embfile ml_text_emb_m3.npy --langs hi,bn --tag m3 >> logs/mleval_cr.log 2>&1"
  n=$((n+1)); job ${n}_disj_mixed_t1_$s "#EVAL" "$(wt ar_ml_mixed_disj_$s)" "$ML --name ml_mixed_disj_s$s --tag t1 >> logs/mleval_cr.log 2>&1"
done
echo "jobs: $(ls jobs/*.sh | wc -l)"
