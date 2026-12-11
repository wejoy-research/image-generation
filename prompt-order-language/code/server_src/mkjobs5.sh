cd $ROOT; mkdir -p jobs
tr(){ printf '%s\n' "$2" > jobs/$1.sh; }
ev(){ printf '%s\n' "until [ -f ckpt/ar_$2.pt ]; do sleep 30; done" "$3 flock /tmp/evallock_gpu\$CUDA_VISIBLE_DEVICES python src/evaluate.py --name $2 --order $4 $5 >> logs/$6 2>&1" > jobs/$1.sh; }
# ---- A: position-binding ablation (own-cell embedding of the previous token), 3 seeds, independent sampling seed = training seed
n=400; for o in raster pfirst pshuf prand prand_dyn; do for s in 42 43 44; do n=$((n+1)); tr ${n}_train_dbl_${o}_$s "AR_DBL=1 python src/ar.py --order $o --seed $s --tag _dbl > logs/ar_${o}_dbl_$s.log 2>&1"; done; done
n=415; for o in raster pfirst pshuf prand prand_dyn; do for s in 42 43 44; do n=$((n+1)); ev ${n}_eval_dbl_${o}_$s ${o}_dbl_s$s "AR_DBL=1" $o "--samp_seed $s" eval_dbl.log; done; done
# ---- B: variability sweep over the number of distinct orders K (fixed random permutations assigned to images at random)
n=430; for k in 2 4 16 256; do for s in 42 43 44; do n=$((n+1)); tr ${n}_train_kord${k}_$s "python src/ar.py --order kord$k --seed $s > logs/ar_kord${k}_$s.log 2>&1"; done; done
n=442; for k in 2 4 16 256; do for s in 42 43 44; do n=$((n+1)); ev ${n}_eval_kord${k}_$s kord${k}_s$s "" kord$k "--samp_seed $s" eval_kord.log; done; done
# ---- C: ONE fixed order from the mean predicted relevance; D: prompt-last order of another prompt
n=454; for o in mfirst pshufl; do for s in 42 43 44; do n=$((n+1)); tr ${n}_train_${o}_$s "python src/ar.py --order $o --seed $s > logs/ar_${o}_$s.log 2>&1"; done; done
n=460; for o in mfirst pshufl; do for s in 42 43 44; do n=$((n+1)); ev ${n}_eval_${o}_$s ${o}_s$s "" $o "--samp_seed $s" eval_ctrl.log; done; done
# ---- E: sampling-noise calibration: three independent sampling seeds for the SAME checkpoints (seed 42)
n=470; for o in raster pfirst pshuf; do for k in 1 2 3; do n=$((n+1)); ev ${n}_eval_ss${k}_$o ${o}_s42 "" $o "--samp_seed $k --tag _ss$k" eval_ss.log; done; done
# ---- L: T=0.7 for the key order contrasts on seeds 43 and 44 (seed 42 exists)
n=480; for o in raster pfirst plast pshuf; do for s in 43 44; do n=$((n+1)); ev ${n}_eval_T07_${o}_$s ${o}_s$s "" $o "--temp 0.7 --tag _T07" eval_T07b.log; done; done
# ---- tokenizer-only FID bound
tr 490_vqfid "python src/vq_fid.py >> logs/vq_fid.log 2>&1"
ls jobs | grep -E "^4[0-9][0-9]" | wc -l
