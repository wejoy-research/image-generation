cd $ROOT; source venv/bin/activate; export HF_HOME=$PWD/hf_cache
for g in 0 1 2; do s=$((42+g)); ( CUDA_VISIBLE_DEVICES=$g python src/ar.py --order pshuf --seed $s --epochs 50 > logs/ar_pshuf_gpu$g.log 2>&1 && CUDA_VISIBLE_DEVICES=$g python src/evaluate.py --name pshuf_s$s --order pshuf > logs/eval_pshuf_gpu$g.log 2>&1 ) & done; wait; echo PSHUF_DONE >> logs/chain.log
