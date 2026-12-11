cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=1
for o in prand prand_dyn; do for s in 42 43 44; do python src/ar.py --order $o --seed $s > logs/ar_${o}_$s.log 2>&1; done; done
until [ -f logs/q1_done.txt ]; do sleep 30; done
for o in prand prand_dyn; do for s in 42 43 44; do python src/evaluate.py --name ${o}_s$s --order $o >> logs/eval_prand.log 2>&1; done; done
for o in prand prand_dyn; do python src/evaluate.py --name ${o}_s42 --order $o --temp 0.7 --tag _T07 >> logs/eval_prand.log 2>&1; done
echo Q4_DONE > logs/q4_done.txt
