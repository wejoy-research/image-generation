#EVAL
until [ -f ckpt/ar_prand_dyn_s43.pt ]; do sleep 20; done
python src/evaluate.py --name prand_dyn_s43 --order prand_dyn  >> logs/eval_prand.log 2>&1
