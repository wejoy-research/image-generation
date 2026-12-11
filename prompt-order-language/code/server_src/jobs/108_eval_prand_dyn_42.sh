#EVAL
until [ -f ckpt/ar_prand_dyn_s42.pt ]; do sleep 20; done
python src/evaluate.py --name prand_dyn_s42 --order prand_dyn  >> logs/eval_prand.log 2>&1
