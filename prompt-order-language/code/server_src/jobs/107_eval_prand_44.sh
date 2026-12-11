#EVAL
until [ -f ckpt/ar_prand_s44.pt ]; do sleep 20; done
python src/evaluate.py --name prand_s44 --order prand  >> logs/eval_prand.log 2>&1
