#EVAL
until [ -f ckpt/ar_prand_s42.pt ]; do sleep 20; done
python src/evaluate.py --name prand_s42 --order prand --temp 0.7 --tag _T07 >> logs/eval_prand.log 2>&1
