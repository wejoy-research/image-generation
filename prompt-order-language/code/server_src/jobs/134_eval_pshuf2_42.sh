#EVAL
until [ -f ckpt/ar_pshuf2_s42.pt ]; do sleep 20; done
python src/evaluate.py --name pshuf2_s42 --order pshuf2 >> logs/eval_pshuf2.log 2>&1
