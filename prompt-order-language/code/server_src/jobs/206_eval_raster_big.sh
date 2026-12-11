#EVAL
until [ -f ckpt/ar_raster_big_s42.pt ]; do sleep 30; done
env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/evaluate.py --name raster_big_s42 --order raster >> logs/eval_big.log 2>&1
