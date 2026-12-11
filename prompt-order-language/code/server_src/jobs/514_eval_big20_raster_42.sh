until [ -f ckpt/ar_raster_big20_s42.pt ]; do sleep 30; done
flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES env AR_D=256 AR_L=6 AR_H=8 AR_FF=1024 python src/evaluate.py --name raster_big20_s42 --order raster --samp_seed 42 >> logs/eval_big20.log 2>&1
