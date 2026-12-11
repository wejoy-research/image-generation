until [ -f ckpt/ar_raster_dbl_e200_s42.pt ]; do sleep 30; done
AR_DBL=1 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name raster_dbl_e200_s42 --order raster --samp_seed 42 >> logs/eval_dbl_e200.log 2>&1
