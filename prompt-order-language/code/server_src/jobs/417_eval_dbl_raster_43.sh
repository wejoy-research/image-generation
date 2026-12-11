until [ -f ckpt/ar_raster_dbl_s43.pt ]; do sleep 30; done
AR_DBL=1 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name raster_dbl_s43 --order raster --samp_seed 43 >> logs/eval_dbl.log 2>&1
