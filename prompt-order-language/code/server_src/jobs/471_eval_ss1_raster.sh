until [ -f ckpt/ar_raster_s42.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name raster_s42 --order raster --samp_seed 1 --tag _ss1 >> logs/eval_ss.log 2>&1
