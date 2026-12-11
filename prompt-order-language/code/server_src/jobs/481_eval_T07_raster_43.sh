until [ -f ckpt/ar_raster_s43.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name raster_s43 --order raster --temp 0.7 --tag _T07 >> logs/eval_T07b.log 2>&1
