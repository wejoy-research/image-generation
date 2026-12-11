flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name raster_s42 --order raster --temp 0.8 --tag _T08 >> logs/eval_Tsweep.log 2>&1
