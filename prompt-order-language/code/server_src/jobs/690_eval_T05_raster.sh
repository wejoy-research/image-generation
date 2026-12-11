flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name raster_s42 --order raster --temp 0.5 --tag _T05 >> logs/eval_Tsweep.log 2>&1
