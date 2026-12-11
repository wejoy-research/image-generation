until [ -f ckpt/ar_plast_s44.pt ]; do sleep 30; done
 flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/evaluate.py --name plast_s44 --order plast --temp 0.7 --tag _T07 >> logs/eval_T07b.log 2>&1
