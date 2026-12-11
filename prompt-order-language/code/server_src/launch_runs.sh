cd $ROOT; source venv/bin/activate
rm -f logs/ar_*_smoke_*.csv ckpt/ar_*_smoke_*.pt
jobs=()
for s in 42 43 44; do for o in raster random centre pfirst plast; do jobs+=("--order $o --seed $s"); done; done
jobs+=("--order raster --seed 42 --noposemb --tag _noposemb")
for g in 0 1 2; do
  ( for ((i=g;i<${#jobs[@]};i+=3)); do CUDA_VISIBLE_DEVICES=$g python src/ar.py ${jobs[$i]} --epochs 50 >> logs/ar_gpu$g.log 2>&1; done; echo GPU${g}_QUEUE_DONE >> logs/ar_gpu$g.log ) &
done
wait
