cd $ROOT; source venv/bin/activate; export HF_HOME=$PWD/hf_cache
rm -f logs/eval_gpu*.log
names=(); for s in 42 43 44; do for o in raster random centre pfirst plast; do names+=("$o"_s$s:$o:); done; done; names+=("raster_noposemb_s42:raster:--noposemb")
for g in 0 1 2; do
  ( for ((i=g;i<${#names[@]};i+=3)); do IFS=: read n o fl <<< "${names[$i]}"; CUDA_VISIBLE_DEVICES=$g python src/evaluate.py --name $n --order $o $fl >> logs/eval_gpu$g.log 2>&1; done; echo EVAL_GPU${g}_DONE >> logs/eval_gpu$g.log ) &
done
wait; python src/aggregate.py > logs/aggregate.log 2>&1; echo "EVAL_ALL_DONE $(date)" >> logs/chain.log
