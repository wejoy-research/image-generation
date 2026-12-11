cd $ROOT; source venv/bin/activate
while [ ! -f logs/ar_gpu0.log ] || ! grep -q GPU0_QUEUE_DONE logs/ar_gpu0.log || ! grep -q GPU1_QUEUE_DONE logs/ar_gpu1.log || ! grep -q GPU2_QUEUE_DONE logs/ar_gpu2.log; do sleep 15; done
echo "training done $(date)"
while ls ~/.cache/torch/hub/checkpoints | grep -q "inception.*partial"; do sleep 10; done
echo "inception ready $(date)"
export HF_HOME=$PWD/hf_cache
CUDA_VISIBLE_DEVICES=0 python src/prep_eval.py > logs/prep_eval.log 2>&1 || { echo PREP_FAILED; exit 1; }
echo "prep done $(date)"
names=(); for s in 42 43 44; do for o in raster random centre pfirst plast; do names+=("$o"_s$s:$o:); done; done; names+=("raster_noposemb_s42:raster:--noposemb")
for g in 0 1 2; do
  ( for ((i=g;i<${#names[@]};i+=3)); do IFS=: read n o fl <<< "${names[$i]}"; CUDA_VISIBLE_DEVICES=$g python src/evaluate.py --name $n --order $o $fl >> logs/eval_gpu$g.log 2>&1; done; echo EVAL_GPU${g}_DONE >> logs/eval_gpu$g.log ) &
done
wait; python src/aggregate.py > logs/aggregate.log 2>&1; echo "ALL_DONE $(date)"
