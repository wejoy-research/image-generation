cd $ROOT; source venv/bin/activate; export CUDA_VISIBLE_DEVICES=0
python src/ml_samples.py 1.0 > logs/ml_samples_T10.log 2>&1
python src/ml_samples.py 0.7 > logs/ml_samples_T07.log 2>&1
for s in 42 43 44; do python src/ml_train.py --mode null --seed $s > logs/ml_null_$s.log 2>&1; done
echo Q3A_DONE > logs/q3a_done.txt
