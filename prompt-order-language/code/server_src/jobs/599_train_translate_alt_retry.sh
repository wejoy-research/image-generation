HF_HOME=$ROOT/hf_cache flock /tmp/evallock_gpu$CUDA_VISIBLE_DEVICES python src/translate_alt.py >> logs/translate_alt.log 2>&1
