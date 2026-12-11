cd $ROOT; source venv/bin/activate
want="f04 f05 f06 f07 f08 f09 f10 aA aB aC a1.0_0.1 a2.5_0.1 a1.0_0.2 a2.5_0.2 a1.0_0.3 a2.5_0.3 a1.0_0.4 a2.5_0.2_1.5 a2.5_0.2_6 a1.0_0.2_1.5 a1.0_0.2_6"
while true; do ok=1; for t in $want; do [ -f logs/mleval_ml_en_s42_$t.json ] || ok=0; done; [ $ok = 1 ] && break; sleep 60; done
CUDA_VISIBLE_DEVICES="" python src/select_confirm.py >> logs/confirm_select.log 2>&1
