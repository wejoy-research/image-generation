"""List expected result files that are still missing in results/logs (after ./figsrc/pull.sh)."""
import os, sys
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/results/logs"
exp = []
for o in ["raster", "random", "centre", "pfirst", "plast", "pshuf", "pshuf2", "prand", "prand_dyn"]:
    exp += [f"eval_{o}_s{s}.json" for s in (42, 43, 44)]
exp += [f"eval_{o}_s42_T07.json" for o in ["raster", "random", "centre", "pfirst", "plast", "pshuf", "prand", "prand_dyn"]]
exp += [f"eval_{o}_big_s42.json" for o in ["raster", "pfirst", "pshuf"]]
for s in (42, 43, 44):
    exp += [f"mleval_ml_en_s{s}_t1.json", f"mleval_ml_mixed_s{s}_t1.json", f"mleval_ml_en_s{s}_m3.json", f"mleval_ml_en_s{s}_shuf.json", f"mleval_ml_null_s{s}_null.json", f"mleval_ml_en_s{s}_cfix.json", f"mleval_ml_en_s{s}_cada.json"]
for t in "f04 f05 f06 f07 f08 f09 f10 aA aB aC a1.0_0.1 a2.5_0.1 a1.0_0.2 a2.5_0.2 a1.0_0.3 a2.5_0.3 a1.0_0.4 a2.5_0.2_1.5 a2.5_0.2_6 a1.0_0.2_1.5 a1.0_0.2_6".split(): exp.append(f"mleval_ml_en_s42_{t}.json")
exp += ["mleval_ml_en_big_s42_t1.json", "mleval_ml_mixed_big_s42_t1.json", "ml_analysis.npz", "ml_samples_T1.0.npz", "ml_samples_T0.7.npz", "ml_tempstats.json", "confirm_selection.json"]
# robustness runs added after the independent review
for o in ["raster", "pfirst", "pshuf", "prand", "prand_dyn"]: exp += [f"eval_{o}_dbl_s{s}.json" for s in (42, 43, 44)]                 # own-cell (double position encoding) ablation
for k in (2, 4, 16, 256): exp += [f"eval_kord{k}_s{s}.json" for s in (42, 43, 44)]                                              # order-count sweep
for o in ["mfirst", "pshufl"]: exp += [f"eval_{o}_s{s}.json" for s in (42, 43, 44)]                                              # relevance controls
for o in ["raster", "pfirst", "pshuf"]: exp += [f"eval_{o}_s42_ss{k}.json" for k in (1, 2, 3)]                                   # sampling-noise calibration
for o in ["raster", "pfirst", "plast", "pshuf"]: exp += [f"eval_{o}_s{s}_T07.json" for s in (43, 44)]                             # T=0.7 replicates
for s in (42, 43, 44): exp += [f"mleval_ml_en_s{s}_t07.json", f"mleval_ml_mixed_s{s}_t07.json", f"mleval_ml_en_s{s}_m3t07.json"]   # language at T=0.7
for s in (42, 43, 44): exp += [f"mleval_ml_en_s{s}_alt.json", f"mleval_ml_mixed_s{s}_alt.json", f"mleval_ml_en_s{s}_m3alt.json"]   # second MT system
exp += ["vq_fid.json"]
for o, ss in [("raster", (42, 43, 44)), ("pfirst", (42, 43, 44)), ("pshuf", (42, 43, 44))]: exp += [f"eval_{o}_big20_s{s}.json" for s in ss]   # early-stopped 5.2M probe (three seeds for every order)
exp += ["mleval_ml_en_big20_s42_t1.json", "mleval_ml_mixed_big20_s42_t1.json"]
for o, ss in [("raster", (42, 43)), ("pfirst", (42, 43)), ("pshuf", (42,))]: exp += [f"eval_{o}_e200_s{s}.json" for s in ss]      # 4x training budget
for T in ("T05", "T06", "T08"): exp += [f"eval_{o}_s42_{T}.json" for o in ("raster", "pfirst", "pshuf")]                       # temperature controls for the order comparison
exp += [f"eval_{o}_dbl_e200_s42.json" for o in ("raster", "pfirst", "pshuf")]                                                    # own-cell + 4x training
miss = [e for e in exp if not os.path.exists(f"{L}/{e}")]
print(f"{len(exp) - len(miss)}/{len(exp)} present; missing {len(miss)}:"); print("\n".join("  " + m for m in miss))
raise SystemExit(1 if miss else 0)      # a missing result file must stop reproduce.sh
