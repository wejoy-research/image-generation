# Does the Prompt Decide the Order, and the Language? Code, raw results and supplementary material

Code and raw results of the paper "Does the Prompt Decide the Order, and the Language? A Controlled Study of Conditioning Choices in Autoregressive Image Generation" (ViLaMA workshop at ICVGIP 2026), camera-ready version. This folder is part of the [image-generation](..) repository of WEJOY Research; run every command below from this folder.
Server paths and host names are replaced by neutral placeholders (`USER`, `GPU_HOST`, `$ROOT`, `lab`, `inst`). The supplementary material is `supplementary.pdf`.

## Contents

| Path | What it is |
|---|---|
| `results/logs/` | one JSON/CSV file per run (training curves, test NLL, FID, attribute recall, ...): the raw numbers behind every table and figure |
| `results/data/` | captions, machine translations (NLLB-200), back-translations, the train/validation/test split, relevance maps |
| `results/*.json` | derived summaries written by the analysis scripts |
| `figsrc/` | scripts that turn the raw results into every table, number macro and figure of the paper; `figsrc/reproduce.sh` runs them |
| `code/server_src/` | the experiment code as it ran on the GPU host: tokenizer, transformer, evaluation, translation, job queues |
| `requirements.txt`, `refs.bib` | Python packages; bibliography of the paper |
| `code/camera_ready/` | the runs added for the camera-ready version (section 3) |
| `results_cr/logs/` | their raw results (JSON per run, per-sample probe decisions `ps_*.npz`, validation selection, paired bootstrap, environment) |
| `human_eval_kit/` | the optional human-evaluation kit (blinded image-attribute check, native-reader translation check) and its analysis script |
| `../docs/prompt-order-language/` | the project page (static HTML with the paper's figures, results and BibTeX), served at https://wejoy-research.github.io/image-generation/prompt-order-language/ |

## 1. Rebuild the tables, numbers and figures from the raw results (CPU, about a minute)

```
pip install -r requirements.txt
./figsrc/reproduce.sh
```

The script regenerates `tables/*.tex`, the number macros (`tables/numbers.tex`: every number quoted in the paper is a macro defined there) and the data figures (`figures/`).
It then runs `figsrc/audit_numbers.py`, which recomputes the key numbers by a second code path and compares them with the macros, and `figsrc/check_complete.py` (all expected result files are present).
We ran this from the unpacked archive: it regenerates the tables and `tables/numbers.tex` of the paper byte for byte.

What this archive leaves out, and what that changes:

* **Real face images** (dataset licence). `results/pack/vis_pack.npz` holds the data of the order-map figures, with the arrays of real and reconstructed images replaced by grey; likewise `results/pack/order_samples_s42.npz` (the order-model sample grid of the supplement, drawn by `figsrc/fig_samples_grid.py`; the samples themselves come from `code/server_src/fig_samples.py`) keeps only the prompt indices. The regenerated figures show grey tiles where the paper shows faces; no measured value changes.
* **Generated sample images of the language study** (`results/logs/ml_samples_T*.npz`, 63 MB each). The files here keep the attribute-probe prediction of every sample, which is all the statistics use, and drop the images. `figsrc/fig_qual.py` (qualitative sample figures) is therefore skipped, and `figsrc/make_video.py` (generator of the supplementary video; needs the samples, macOS voices and fonts, ffmpeg) is included for transparency only and cannot run from this archive. `code/server_src/ml_samples.py` regenerates the full files.
* **Trained checkpoints, token files and the dataset** (size, licence); the scripts of section 2 regenerate them.

## 2. Re-run the experiments (GPU)

The experiments ran on three NVIDIA GTX 1080 Ti GPUs (11 GB) with PyTorch 2.5.1 (CUDA 12.1) and transformers 4.46.3. A 50-epoch training run of the 1M-parameter model takes about 10 minutes on one GPU.
The scripts expect one project directory `$ROOT` with the sub-folders `src/` (a copy of `code/server_src/`), `data/`, `logs/`, `ckpt/` and a Python environment in `venv/`. `$ROOT` is a placeholder for the original path: replace it before running, for example
`sed -i "s#\$ROOT#$PWD#g" src/*.py src/*.sh src/jobs/*.sh` (GNU sed, from the project directory).

| Step | Command (from `$ROOT`) | Output |
|---|---|---|
| 1 data | download the public dataset `Ryan-sjtu/celebahq-caption` (parquet files) into `data/celebahq_caption/`; `python src/prep_data.py` | 64x64 images, `data/captions.json`, `data/split.json` (seed 0: 28,000 / 1,000 / 1,000) |
| 2 tokenizer | `python src/vqvae.py 30` | `ckpt/vqvae.pt`, `data/tokens.npy` (8x8 grid of codes, K = 512) |
| 3 relevance | `python src/clip_sal.py`; `python src/head.py` | CLIP relevance maps and the text-to-relevance head (`data/saliency.npy`, `data/pred_sal.npy`) |
| 4 order study | `bash src/launch_runs.sh` (training), `bash src/chain.sh` (evaluation set-up and evaluation); one run is `python src/evaluate.py --name <order>_s<seed> --order <order>` | `logs/eval_*.json` |
| 5 variants, controls | one command per run in `src/jobs/*.sh` (231 files; written by `src/mkjobs*.sh`, executed by `src/worker2.sh` and `src/worker3.sh`, which claim a job by creating `jobs/claimed/<name>`): prompt-shuffled control, K random orders, own-cell encoding, 4x training, 5.2M model, lower temperature | `logs/eval_*.json` |
| 6 language study | `python src/translate.py`; `python src/translate_back.py hi`, `... bn`; `python src/ml_embed.py`; `python src/ml_embed_m3.py`; `python src/ml_train.py --mode en` and `--mode mixed` (`--seed 42/43/44`); `python src/ml_eval.py --name ml_en_s<seed>`; `python src/ml_samples.py 1.0` (and `0.7`); `python src/ml_analysis.py`; second translator: `python src/translate_alt.py` | `logs/mleval_*.json`, `logs/ml_samples_T*.npz`, `logs/ml_analysis.npz` |
| 7 collect | copy `logs/` (JSON, CSV, NPZ) and the JSON files of `data/` into `results/` of this archive and run section 1 | tables, numbers, figures |

`q*.sh`, `ml_gate*.sh` and `ml_temp.sh` record the order in which the language-study runs and the temperature sweeps were launched. `ar_orig*.py`, `evaluate_orig*.py` and `ml_train_orig*.py` are earlier versions of `ar.py`, `evaluate.py` and `ml_train.py`, and `patch_*.py` are the scripts that edited the live files in place; they are kept for provenance.
Pretrained components: `open_clip` ViT-B-16 (OpenAI weights) for the relevance maps, `xlm-roberta-base-ViT-B-32` (`laion5b_s13b_b90k`) as the multilingual text encoder, NLLB-200 distilled 600M and 1.3B for the translations, and Inception-v3 pool features (`pytorch-fid`) for FID.
Section 1 was re-run from this archive. The GPU scripts are provided as they ran; they were not executed again when the archive was assembled.

## 3. Camera-ready runs (reviews)

`code/camera_ready/` adds, with the code, split, seeds, budget and sampling streams of the paper (the tokenizer checkpoint of the submitted runs was not kept, so `cr_prep.sh` re-trains it with the same code and seed, and every camera-ready comparison is made within the re-run):

* caption-level shuffled controls (`pshufc`, `pshuflc` in `ar.py`): a random cyclic permutation of the distinct captions gives every caption the prompt-first (prompt-last) order of another caption, so images that share a caption share an order;
* the language study re-run with per-sample outputs for every seed (`ml_eval_cr.py`), the test prompts whose caption never occurs in training (`--subset unseen`, 20 samples per prompt) and a caption-disjoint training set (`ml_train_cr.py --train_subset disjoint`);
* the decoding sweep run on the validation prompts (`--split val`), the selection rule fixed in `cr_select.py`, and a paired bootstrap over test prompts of the selected configurations (`cr_boot.py`);
* the order study at T = 0.5 to 1 on the validation and test prompts (best temperature per order chosen on validation).

`cr_run_all.sh` runs everything (`cr_setup.sh` environment and data, `cr_prep.sh` data checks, tokenizer, embeddings, `cr_mkjobs.sh` job list, `cr_worker.sh` two workers per GPU; `cr_requeue.sh`, started next to the workers, re-queues a failed evaluation up to three times and makes evaluations on one GPU run one at a time). When several evaluations share a CPU, limit their threads (the camera-ready jobs that started after 9 Dec 03:30 IST used `OMP_NUM_THREADS=4`); with one thread per core in each, the per-step CPU indexing of `ml_eval_cr.py` contends and the GPUs idle. The thread count changes the speed and the rounding of the CPU-side FID arithmetic, not the samples, which are drawn on the GPU. `figsrc/cr_results.py` turns `results_cr/logs/` into the camera-ready tables and number macros (`tables/numbers_cr.tex`), and `figsrc/cr_analysis.py` computes the macro-averaged recall and the synonym-aware retention from the submitted runs.

## Data notes

* Images and captions come from the public Hugging Face dataset `Ryan-sjtu/celebahq-caption` (CelebA-HQ images, one caption each). This archive contains the captions and their machine translations but no images; the terms of the source image dataset (CelebA, non-commercial research) apply.
* The Hindi and Bengali captions are machine translations (NLLB-200) that have not been checked by a native reader.
