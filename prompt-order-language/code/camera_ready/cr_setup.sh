#!/bin/bash
# Camera-ready rebuild, step 1: Python environment and data download (GPU host; everything under $ROOT, including caches).
set -e
R=$ROOT; cd $R
mkdir -p $R/home; export HOME=$R/home MPLCONFIGDIR=$R/home/mpl
export PIP_CACHE_DIR=$R/pipcache TMPDIR=$R/tmp HF_HOME=$R/hf_cache TORCH_HOME=$R/hf_cache/torch XDG_CACHE_HOME=$R/hf_cache/xdg
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q "open_clip_torch>=2.26,<3" "transformers==4.46.3" pytorch-fid pyarrow pandas scipy matplotlib huggingface_hub sentencepiece
python - <<'EOF'
import torch; print("torch", torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)
x = torch.randn(256, 256, device="cuda"); print("matmul ok", float((x @ x).sum()))
EOF
python - <<'EOF'
from huggingface_hub import HfApi, snapshot_download
R = "$ROOT/"
info = HfApi().dataset_info("Ryan-sjtu/celebahq-caption"); print("REVISION", info.sha, flush=True)
snapshot_download("Ryan-sjtu/celebahq-caption", repo_type="dataset", revision=info.sha, local_dir=R + "data/celebahq_caption")
open(R + "logs/dataset_revision.txt", "w").write(info.sha + "\n")
EOF
ls -la data/celebahq_caption/data | head -20
pip freeze > logs/pip_freeze.txt
echo SETUP_DONE > logs/setup_done.txt
