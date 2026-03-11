#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

python - <<'PY'
import importlib

modules = [
    "torch",
    "torchvision",
    "timm",
    "mmcv",
    "mmseg",
    "numpy",
    "matplotlib",
    "skimage",
    "cv2",
    "pycocotools",
    "h5py",
    "requests",
    "filelock",
    "tqdm",
]

for name in modules:
    importlib.import_module(name)

from args import get_parser
from lib import segmentation
from data.dataset_refer_bert import ReferDataset  # noqa: F401
from data.dataset_custom_ris import CustomRISDataset  # noqa: F401

parser = get_parser()
parser.parse_args([])
assert "lavt" in segmentation.__dict__
assert "lavt_one" in segmentation.__dict__
print("validate_setup_ok")
PY

