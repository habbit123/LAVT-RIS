#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOWNLOAD_SWIN=0
BUILD_REFER=0

usage() {
  cat <<'EOF'
Usage: bash scripts/prepare_assets.sh [--download-swin] [--build-refer]

  --download-swin   Download the Swin-B initialization weights documented in README.md.
  --build-refer     Build the refer/external mask extension in place.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --download-swin)
      DOWNLOAD_SWIN=1
      ;;
    --build-refer)
      BUILD_REFER=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

mkdir -p \
  "${REPO_ROOT}/checkpoints" \
  "${REPO_ROOT}/models" \
  "${REPO_ROOT}/pretrained_weights"

SWIN_URL="https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window12_384_22k.pth"
SWIN_PATH="${REPO_ROOT}/pretrained_weights/swin_base_patch4_window12_384_22k.pth"

if [[ "${DOWNLOAD_SWIN}" -eq 1 && ! -f "${SWIN_PATH}" ]]; then
  if command -v curl >/dev/null 2>&1; then
    curl -L "${SWIN_URL}" -o "${SWIN_PATH}"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "${SWIN_PATH}" "${SWIN_URL}"
  else
    echo "Neither curl nor wget is available, cannot download Swin weights." >&2
    exit 1
  fi
fi

if [[ "${BUILD_REFER}" -eq 1 ]]; then
  make -C "${REPO_ROOT}/refer"
fi

echo "Expected dataset layout:"
echo "  ${REPO_ROOT}/refer/data/refcoco"
echo "  ${REPO_ROOT}/refer/data/refcoco+"
echo "  ${REPO_ROOT}/refer/data/refcocog"
echo "  ${REPO_ROOT}/refer/data/images/mscoco/images/train2014"
echo

if [[ -f "${SWIN_PATH}" ]]; then
  echo "Found Swin initialization weights:"
  echo "  ${SWIN_PATH}"
else
  echo "Missing Swin initialization weights:"
  echo "  ${SWIN_PATH}"
  echo "  Source: ${SWIN_URL}"
fi

echo
echo "Expected evaluation checkpoints:"
echo "  ${REPO_ROOT}/checkpoints/refcoco.pth"
echo "  ${REPO_ROOT}/checkpoints/refcoco+.pth"
echo "  ${REPO_ROOT}/checkpoints/gref_umd.pth"
echo "  ${REPO_ROOT}/checkpoints/gref_google.pth"
