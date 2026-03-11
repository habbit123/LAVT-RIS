#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${1:-environment.linux.yml}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found in PATH." >&2
  exit 1
fi

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Environment file not found: ${ENV_FILE}" >&2
  exit 1
fi

ENV_NAME="$(awk '/^name:/ {print $2; exit}' "${ENV_FILE}")"
if [[ -z "${ENV_NAME}" ]]; then
  echo "Failed to read environment name from ${ENV_FILE}." >&2
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Updating existing conda environment: ${ENV_NAME}"
  conda env update -n "${ENV_NAME}" -f "${ENV_FILE}" --prune
else
  echo "Creating conda environment: ${ENV_NAME}"
  conda env create -f "${ENV_FILE}"
fi

echo
echo "Next step:"
echo "  conda activate ${ENV_NAME}"
echo "  bash scripts/prepare_assets.sh --build-refer"
echo "  bash scripts/validate_setup.sh"
