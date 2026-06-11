#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-track_hand}"
PYTHON_VER="${2:-3.11}"

echo "==> Creating conda environment '${ENV_NAME}' with Python ${PYTHON_VER}..."
conda create -n "${ENV_NAME}" python="${PYTHON_VER}" -y

echo "==> Installing dependencies..."
# Use conda run so installs go into the env regardless of current shell state
conda run -n "${ENV_NAME}" pip install --upgrade pip
conda run -n "${ENV_NAME}" pip install mediapipe opencv-python numpy pyyaml

echo ""
echo "==> Done. Activate with:"
echo "    conda activate ${ENV_NAME}"
echo ""
echo "==> Verify:"
echo "    conda run -n ${ENV_NAME} python -c 'import mediapipe as mp; print(mp.__version__)'"
echo "    conda run -n ${ENV_NAME} python -c 'import cv2; print(cv2.__version__)'"
