#!/usr/bin/env bash
# Package an exported TorchScript model + inference handler into a SageMaker tarball.
# Resulting model.tar.gz layout:
#   1/model.pt
#   code/inference.py
#   code/requirements.txt
set -euo pipefail

CKPT="${1:-checkpoints/best.pt}"
CFG="${2:-configs/default.yaml}"
OUT="${3:-artifacts/model.tar.gz}"

WORK=$(mktemp -d)
mkdir -p "$WORK/1" "$WORK/code"

python -m src.export --config "$CFG" --checkpoint "$CKPT" --out-dir "$WORK" --format torchscript

cp src/inference.py "$WORK/code/inference.py"
cat > "$WORK/code/requirements.txt" <<EOF
torch==2.1.0
numpy==1.26.3
EOF

mkdir -p "$(dirname "$OUT")"
tar -czvf "$OUT" -C "$WORK" .
echo "wrote $OUT"
