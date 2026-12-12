#!/usr/bin/env bash
# Test the wheel in dist/ as a user gets it: a clean environment, first with nothing else
# installed, then the full test suite.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
python -m venv "$work/env"
py="$work/env/bin/python"
[ -x "$py" ] || py="$work/env/Scripts/python.exe"
"$py" -m pip install -q --no-index dist/*.whl
cp -r tests "$work/tests"
cd "$work"
"$py" - <<'PY'
import sys
import vanilla
import vanilla.nn as nn
assert "numpy" not in sys.modules
print(vanilla.__version__, vanilla.__file__)
print(nn.Conv2D(3, 32, kernel_size=3)(vanilla.zeros(1, 3, 64, 64)).shape)
PY
# with nothing but pytest: the tests that need other packages skip themselves
"$py" -m pip install -q pytest
"$py" -m pytest -q tests
"$py" -m pip install -q numpy pillow pycocotools onnx onnxruntime || echo "some reference packages have no build here"
"$py" -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu || "$py" -m pip install -q torch torchvision || true
# PyTorch 2.2, the last for Intel Macs, needs NumPy 1
"$py" -c "import torch; torch.zeros(1).numpy()" 2>/dev/null || "$py" -m pip install -q "numpy<2" "ml_dtypes<0.6" onnx
"$py" -m pytest -q tests
