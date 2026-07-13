#!/usr/bin/env bash
#
# One-time setup: build llama.cpp with Metal support so the wizard can
# export trained models to GGUF format.
#
# Run once:
#   bash setup_llamacpp.sh
#
# What this does:
#   1. Clones llama.cpp into ./llama.cpp
#   2. Builds it with LLAMA_METAL=on (uses Apple Silicon GPU)
#   3. Installs Python deps for conversion
#   4. Verifies convert_hf_to_gguf.py runs
#
# Re-runnable: skips steps that are already done.

set -e

HERE="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="$HERE/llama.cpp"
VENV_DIR="$HERE/venv"

echo "============================================================"
echo "  llama.cpp setup for GGUF export"
echo "  Location: $LLAMA_DIR"
echo "============================================================"

# ---------------------------------------------------------------- #
# 0. Sanity: macOS + Apple Silicon
# ---------------------------------------------------------------- #
if [[ "$(uname)" != "Darwin" ]]; then
  echo "WARNING: Not on macOS. Metal build will be skipped."
  METAL_FLAG=""
else
  ARCH="$(uname -m)"
  if [[ "$ARCH" == "arm64" ]]; then
    echo "✓ Apple Silicon detected (arm64) — Metal enabled"
    METAL_FLAG="-DLLAMA_METAL=ON"
  else
    echo "⚠ Intel Mac — Metal disabled, CPU-only build"
    METAL_FLAG=""
  fi
fi

# ---------------------------------------------------------------- #
# 1. Clone llama.cpp
# ---------------------------------------------------------------- #
if [[ -d "$LLAMA_DIR" && -f "$LLAMA_DIR/convert_hf_to_gguf.py" ]]; then
  echo "✓ llama.cpp already cloned at $LLAMA_DIR"
else
  echo "→ Cloning llama.cpp..."
  rm -rf "$LLAMA_DIR"
  git clone --depth 1 https://github.com/ggerganov/llama.cpp.git "$LLAMA_DIR"
fi

# ---------------------------------------------------------------- #
# 2. Build
# ---------------------------------------------------------------- #
if [[ -f "$LLAMA_DIR/build/bin/llama-quantize" ]] || \
   [[ -f "$LLAMA_DIR/build/llama-quantize" ]]; then
  echo "✓ llama.cpp already built"
else
  echo "→ Building llama.cpp ($METAL_FLAG)..."
  cd "$LLAMA_DIR"
  mkdir -p build
  cd build
  cmake .. $METAL_FLAG -DCMAKE_BUILD_TYPE=Release 2>&1 | tail -5
  cmake --build . --config Release -j "$(sysctl -n hw.ncpu 2>/dev/null || echo 4)" 2>&1 | tail -10
  cd "$HERE"
fi

# ---------------------------------------------------------------- #
# 3. Python deps (in venv if present)
# ---------------------------------------------------------------- #
PIP="pip"
PY="python3"
if [[ -d "$VENV_DIR" ]]; then
  echo "→ Using venv at $VENV_DIR"
  source "$VENV_DIR/bin/activate"
  PIP="pip"
  PY="python"
fi

echo "→ Installing Python conversion deps..."
$PIP install --quiet --upgrade \
  transformers \
  accelerate \
  sentencepiece \
  protobuf \
  gguf \
  numpy \
  torch 2>&1 | tail -3

# ---------------------------------------------------------------- #
# 4. Verify
# ---------------------------------------------------------------- #
echo ""
echo "→ Verifying convert_hf_to_gguf.py..."
CONVERT_SCRIPT="$LLAMA_DIR/convert_hf_to_gguf.py"
if [[ ! -f "$CONVERT_SCRIPT" ]]; then
  echo "✗ convert_hf_to_gguf.py not found at $CONVERT_SCRIPT"
  exit 1
fi
$PY "$CONVERT_SCRIPT" --help >/dev/null 2>&1 && \
  echo "✓ convert_hf_to_gguf.py works" || \
  { echo "✗ convert_hf_to_gguf.py failed — check deps"; exit 1; }

QUANTIZE_BIN=""
for candidate in \
  "$LLAMA_DIR/build/bin/llama-quantize" \
  "$LLAMA_DIR/build/llama-quantize"; do
  if [[ -f "$candidate" ]]; then
    QUANTIZE_BIN="$candidate"
    break
  fi
done
if [[ -n "$QUANTIZE_BIN" ]]; then
  echo "✓ quantize tool: $QUANTIZE_BIN"
else
  echo "⚠ quantize binary not found (GGUF export will skip quantization)"
fi

# ---------------------------------------------------------------- #
# 5. Done
# ---------------------------------------------------------------- #
cat <<EOF

============================================================
  ✓ llama.cpp ready
============================================================

  Repo:     $LLAMA_DIR
  Convert:  $CONVERT_SCRIPT
  Quantize: ${QUANTIZE_BIN:-"(not built)"}

The wizard will use these automatically when you export to GGUF.
No further action needed.

============================================================
EOF
