#!/bin/bash
# Quick Start Script for Defensive Architect Pipeline

set -e

echo "========================================="
echo "Defensive Architect Pipeline - Quick Start"
echo "========================================="
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check for MLX (Mac only)
if [[ "$OSTYPE" == "darwin" ]]; then
    echo "Detected macOS - MLX support available"
else
    echo "Note: MLX quantization requires macOS with Apple Silicon"
fi

echo ""
echo "========================================="
echo "Installation Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Phase 0 - Generate data:"
echo "   python gemini_distill.py --api-key YOUR_KEY --topics 'Topic 1' 'Topic 2'"
echo ""
echo "2. Phase 1 - Format dataset:"
echo "   python format_sft.py --diy-input raw_gemini_outputs.jsonl"
echo ""
echo "3. Phase 2 - Configure LoRA:"
echo "   python delta_net_config.py --export-yaml"
echo ""
echo "4. Phase 3 - Quantize (Mac only):"
echo "   python mlx_quantize.py --hf-path MODEL_PATH --q-bits 6"
echo ""
echo "5. Phase 4 - Start server:"
echo "   python server.py --port 8000"
echo ""
echo "See README.md for detailed instructions."
