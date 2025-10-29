#!/bin/bash

# Installation script for Gemma 3 12B finetuning on AMD Instinct MI50
# This script installs all necessary Python dependencies

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║   Installing Dependencies for AMD MI50                        ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

# Check if we're in a virtual environment
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠️  WARNING: Not in a virtual environment"
    echo "   It's recommended to use a virtual environment."
    echo ""
    read -p "Do you want to continue anyway? (y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Installation cancelled."
        echo ""
        echo "To create a virtual environment:"
        echo "  python3 -m venv venv"
        echo "  source venv/bin/activate"
        exit 1
    fi
fi

# Detect ROCm version
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Detecting ROCm version..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if command -v rocm-smi &> /dev/null; then
    ROCM_VERSION=$(rocminfo 2>/dev/null | grep "ROCm Release" | awk '{print $3}' | cut -d. -f1,2)
    if [ -z "$ROCM_VERSION" ]; then
        ROCM_VERSION="5.7.3"  # Default assumption
        echo "⚠️  Could not detect ROCm version, assuming 5.7.3"
    else
        echo "✅ Detected ROCm version: $ROCM_VERSION"
    fi
else
    echo "❌ ROCm not found! Please install ROCm first."
    echo "   See README_AMD_MI50.md for installation instructions."
    exit 1
fi

echo ""

# Determine PyTorch ROCm version
if [[ "$ROCM_VERSION" == "6.0" ]] || [[ "$ROCM_VERSION" > "6.0" ]]; then
    PYTORCH_ROCM="rocm6.0"
elif [[ "$ROCM_VERSION" == "5.7.3" ]]; then
    PYTORCH_ROCM="rocm5.7"
elif [[ "$ROCM_VERSION" == "5.6" ]]; then
    PYTORCH_ROCM="rocm5.6"
else
    PYTORCH_ROCM="rocm5.7"  # Default to latest
    echo "⚠️  Unknown ROCm version, using PyTorch for ROCm 5.7"
fi

echo "Will install PyTorch for: $PYTORCH_ROCM"
echo ""

# Upgrade pip
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Upgrading pip..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
pip install --upgrade pip setuptools wheel
echo ""

# Install PyTorch with ROCm
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Installing PyTorch with ROCm support..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/${PYTORCH_ROCM}

if [ $? -ne 0 ]; then
    echo "❌ Failed to install PyTorch"
    exit 1
fi
echo ""

# Verify PyTorch installation
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Verifying PyTorch installation..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python3 << 'EOF'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"ROCm available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"ROCm version: {torch.version.hip}")
    print(f"Device: {torch.cuda.get_device_name(0)}")
else:
    print("ERROR: ROCm not available in PyTorch!")
    exit(1)
EOF

if [ $? -ne 0 ]; then
    echo "❌ PyTorch verification failed"
    exit 1
fi
echo ""

# Install Transformers and related libraries
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Installing Transformers and training libraries..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

pip install transformers>=4.40.0
pip install datasets>=2.14.0
pip install accelerate>=0.26.0
pip install peft>=0.8.0
pip install trl>=0.7.0

echo ""

# Install additional utilities
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Installing additional utilities..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

pip install sentencepiece protobuf
pip install scipy einops
pip install tensorboard
pip install wandb

echo ""

# Try to install bitsandbytes (may not work on ROCm)
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Attempting to install bitsandbytes (optional)..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

pip install bitsandbytes 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  bitsandbytes installation failed (expected on ROCm)"
    echo "   Training will use FP16/BF16 instead of quantization."
else
    echo "✅ bitsandbytes installed"
fi

echo ""

# Final verification
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Verifying all dependencies..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python3 << 'EOF'
import sys

packages = {
    'torch': 'PyTorch',
    'transformers': 'Transformers',
    'datasets': 'Datasets',
    'peft': 'PEFT',
    'accelerate': 'Accelerate',
    'trl': 'TRL',
}

all_ok = True
for package, name in packages.items():
    try:
        __import__(package)
        print(f"✅ {name}")
    except ImportError:
        print(f"❌ {name} - FAILED")
        all_ok = False

if not all_ok:
    sys.exit(1)
EOF

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Some dependencies failed to install"
    exit 1
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ INSTALLATION COMPLETE!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Next steps:"
echo "  1. Verify system: ./amd_check_system.sh"
echo "  2. Start training: python3 amd_train_gemma3_cuad.py"
echo "  3. Monitor training: ./amd_monitor.sh --watch"
echo ""
echo "For more information, see README_AMD_MI50.md"
echo ""
