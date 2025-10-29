#!/bin/bash

# System Check Script for AMD Instinct MI50
# Verifies ROCm, Python, and all dependencies are correctly installed

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║   AMD Instinct MI50 System Verification                      ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

ERRORS=0
WARNINGS=0

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

success() {
    echo -e "${GREEN}✅ $1${NC}"
}

error() {
    echo -e "${RED}❌ $1${NC}"
    ((ERRORS++))
}

warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
    ((WARNINGS++))
}

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "SYSTEM INFORMATION"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# OS Info
if [ -f /etc/os-release ]; then
    . /etc/os-release
    success "OS: $NAME $VERSION"
else
    warning "Could not determine OS version"
fi

# Kernel
KERNEL=$(uname -r)
success "Kernel: $KERNEL"

# RAM
TOTAL_RAM=$(free -h | grep Mem | awk '{print $2}')
success "Total RAM: $TOTAL_RAM"

# Disk space
DISK_SPACE=$(df -h . | tail -1 | awk '{print $4}')
success "Available disk space: $DISK_SPACE"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "ROCm CHECK"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Check rocm-smi
if command -v rocm-smi &> /dev/null; then
    ROCM_VERSION=$(rocm-smi --version 2>&1 | grep -oP "(?<=version )[0-9.]+" || echo "unknown")
    success "ROCm SMI installed (version: $ROCM_VERSION)"
    
    echo ""
    echo "GPU Information:"
    rocm-smi --showproductname 2>/dev/null || rocm-smi
    echo ""
else
    error "rocm-smi not found! ROCm may not be installed."
fi

# Check rocminfo
if command -v rocminfo &> /dev/null; then
    success "rocminfo installed"
    
    # Check for MI50
    if rocminfo 2>/dev/null | grep -q "gfx906"; then
        success "AMD Instinct MI50 (gfx906) detected"
    else
        warning "gfx906 (MI50) not detected. Check GPU."
    fi
else
    error "rocminfo not found!"
fi

# Check ROCm path
if [ -d "/opt/rocm" ]; then
    success "ROCm path exists: /opt/rocm"
else
    warning "ROCm path /opt/rocm not found"
fi

# Check environment variables
echo ""
echo "Environment Variables:"
if [ -n "$ROCM_PATH" ]; then
    success "ROCM_PATH set: $ROCM_PATH"
else
    warning "ROCM_PATH not set (export ROCM_PATH=/opt/rocm)"
fi

if [ -n "$HSA_OVERRIDE_GFX_VERSION" ]; then
    if [ "$HSA_OVERRIDE_GFX_VERSION" == "9.0.6" ]; then
        success "HSA_OVERRIDE_GFX_VERSION correctly set: $HSA_OVERRIDE_GFX_VERSION"
    else
        warning "HSA_OVERRIDE_GFX_VERSION set to: $HSA_OVERRIDE_GFX_VERSION (should be 9.0.6 for MI50)"
    fi
else
    warning "HSA_OVERRIDE_GFX_VERSION not set (export HSA_OVERRIDE_GFX_VERSION=9.0.6)"
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "PYTHON CHECK"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Python version
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)
    
    if [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -ge 9 ] && [ "$PYTHON_MINOR" -le 11 ]; then
        success "Python version: $PYTHON_VERSION (supported)"
    else
        warning "Python version: $PYTHON_VERSION (recommended: 3.9-3.11)"
    fi
else
    error "Python 3 not found!"
fi

# pip
if command -v pip3 &> /dev/null; then
    success "pip3 installed"
else
    error "pip3 not found!"
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "PYTORCH & DEPENDENCIES CHECK"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Check PyTorch
python3 << 'EOF'
import sys

try:
    import torch
    print(f"✅ PyTorch version: {torch.__version__}")
    
    if torch.cuda.is_available():
        print(f"✅ ROCm available: Yes")
        print(f"✅ ROCm version: {torch.version.hip}")
        print(f"✅ Device count: {torch.cuda.device_count()}")
        print(f"✅ Device name: {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✅ Device memory: {mem_gb:.2f} GB")
        
        # Check BFloat16 support
        if torch.cuda.is_bf16_supported():
            print(f"✅ BFloat16 supported: Yes")
        else:
            print(f"⚠️  BFloat16 supported: No (will use FP16)")
    else:
        print(f"❌ ROCm available: No")
        sys.exit(1)
except ImportError:
    print("❌ PyTorch not installed!")
    sys.exit(1)
except Exception as e:
    print(f"❌ Error checking PyTorch: {e}")
    sys.exit(1)
EOF

if [ $? -ne 0 ]; then
    ((ERRORS++))
fi

echo ""

# Check other dependencies
check_package() {
    python3 -c "import $1" 2>/dev/null
    if [ $? -eq 0 ]; then
        VERSION=$(python3 -c "import $1; print($1.__version__)" 2>/dev/null || echo "unknown")
        success "$2 installed (version: $VERSION)"
    else
        error "$2 not installed (pip install $1)"
    fi
}

check_package "transformers" "Transformers"
check_package "datasets" "Datasets"
check_package "peft" "PEFT"
check_package "accelerate" "Accelerate"
check_package "trl" "TRL"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "CUDA/ROCm API TEST"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python3 << 'EOF'
import torch

try:
    # Create a simple tensor and move to GPU
    x = torch.randn(1000, 1000)
    x = x.to('cuda')
    
    # Simple operation
    y = torch.matmul(x, x)
    
    print("✅ GPU computation test: PASSED")
    print(f"   Created tensor of shape {x.shape} on GPU")
    print(f"   Performed matrix multiplication successfully")
    
except Exception as e:
    print(f"❌ GPU computation test: FAILED")
    print(f"   Error: {e}")
EOF

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "SUMMARY"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

if [ $ERRORS -eq 0 ] && [ $WARNINGS -eq 0 ]; then
    success "All checks passed! System ready for training."
elif [ $ERRORS -eq 0 ]; then
    warning "System mostly ready with $WARNINGS warning(s)."
    echo ""
    echo "Recommendations:"
    echo "  export ROCM_PATH=/opt/rocm"
    echo "  export HSA_OVERRIDE_GFX_VERSION=9.0.6"
    echo "  export PATH=\$ROCM_PATH/bin:\$PATH"
else
    error "Found $ERRORS error(s) and $WARNINGS warning(s)."
    echo ""
    echo "Please fix errors before proceeding with training."
fi

echo ""
