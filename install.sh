#!/bin/bash

# Qwen Image Edit - Installation Script
# This script sets up the environment for Qwen Image Edit

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== Qwen Image Edit - Installation ===${NC}"
echo ""

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: Python 3 is not installed${NC}"
    echo "Please install Python 3.10 or later"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo -e "Python version: ${GREEN}$PYTHON_VERSION${NC}"

# Check if we're in a virtual environment
if [ -z "$VIRTUAL_ENV" ]; then
    echo -e "${YELLOW}Warning: Not running in a virtual environment${NC}"
    echo "It's recommended to create a virtual environment first:"
    echo ""
    echo "  python3 -m venv venv"
    echo "  source venv/bin/activate"
    echo ""
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Install PyTorch with CUDA support first
echo ""
echo -e "${GREEN}Installing PyTorch with CUDA support...${NC}"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
echo ""
echo -e "${GREEN}Installing requirements...${NC}"
pip install -r requirements.txt

# Verify installation
echo ""
echo -e "${GREEN}Verifying installation...${NC}"
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
"

python3 -c "
import gradio
print(f'Gradio version: {gradio.__version__}')
"

python3 -c "
import diffusers
print(f'Diffusers version: {diffusers.__version__}')
"

echo ""
echo -e "${GREEN}Installation complete!${NC}"
echo ""
echo "To start the application:"
echo "  ./start.sh"
echo ""
echo "Or with options:"
echo "  ./start.sh --port 8080 --share --preload"
echo ""
echo "Set HF_TOKEN environment variable for prompt rewriting feature:"
echo "  export HF_TOKEN=your_huggingface_token"
