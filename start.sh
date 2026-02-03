#!/bin/bash

# Qwen Image Edit - Startup Script
# This script helps you start the Qwen Image Edit application

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== Qwen Image Edit - Self Hosted ===${NC}"
echo ""

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: Python 3 is not installed${NC}"
    exit 1
fi

# Check for CUDA
if python3 -c "import torch; print(torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    echo -e "${GREEN}CUDA is available${NC}"
else
    echo -e "${YELLOW}Warning: CUDA is not available. The model will run on CPU (very slow)${NC}"
fi

# Check VRAM
python3 -c "
import torch
if torch.cuda.is_available():
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {vram:.1f} GB')
    if vram < 24:
        print('Warning: This model requires ~24GB+ VRAM for optimal performance')
" 2>/dev/null || true

echo ""

# Parse arguments
HOST="0.0.0.0"
PORT=7860
SHARE=false
PRELOAD=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --host)
            HOST="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --share)
            SHARE=true
            shift
            ;;
        --preload)
            PRELOAD=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: ./start.sh [--host HOST] [--port PORT] [--share] [--preload]"
            exit 1
            ;;
    esac
done

# Build command
CMD="python3 app.py --host $HOST --port $PORT"

if [ "$SHARE" = true ]; then
    CMD="$CMD --share"
fi

if [ "$PRELOAD" = true ]; then
    CMD="$CMD --load-model"
fi

echo -e "${GREEN}Starting server on http://$HOST:$PORT${NC}"
echo "Command: $CMD"
echo ""

exec $CMD
