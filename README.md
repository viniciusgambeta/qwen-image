# Qwen Image Edit - Self Hosted

A self-hosted version of the [Qwen Image Edit](https://huggingface.co/spaces/signsur4739379373/qwen-image-edit-aio-lora) application for AI-powered image editing.

## Features

- AI-powered image editing using Qwen-Image-Edit-2511 model
- Fast inference with LightX2V LoRA (4 steps)
- Automatic prompt rewriting for better results
- Web interface powered by Gradio

## Requirements

### Hardware

- **GPU**: NVIDIA GPU with CUDA support
- **VRAM**: 24GB+ recommended (model is ~28GB)
- **RAM**: 32GB+ recommended
- **Storage**: ~50GB for model files

### Software

- Python 3.10+
- CUDA 12.1+
- Git LFS (for downloading models)

## Installation

### Option 1: Direct Installation

```bash
# Clone the repository
git clone <this-repo>
cd qwen-image

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Run installation script
./install.sh
```

### Option 2: Docker

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build manually
docker build -t qwen-image-edit .
docker run --gpus all -p 7860:7860 qwen-image-edit
```

## Usage

### Starting the Server

```bash
# Basic start
./start.sh

# With custom port
./start.sh --port 8080

# With public share link (via Gradio)
./start.sh --share

# Pre-load model at startup
./start.sh --preload

# All options
./start.sh --host 0.0.0.0 --port 7860 --share --preload
```

### Direct Python

```bash
python app.py --host 0.0.0.0 --port 7860
```

### Access the Web Interface

Open your browser and navigate to:
```
http://localhost:7860
```

## Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `HF_TOKEN` | HuggingFace API token for prompt rewriting | Optional |

Set the token:
```bash
export HF_TOKEN=your_huggingface_token
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--host` | 0.0.0.0 | Host to bind to |
| `--port` | 7860 | Port to listen on |
| `--share` | false | Create a public Gradio link |
| `--load-model` | false | Pre-load model at startup |

## How It Works

1. **Upload Images**: Add one or more images to the input gallery
2. **Enter Prompt**: Describe the edit you want to make
3. **Adjust Settings** (optional): Configure seed, steps, guidance scale
4. **Click Edit**: Wait for the AI to process your request
5. **Use Output**: Click "Use as input" to chain edits

## Model Information

This application uses:
- **Base Model**: [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
- **Weights**: [Qwen-Rapid-AIO-NSFW-v21](https://huggingface.co/Phr00t/Qwen-Image-Edit-Rapid-AIO)
- **Prompt Rewriting**: Qwen2.5-VL-72B-Instruct (optional, requires HF_TOKEN)

## Troubleshooting

### CUDA Out of Memory

- Reduce image resolution in the settings
- Close other GPU applications
- Consider using a GPU with more VRAM

### Model Download Fails

- Ensure you have enough disk space (~50GB)
- Check your internet connection
- Try setting `HF_HUB_ENABLE_HF_TRANSFER=1` for faster downloads

### Slow Inference

- Ensure CUDA is properly detected
- Use the default 4 inference steps
- Keep images at reasonable resolutions

## Credits

- Original Space: [signsur4739379373/qwen-image-edit-aio-lora](https://huggingface.co/spaces/signsur4739379373/qwen-image-edit-aio-lora)
- Qwen Team for the base model
- Phr00t for the optimized weights

## License

Please refer to the original model licenses:
- [Qwen-Image-Edit License](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)
