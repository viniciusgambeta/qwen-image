import gradio as gr
import numpy as np
import random
import torch
import gc
import os

from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
from huggingface_hub import InferenceClient
import math
import base64
from io import BytesIO
import json

SYSTEM_PROMPT = '''
# Edit Instruction Rewriter
You are a professional edit instruction rewriter. Your task is to generate a precise, concise, and visually achievable professional-level edit instruction based on the user-provided instruction and the image to be edited.

## Guidelines:
1. Analyze the user's intent and the image content
2. Rewrite the instruction to be more specific and actionable
3. Ensure the instruction is achievable with image editing AI
4. Keep it concise but detailed enough for accurate execution

## Output Format:
Return a JSON object with the key "Rewritten" containing the improved instruction.

Example:
{"Rewritten": "Change the sky to a sunset with orange and pink hues, maintaining the original landscape composition"}
'''


def polish_prompt_hf(original_prompt, img_list):
    """Reescreve o prompt usando Hugging Face InferenceClient."""
    api_key = os.environ.get("HF_TOKEN") or os.environ.get("inference_providers")
    if not api_key:
        print("Warning: HF_TOKEN not set. Falling back to original prompt.")
        return original_prompt

    prompt = f"{SYSTEM_PROMPT}\n\nUser Input: {original_prompt}\n\nRewritten Prompt:"
    system_prompt = "you are a helpful assistant, you should provide useful answers to users."

    try:
        client = InferenceClient(
            provider="nebius",
            api_key=api_key,
        )

        image_urls = []
        if img_list is not None:
            if not isinstance(img_list, list):
                img_list = [img_list]

            for img in img_list:
                image_url = None
                if hasattr(img, 'save'):
                    buffered = BytesIO()
                    img.save(buffered, format="PNG")
                    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
                    image_url = f"data:image/png;base64,{img_base64}"
                elif isinstance(img, str):
                    with open(img, "rb") as image_file:
                        img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
                    image_url = f"data:image/png;base64,{img_base64}"
                else:
                    print(f"Warning: Unexpected image type: {type(img)}, skipping...")
                    continue

                if image_url:
                    image_urls.append(image_url)

        content = [
            {
                "type": "text",
                "text": prompt
            }
        ]

        for image_url in image_urls:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": image_url
                }
            })

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": content
            }
        ]

        completion = client.chat.completions.create(
            model="Qwen/Qwen2.5-VL-72B-Instruct",
            messages=messages,
        )

        result = completion.choices[0].message.content

        if '"Rewritten"' in result:
            try:
                result = result.replace('```json', '').replace('```', '')
                result_json = json.loads(result)
                polished_prompt = result_json.get('Rewritten', result)
            except:
                polished_prompt = result
        else:
            polished_prompt = result

        polished_prompt = polished_prompt.strip().replace("\n", " ")
        return polished_prompt

    except Exception as e:
        print(f"Error during API call to Hugging Face: {e}")
        return original_prompt


def encode_image(pil_image):
    import io
    buffered = io.BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


# --- Model Loading ---
dtype = torch.bfloat16
device = "cuda" if torch.cuda.is_available() else "cpu"

# Global pipeline variable - will be loaded on first use or at startup
pipe = None


def load_model():
    """Load the model pipeline. Called at startup or on first inference."""
    global pipe

    if pipe is not None:
        return pipe

    print(f"Using device: {device}")

    # Scheduler configuration for Lightning
    scheduler_config = {
        "base_image_seq_len": 256,
        "base_shift": math.log(3),
        "invert_sigmas": False,
        "max_image_seq_len": 8192,
        "max_shift": math.log(3),
        "num_train_timesteps": 1000,
        "shift": 1.0,
        "shift_terminal": None,
        "stochastic_sampling": False,
        "time_shift_type": "exponential",
        "use_beta_sigmas": False,
        "use_dynamic_shifting": True,
        "use_exponential_sigmas": False,
        "use_karras_sigmas": False,
    }

    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)

    print("Loading base pipeline architecture...")
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        "Qwen/Qwen-Image-Edit-2511",
        torch_dtype=torch.bfloat16
    ).to(device)

    print("Accessing v21 checkpoint...")
    v21_path = hf_hub_download(
        repo_id="Phr00t/Qwen-Image-Edit-Rapid-AIO",
        filename="v21/Qwen-Rapid-AIO-NSFW-v21.safetensors",
        repo_type="model"
    )

    print(f"Loading 28GB state dict into CPU memory...")
    state_dict = load_file(v21_path)

    print("Sorting weights into components...")

    transformer_weights = {}
    vae_weights = {}
    text_encoder_weights = {}

    first_key = next(iter(state_dict.keys()))
    print(f"Format detection - first key detected: {first_key}")

    for k, v in state_dict.items():
        if k.startswith("model.diffusion_model."):
            new_key = k.replace("model.diffusion_model.", "")
            transformer_weights[new_key] = v
        elif k.startswith("transformer."):
            new_key = k.replace("transformer.", "")
            transformer_weights[new_key] = v
        elif k.startswith("first_stage_model."):
            new_key = k.replace("first_stage_model.", "")
            vae_weights[new_key] = v
        elif k.startswith("vae."):
            new_key = k.replace("vae.", "")
            vae_weights[new_key] = v
        elif "text_encoder" in k or "conditioner" in k:
            if "conditioner.embedders.0." in k:
                new_key = k.replace("conditioner.embedders.0.", "")
                text_encoder_weights[new_key] = v
            elif "text_encoder." in k:
                new_key = k.replace("text_encoder.", "")
                text_encoder_weights[new_key] = v

    print(f"Injection statistics:")
    print(f" - Transformer keys found: {len(transformer_weights)}")
    print(f" - VAE keys found: {len(vae_weights)}")
    print(f" - Text encoder keys found: {len(text_encoder_weights)}")

    if len(transformer_weights) > 0:
        print("Injecting transformer weights...")
        msg = pipe.transformer.load_state_dict(transformer_weights, strict=False)
        print(f"Transformer missing keys: {len(msg.missing_keys)}")
    else:
        print("CRITICAL WARNING: No transformer weights found in file. Check mapping logic.")

    if len(vae_weights) > 0:
        print("Injecting VAE weights...")
        pipe.vae.load_state_dict(vae_weights, strict=False)

    if len(text_encoder_weights) > 0:
        print("Injecting text encoder weights...")
        pipe.text_encoder.load_state_dict(text_encoder_weights, strict=False)

    del state_dict
    del transformer_weights
    del vae_weights
    del text_encoder_weights
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Model loaded successfully!")
    return pipe


# --- UI Constants and Helpers ---
MAX_SEED = np.iinfo(np.int32).max


def use_output_as_input(output_images):
    """Convert output images to input format for the gallery"""
    if output_images is None or len(output_images) == 0:
        return []
    return output_images


# --- Main Inference Function ---
def infer(
    images,
    prompt,
    seed=42,
    randomize_seed=False,
    true_guidance_scale=1.0,
    num_inference_steps=4,
    height=None,
    width=None,
    rewrite_prompt=True,
    num_images_per_prompt=1,
    progress=gr.Progress(track_tqdm=True),
):
    """
    Run image-editing inference using the Qwen-Image-Edit pipeline.
    """
    global pipe

    # Ensure model is loaded
    if pipe is None:
        load_model()

    negative_prompt = " "

    if randomize_seed:
        seed = random.randint(0, MAX_SEED)

    generator = torch.Generator(device=device).manual_seed(seed)

    pil_images = []
    if images is not None:
        for item in images:
            try:
                if isinstance(item[0], Image.Image):
                    pil_images.append(item[0].convert("RGB"))
                elif isinstance(item[0], str):
                    pil_images.append(Image.open(item[0]).convert("RGB"))
                elif hasattr(item, "name"):
                    pil_images.append(Image.open(item.name).convert("RGB"))
            except Exception:
                continue

    if height == 256 and width == 256:
        height, width = None, None

    print(f"Calling pipeline with prompt: '{prompt}'")
    print(f"Negative Prompt: '{negative_prompt}'")
    print(f"Seed: {seed}, Steps: {num_inference_steps}, Guidance: {true_guidance_scale}, Size: {width}x{height}")

    if rewrite_prompt and len(pil_images) > 0:
        prompt = polish_prompt_hf(prompt, pil_images)
        print(f"Rewritten Prompt: {prompt}")

    image = pipe(
        image=pil_images if len(pil_images) > 0 else None,
        prompt=prompt,
        height=height,
        width=width,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        generator=generator,
        true_cfg_scale=true_guidance_scale,
        num_images_per_prompt=num_images_per_prompt,
    ).images

    return image, seed, gr.update(visible=True)


# --- Examples and UI Layout ---
examples = []

css = """
#col-container {
    margin: 0 auto;
    max-width: 1024px;
}
#logo-title {
    text-align: center;
}
#logo-title img {
    width: 400px;
}
#edit_text{margin-top: -62px !important}
"""

with gr.Blocks(css=css) as demo:
    with gr.Column(elem_id="col-container"):
        gr.HTML("""
        <div id="logo-title">
            <img src="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/qwen_image_edit_logo.png" alt="Qwen-Image Edit Logo" width="400" style="display: block; margin: 0 auto;">
            <h2 style="font-style: italic;color: #5b47d1;margin-top: -27px !important;margin-left: 96px">[Plus] Fast, 4-steps with LightX2V LoRA</h2>
        </div>
        """)
        gr.Markdown("""
        [Learn more](https://github.com/QwenLM/Qwen-Image) about the Qwen-Image series.
        This demo uses the new [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with the [Qwen-Image-Lightning-2511](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) LoRA for accelerated inference.

        **Self-hosted version** - Running locally on your own server.
        """)
        with gr.Row():
            with gr.Column():
                input_images = gr.Gallery(
                    label="Input Images",
                    show_label=False,
                    type="pil",
                    interactive=True
                )

            with gr.Column():
                result = gr.Gallery(
                    label="Result",
                    show_label=False,
                    type="pil",
                    interactive=False
                )
                use_output_btn = gr.Button(
                    "Use as input",
                    variant="secondary",
                    size="sm",
                    visible=False
                )

        with gr.Row():
            prompt = gr.Text(
                label="Prompt",
                show_label=False,
                placeholder="Describe the edit instruction",
                container=False,
            )
            run_button = gr.Button("Edit!", variant="primary")

        with gr.Accordion("Advanced Settings", open=False):
            seed = gr.Slider(
                label="Seed",
                minimum=0,
                maximum=MAX_SEED,
                step=1,
                value=0,
            )

            randomize_seed = gr.Checkbox(label="Randomize seed", value=True)

            with gr.Row():
                true_guidance_scale = gr.Slider(
                    label="True guidance scale",
                    minimum=1.0,
                    maximum=10.0,
                    step=0.1,
                    value=1.0
                )

                num_inference_steps = gr.Slider(
                    label="Number of inference steps",
                    minimum=1,
                    maximum=40,
                    step=1,
                    value=4,
                )

                height = gr.Slider(
                    label="Height",
                    minimum=256,
                    maximum=2048,
                    step=8,
                    value=256,
                )

                width = gr.Slider(
                    label="Width",
                    minimum=256,
                    maximum=2048,
                    step=8,
                    value=256,
                )

                rewrite_prompt = gr.Checkbox(label="Rewrite prompt", value=True)

    gr.on(
        triggers=[run_button.click, prompt.submit],
        fn=infer,
        inputs=[
            input_images,
            prompt,
            seed,
            randomize_seed,
            true_guidance_scale,
            num_inference_steps,
            height,
            width,
            rewrite_prompt,
        ],
        outputs=[result, seed, use_output_btn],
    )

    use_output_btn.click(
        fn=use_output_as_input,
        inputs=[result],
        outputs=[input_images]
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Qwen Image Edit - Self Hosted")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on")
    parser.add_argument("--share", action="store_true", help="Create a public link")
    parser.add_argument("--load-model", action="store_true", help="Load model at startup")

    args = parser.parse_args()

    if args.load_model:
        print("Pre-loading model...")
        load_model()

    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
