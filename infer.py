import os
import glob
import argparse
import numpy as np
import torch
from tqdm import tqdm

from vggt.models.vggt_lora_dino import create_vggt_with_split_qkv, create_vggt_with_lora_dino
from vggt.utils.load_fn import load_and_preprocess_images_eventscape


def load_model(checkpoint_path: str, device: str = "cuda",
               lora_r: int = 16, lora_alpha: int = 32) -> torch.nn.Module:
    """Load VGGT model with LoRA adapters from checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")

    # Create base model with split QKV (required for LoRA)
    base_model = create_vggt_with_split_qkv(
        img_size=518, patch_size=14, embed_dim=1024,
        enable_camera=False, enable_depth=True,
        enable_point=False, enable_track=False,
    )

    # Apply LoRA adapters
    model = create_vggt_with_lora_dino(base_model, lora_r=lora_r, lora_alpha=lora_alpha)

    # Load weights
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("model", ckpt)
    model.load_state_dict(state_dict, strict=False)

    model.eval()
    model = model.to(device)
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params)")
    return model


@torch.no_grad()
def predict_depth(model: torch.nn.Module, image_paths: list,
                  device: str = "cuda") -> np.ndarray:
    """Run depth prediction on a list of image paths. Returns [S, H, W]."""
    # load_and_preprocess_images_mvsec also can be used here if the input data is from MVSEC dataset
    images = load_and_preprocess_images_eventscape(image_paths).to(device)
    images = images.unsqueeze(0)  # add frame dimension: [1, B, 3, 252, 504]

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.get_device_capability()[0] >= 8) \
            else torch.float16 if device == "cuda" else torch.float32

    with torch.cuda.amp.autocast(dtype=dtype, enabled=(device == "cuda")):
        pred = model(images=images)

    depth = pred["depth"].squeeze(0).squeeze(-1)  # [B, H, W]
    return depth.cpu().numpy()


def process_single_image(model, img_path: str, output_dir: str, device: str):
    """Inference on a single image."""
    os.makedirs(output_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(img_path))[0]
    depth = predict_depth(model, [img_path], device)[0]
    np.save(os.path.join(output_dir, f"{name}_depth.npy"), depth)
    print(f"Saved: {output_dir}/{name}_depth.npy  (shape: {depth.shape})")


def process_directory(model, input_dir: str, output_dir: str, device: str,
                      seq_length: int = 1):
    """Inference on all images in a directory."""
    os.makedirs(output_dir, exist_ok=True)
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    paths = sorted(p for ext in exts for p in glob.glob(os.path.join(input_dir, ext)))

    if not paths:
        print(f"No images found in {input_dir}")
        return

    print(f"Processing {len(paths)} images (seq_length={seq_length})")

    for i in tqdm(range(0, len(paths), seq_length)):
        batch_paths = paths[i:i + seq_length]
        depths = predict_depth(model, batch_paths, device)

        for path, depth in zip(batch_paths, depths):
            name = os.path.splitext(os.path.basename(path))[0]
            np.save(os.path.join(output_dir, f"{name}_depth.npy"), depth)


def main():
    parser = argparse.ArgumentParser(
        description="EventVGGT: Event-to-Depth Inference")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained checkpoint (.pt)")
    parser.add_argument("--input", type=str, required=True,
                        help="Input image path or directory of event frames")
    parser.add_argument("--output", type=str, default="./output",
                        help="Output directory for depth predictions")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu"])
    parser.add_argument("--seq_length", type=int, default=1,
                        help="Number of frames processed as one temporal sequence")
    parser.add_argument("--lora_r", type=int, default=16,
                        help="LoRA rank (must match training)")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="LoRA alpha (must match training)")
    args = parser.parse_args()

    # Setup
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input not found: {args.input}")

    # Load model
    model = load_model(args.checkpoint, args.device, args.lora_r, args.lora_alpha)

    # Run inference
    if os.path.isfile(args.input):
        process_single_image(model, args.input, args.output, args.device)
    else:
        process_directory(model, args.input, args.output, args.device, args.seq_length)

    print("Done.")


if __name__ == "__main__":
    main()
