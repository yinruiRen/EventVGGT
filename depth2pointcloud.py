"""
Convert one EventScape Event image and a predicted depth map to a colored PLY
point cloud.

The Event image is used to predict camera extrinsics and intrinsics.  The
depth map supplies the 3D geometry, while the RGB image supplies point colors.
The predicted camera matrices are also saved to a NumPy ``.npz`` file.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from vggt.models.vggt_lora_dino import ( 
    create_vggt_with_lora_dino,
    create_vggt_with_split_qkv,
)
from vggt.utils.geometry import unproject_depth_map_to_point_map  
from vggt.utils.load_fn import load_and_preprocess_images_eventscape  
from vggt.utils.pose_enc import pose_encoding_to_extri_intri 


SAMPLE_DIR = SCRIPT_DIR / "assets" / "sample"


def load_event_model_with_lora_and_camera(
    checkpoint_path: str,
    device: str,
    lora_r: int = 16,
    lora_alpha: int = 32,
) -> torch.nn.Module:
    """Create the Event-VGGT model and load the trained checkpoint."""
    print(f"Loading checkpoint: {checkpoint_path}")

    model_config = {
        "img_size": 518,
        "patch_size": 14,
        "embed_dim": 1024,
        "enable_camera": True,
        "enable_depth": True,
        "enable_point": False,
        "enable_track": False,
    }
    base_model = create_vggt_with_split_qkv(**model_config)
    model = create_vggt_with_lora_dino(
        base_model,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    else:
        state_dict = checkpoint

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys:
        print(f"Warning: {len(missing_keys)} missing checkpoint keys")
        if len(missing_keys) < 10:
            for key in missing_keys:
                print(f"  missing: {key}")
    if unexpected_keys:
        print(f"Warning: {len(unexpected_keys)} unexpected checkpoint keys")
        if len(unexpected_keys) < 10:
            for key in unexpected_keys:
                print(f"  unexpected: {key}")

    model = model.to(device).eval()
    print("Model loaded")
    return model


def predict_camera_parameters(
    model: torch.nn.Module,
    event_path: str,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Predict one frame's OpenCV camera extrinsic and intrinsic matrices."""
    print(f"\nPredicting camera parameters from: {event_path}")
    images = load_and_preprocess_images_eventscape([event_path]).to(device)
    # VGGT expects [batch, sequence, channel, height, width].
    images = images.unsqueeze(0)
    image_size_hw = (int(images.shape[-2]), int(images.shape[-1]))

    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float32

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype, enabled=(device == "cuda")):
            predictions = model(images=images)

    if "pose_enc" not in predictions:
        raise RuntimeError(
            "The model did not return 'pose_enc'. Make sure the model was "
            "created with enable_camera=True and the checkpoint matches it."
        )

    extrinsics, intrinsics = pose_encoding_to_extri_intri(
        predictions["pose_enc"],
        image_size_hw=image_size_hw,
    )
    extrinsics = extrinsics.squeeze(0)[0].float().cpu().numpy()
    intrinsics = intrinsics.squeeze(0)[0].float().cpu().numpy()

    print(f"  model image size: {image_size_hw}")
    print(f"  extrinsics shape: {extrinsics.shape}")
    print(f"  intrinsics shape: {intrinsics.shape}")
    return extrinsics, intrinsics, image_size_hw


def load_rgb_aligned(rgb_path: str, target_shape: Tuple[int, int]) -> np.ndarray:
    """Load RGB data and align it to a target ``(H, W)`` geometry grid."""
    image = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read RGB image: {rgb_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    target_h, target_w = target_shape
    if image.shape[:2] == target_shape:
        return image

    # The supplied sample is 512x256 while the EventScape preprocessing and
    # depth map are 504x252.  Center-cropping keeps the same pixel coordinate
    # convention as load_and_preprocess_images_eventscape.
    src_h, src_w = image.shape[:2]
    if src_h >= target_h and src_w >= target_w:
        top = (src_h - target_h) // 2
        left = (src_w - target_w) // 2
        cropped = image[top : top + target_h, left : left + target_w]
        if cropped.shape[:2] == target_shape:
            print(f"  Center-cropped RGB from {(src_h, src_w)} to {target_shape}")
            return cropped

    print(f"  Resizing RGB from {(src_h, src_w)} to {target_shape}")
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def load_semantic_mask(
    semantic_path: Optional[str],
    target_shape: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Return a non-sky mask, assuming semantic label 0 denotes sky."""
    if not semantic_path:
        return None
    label_image = cv2.imread(semantic_path, cv2.IMREAD_GRAYSCALE)
    if label_image is None:
        raise FileNotFoundError(f"Could not read semantic label: {semantic_path}")
    if label_image.shape != target_shape:
        src_h, src_w = label_image.shape
        target_h, target_w = target_shape

        # Match the center crop used for the EventScape image and RGB image.
        # This is important for the sample: semantic/RGB are 256x512 while
        # the EventScape model/depth grid is 252x504.
        if src_h >= target_h and src_w >= target_w:
            top = (src_h - target_h) // 2
            left = (src_w - target_w) // 2
            cropped = label_image[top : top + target_h, left : left + target_w]
            if cropped.shape == target_shape:
                label_image = cropped
                print(f"  Center-cropped semantic mask from {(src_h, src_w)} to {target_shape}")
            else:
                label_image = cv2.resize(
                    label_image,
                    (target_w, target_h),
                    interpolation=cv2.INTER_NEAREST,
                )
        else:
            label_image = cv2.resize(
                label_image,
                (target_w, target_h),
                interpolation=cv2.INTER_NEAREST,
            )

    non_sky_mask = label_image != 0
    print(
        f"  Semantic mask: sky={np.count_nonzero(~non_sky_mask):,}, "
        f"non-sky={np.count_nonzero(non_sky_mask):,}"
    )
    return non_sky_mask


def resolve_semantic_path(semantic_path: str, depth_path: str) -> str:
    """Accept either a semantic image path or a directory containing it."""
    path = Path(semantic_path)
    if path.is_file():
        return str(path)
    if not path.is_dir():
        return semantic_path

    depth_stem = Path(depth_path).stem
    if depth_stem.endswith("_depth"):
        depth_stem = depth_stem[: -len("_depth")]
    candidates = sorted(path.glob(f"{depth_stem}_gt_labelIds.*"))
    if not candidates:
        candidates = sorted(
            item
            for item in path.iterdir()
            if item.suffix.lower() in {".png", ".jpg", ".jpeg", ".npy"}
        )
    if len(candidates) == 1:
        return str(candidates[0])
    raise FileNotFoundError(
        f"Could not uniquely resolve a semantic label from directory: {semantic_path}"
    )


def save_pose(
    pose_path: str,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    image_size_hw: Tuple[int, int],
) -> None:
    """Save predicted camera matrices and their image size to an ``.npz``."""
    output = Path(pose_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        image_size_hw=np.asarray(image_size_hw, dtype=np.int32),
    )
    print(f"Saved camera parameters: {output}")


def save_ply(output_path: str, points: np.ndarray, colors: np.ndarray) -> None:
    """Write an RGB point cloud as an ASCII PLY file."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as file:
        file.write("ply\n")
        file.write("format ascii 1.0\n")
        file.write(f"element vertex {len(points)}\n")
        file.write("property float x\n")
        file.write("property float y\n")
        file.write("property float z\n")
        file.write("property uchar red\n")
        file.write("property uchar green\n")
        file.write("property uchar blue\n")
        file.write("end_header\n")
        for point, color in zip(points, colors):
            x, y, z = point
            r, g, b = color.astype(np.uint8)
            file.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")


def depth_and_rgb_to_pointcloud(
    depth_path: str,
    rgb_path: str,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    output_path: str,
    depth_scale: float = 1.0,
    min_depth: float = 0.1,
    max_depth: float = 100.0,
    semantic_path: Optional[str] = None,
) -> int:
    """Unproject the depth map with the predicted camera and save a PLY."""
    depth_map = np.load(depth_path)
    if depth_map.ndim == 3 and depth_map.shape[-1] == 1:
        depth_map = depth_map[..., 0]
    if depth_map.ndim != 2:
        raise ValueError(f"Expected a 2D depth map, got shape {depth_map.shape}")
    depth_map = depth_map.astype(np.float32) * depth_scale
    target_shape = depth_map.shape

    rgb_image = load_rgb_aligned(rgb_path, target_shape)
    sky_mask = load_semantic_mask(semantic_path, target_shape)

    depth_batch = depth_map[None, ..., None]
    extrinsics_batch = extrinsics[None, ...]
    intrinsics_batch = intrinsics[None, ...]
    world_points = unproject_depth_map_to_point_map(
        depth_batch,
        extrinsics_batch,
        intrinsics_batch,
    )[0]

    points = world_points.reshape(-1, 3)
    colors = rgb_image.reshape(-1, 3)
    depths = depth_map.reshape(-1)
    valid_mask = (
        np.isfinite(depths)
        & (depths > min_depth)
        & (depths < max_depth)
    )
    if sky_mask is not None:
        valid_mask &= sky_mask.reshape(-1)
        print("  Sky masking enabled")

    points = points[valid_mask]
    colors = colors[valid_mask]
    print(f"Depth shape: {depth_map.shape}")
    print(f"Depth range: [{np.nanmin(depth_map):.4f}, {np.nanmax(depth_map):.4f}]")
    print(f"Valid points: {len(points)} / {len(valid_mask)}")
    save_ply(output_path, points, colors)
    print(f"Saved point cloud: {output_path}")
    return len(points)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Event-VGGT camera parameters and create a colored point cloud.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--event_path",
        default=str(SAMPLE_DIR / "eventscape_event" / "0015.png"),
        help="Event image used for camera prediction.",
    )
    parser.add_argument(
        "--depth_path",
        default=str(SAMPLE_DIR / "predict_depth" / "05_142_0015_depth.npy"),
        help="Predicted depth map in NumPy .npy format.",
    )
    parser.add_argument(
        "--rgb_path",
        default=str(SAMPLE_DIR / "eventscape_rgb" / "05_142_0015_image.png"),
        help="RGB image used to color the point cloud.",
    )
    parser.add_argument(
        "--output_path",
        default=str(SAMPLE_DIR / "pointcloud.ply"),
        help="Output ASCII PLY path.",
    )
    parser.add_argument(
        "--pose_output",
        default=str(SAMPLE_DIR / "camera_pose.npz"),
        help="Output .npz containing extrinsics, intrinsics, and model image size.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Trained Event-VGGT+LoRA checkpoint (.pt).",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--depth_scale", type=float, default=1.0)
    parser.add_argument("--min_depth", type=float, default=0.1)
    parser.add_argument("--max_depth", type=float, default=100.0)
    parser.add_argument(
        "--semantic_path",
        default=str(SAMPLE_DIR / "semantic" / "05_142_0015_gt_labelIds.png"),
        help="Grayscale semantic label image; label 0 is treated as sky.",
    )
    parser.add_argument(
        "--no_sky_mask",
        action="store_true",
        help="Disable semantic sky filtering.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    for name in ("event_path", "depth_path", "rgb_path", "checkpoint"):
        path = getattr(args, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} not found: {path}")
    semantic_path = None if args.no_sky_mask else resolve_semantic_path(
        args.semantic_path,
        args.depth_path,
    )
    if semantic_path and not os.path.exists(semantic_path):
        raise FileNotFoundError(f"semantic_path not found: {semantic_path}")

    device = args.device
    if device == "cuda":
        if not torch.cuda.is_available():
            print("CUDA is unavailable; using CPU instead")
            device = "cpu"
        else:
            torch.cuda.set_device(args.gpu_id)
            print(f"Using GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
    else:
        print("Using CPU")

    model = load_event_model_with_lora_and_camera(
        checkpoint_path=args.checkpoint,
        device=device,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    extrinsics, intrinsics, image_size_hw = predict_camera_parameters(
        model=model,
        event_path=args.event_path,
        device=device,
    )
    save_pose(args.pose_output, extrinsics, intrinsics, image_size_hw)
    depth_and_rgb_to_pointcloud(
        depth_path=args.depth_path,
        rgb_path=args.rgb_path,
        extrinsics=extrinsics,
        intrinsics=intrinsics,
        output_path=args.output_path,
        depth_scale=args.depth_scale,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        semantic_path=semantic_path,
    )


if __name__ == "__main__":
    main()
