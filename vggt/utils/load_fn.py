# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from PIL import Image
from torchvision import transforms as TF
import numpy as np


def load_and_preprocess_images_square(image_path_list, target_size=1024):
    """
    Load and preprocess images by center padding to square and resizing to target size.
    Also returns the position information of original pixels after transformation.

    Args:
        image_path_list (list): List of paths to image files
        target_size (int, optional): Target size for both width and height. Defaults to 518.

    Returns:
        tuple: (
            torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, target_size, target_size),
            torch.Tensor: Array of shape (N, 5) containing [x1, y1, x2, y2, width, height] for each image
        )

    Raises:
        ValueError: If the input list is empty
    """
    # Check for empty list
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")

    images = []
    original_coords = []  # Renamed from position_info to be more descriptive
    to_tensor = TF.ToTensor()

    for image_path in image_path_list:
        # Open image
        img = Image.open(image_path)

        # If there's an alpha channel, blend onto white background
        if img.mode == "RGBA":
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)

        # Convert to RGB
        img = img.convert("RGB")

        # Get original dimensions
        width, height = img.size

        # Make the image square by padding the shorter dimension
        max_dim = max(width, height)

        # Calculate padding
        left = (max_dim - width) // 2
        top = (max_dim - height) // 2

        # Calculate scale factor for resizing
        scale = target_size / max_dim

        # Calculate final coordinates of original image in target space
        x1 = left * scale
        y1 = top * scale
        x2 = (left + width) * scale
        y2 = (top + height) * scale

        # Store original image coordinates and scale
        original_coords.append(np.array([x1, y1, x2, y2, width, height]))

        # Create a new black square image and paste original
        square_img = Image.new("RGB", (max_dim, max_dim), (0, 0, 0))
        square_img.paste(img, (left, top))

        # Resize to target size
        square_img = square_img.resize((target_size, target_size), Image.Resampling.BICUBIC)

        # Convert to tensor
        img_tensor = to_tensor(square_img)
        images.append(img_tensor)

    # Stack all images
    images = torch.stack(images)
    original_coords = torch.from_numpy(np.array(original_coords)).float()

    # Add additional dimension if single image to ensure correct shape
    if len(image_path_list) == 1:
        if images.dim() == 3:
            images = images.unsqueeze(0)
            original_coords = original_coords.unsqueeze(0)

    return images, original_coords


def load_and_preprocess_images(image_path_list, mode="crop"):
    """
    A quick start function to load and preprocess images for model input.
    This assumes the images should have the same shape for easier batching, but our model can also work well with different shapes.

    Args:
        image_path_list (list): List of paths to image files
        mode (str, optional): Preprocessing mode, either "crop" or "pad".
                             - "crop" (default): Sets width to 518px and center crops height if needed.
                             - "pad": Preserves all pixels by making the largest dimension 518px
                               and padding the smaller dimension to reach a square shape.

    Returns:
        torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, H, W)

    Raises:
        ValueError: If the input list is empty or if mode is invalid

    Notes:
        - Images with different dimensions will be padded with white (value=1.0)
        - A warning is printed when images have different shapes
        - When mode="crop": The function ensures width=518px while maintaining aspect ratio
          and height is center-cropped if larger than 518px
        - When mode="pad": The function ensures the largest dimension is 518px while maintaining aspect ratio
          and the smaller dimension is padded to reach a square shape (518x518)
        - Dimensions are adjusted to be divisible by 14 for compatibility with model requirements
    """
    # Check for empty list
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")

    # Validate mode
    if mode not in ["crop", "pad"]:
        raise ValueError("Mode must be either 'crop' or 'pad'")

    images = []
    shapes = set()
    to_tensor = TF.ToTensor()
    target_size = 518

    # First process all images and collect their shapes
    for image_path in image_path_list:
        # Open image
        img = Image.open(image_path)

        # If there's an alpha channel, blend onto white background:
        if img.mode == "RGBA":
            # Create white background
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            # Alpha composite onto the white background
            img = Image.alpha_composite(background, img)

        # Now convert to "RGB" (this step assigns white for transparent areas)
        img = img.convert("RGB")

        width, height = img.size

        if mode == "pad":
            # Make the largest dimension 518px while maintaining aspect ratio
            if width >= height:
                new_width = target_size
                new_height = round(height * (new_width / width) / 14) * 14  # Make divisible by 14
            else:
                new_height = target_size
                new_width = round(width * (new_height / height) / 14) * 14  # Make divisible by 14
        else:  # mode == "crop"
            # Original behavior: set width to 518px
            new_width = target_size
            # Calculate height maintaining aspect ratio, divisible by 14
            new_height = round(height * (new_width / width) / 14) * 14

        # Resize with new dimensions (width, height)
        img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        img = to_tensor(img)  # Convert to tensor (0, 1)

        # Center crop height if it's larger than 518 (only in crop mode)
        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            img = img[:, start_y : start_y + target_size, :]

        # For pad mode, pad to make a square of target_size x target_size
        if mode == "pad":
            h_padding = target_size - img.shape[1]
            w_padding = target_size - img.shape[2]

            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                # Pad with white (value=1.0)
                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )

        shapes.add((img.shape[1], img.shape[2]))
        images.append(img)

    # Check if we have different shapes
    # In theory our model can also work well with different shapes
    if len(shapes) > 1:
        print(f"Warning: Found images with different shapes: {shapes}")
        # Find maximum dimensions
        max_height = max(shape[0] for shape in shapes)
        max_width = max(shape[1] for shape in shapes)

        # Pad images if necessary
        padded_images = []
        for img in images:
            h_padding = max_height - img.shape[1]
            w_padding = max_width - img.shape[2]

            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )
            padded_images.append(img)
        images = padded_images

    images = torch.stack(images)  # concatenate images

    # Ensure correct shape when single image
    if len(image_path_list) == 1:
        # Verify shape is (1, C, H, W)
        if images.dim() == 3:
            images = images.unsqueeze(0)

    return images

def center_crop_ptb(input_data, target_shape=(252, 504)):
    # target_h 252, target_w 504
    target_h, target_w = target_shape

    if input_data is None:
        return None

    ndim = len(input_data.shape)

    if ndim == 2:  # (H, W)
        h, w = input_data.shape
        if h < target_h or w < target_w:
            raise ValueError("Target shape should be smaller than the input shape")
        top = (h - target_h) // 2
        left = (w - target_w) // 2
        return input_data[top:top + target_h, left:left + target_w]

    elif ndim == 3:
        # HWC
        if input_data.shape[2] in (1, 3):
            h, w, _ = input_data.shape
            if h < target_h or w < target_w:
                raise ValueError("Target shape should be smaller than the input shape")
            top = (h - target_h) // 2
            left = (w - target_w) // 2
            return input_data[top:top + target_h, left:left + target_w, :]

        # CHW
        elif input_data.shape[0] in (1, 3):
            _, h, w = input_data.shape
            if h < target_h or w < target_w:
                raise ValueError("Target shape should be smaller than the input shape")
            top = (h - target_h) // 2
            left = (w - target_w) // 2
            return input_data[:, top:top + target_h, left:left + target_w]

    raise ValueError(f"Unsupported input shape for center_crop_ptb: {input_data.shape}")



def load_and_preprocess_images_eventscape(image_path_list):
    """
    Load EventScape images and directly center-crop to the target shape using center_crop_ptb.

    No padding and no rounding to multiples of 14. If an image is smaller than
    the target shape, a ValueError will be raised (from center_crop_ptb).

    Returns a tensor of shape (N, 3, 252, 504) for RGB inputs.
    """
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")

    images = []
    to_tensor = TF.ToTensor()
    target_shape = (252, 504)

    for image_path in image_path_list:
        img = Image.open(image_path)

        # Blend RGBA onto white background if needed, then convert to RGB
        if img.mode == "RGBA":
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)
        img = img.convert("RGB")

        img_t = to_tensor(img)  # (3, H, W)

        # Direct center crop to target shape without padding or rounding
        img_t = center_crop_ptb(img_t, target_shape=target_shape)  # (3, 252, 504)

        images.append(img_t)

    images = torch.stack(images)  # (N, 3, 252, 504)

    # Ensure shape is (1, 3, 252, 504) when single image
    if len(image_path_list) == 1 and images.dim() == 3:
        images = images.unsqueeze(0)

    return images

def load_and_preprocess_images_mvsec(image_path_list):
    """
    Load EventScape images and directly center-crop to the target shape using center_crop_ptb.

    No padding and no rounding to multiples of 14. If an image is smaller than
    the target shape, a ValueError will be raised (from center_crop_ptb).

    Returns a tensor of shape (N, 3, 252, 504) for RGB inputs.
    """
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")

    images = []
    to_tensor = TF.ToTensor()
    target_shape = (252, 336)

    for image_path in image_path_list:
        img = Image.open(image_path)

        # Blend RGBA onto white background if needed, then convert to RGB
        if img.mode == "RGBA":
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(background, img)
        img = img.convert("RGB")

        img_t = to_tensor(img)  # (3, H, W)

        # Direct center crop to target shape without padding or rounding
        img_t = center_crop_ptb(img_t, target_shape=target_shape)  # (3, 252, 504)

        images.append(img_t)

    images = torch.stack(images)  # (N, 3, 252, 504)

    # Ensure shape is (1, 3, 252, 504) when single image
    if len(image_path_list) == 1 and images.dim() == 3:
        images = images.unsqueeze(0)

    return images


def load_and_preprocess_images_batch(batch, mode="crop"):
    """
    Preprocess images in a batch similar to load_and_preprocess_images but works directly with batch tensors.
    This function handles both RGB images and event images in the batch.
    
    Args:
        batch (dict): Batch dictionary containing 'images' and/or 'events' tensors
        mode (str, optional): Preprocessing mode, either "crop" or "pad".
                            - "crop": Sets width to 518px and center crops height if needed.
                            - "pad": Preserves all pixels by making the largest dimension 518px
                              and padding the smaller dimension to reach a square shape.
    
    Returns:
        dict: Processed batch with preprocessed images
    """
    if not isinstance(batch, dict):
        raise ValueError("Input batch must be a dictionary")
    
    target_size = 518
    to_tensor = TF.ToTensor()
    
    # Process both RGB images and event images if they exist in the batch
    for key in ['images', 'events']:
        if key not in batch:
            continue
        
        images = batch[key]
        # Handle 5D input (B, S, C, H, W) -> take first frame
        if len(images.shape) == 5:
            B, S, C, H, W = images.shape
            images = images[:, 0]  # Take the first frame from sequence
        elif len(images.shape) == 4:
            B, C, H, W = images.shape
        else:
            raise ValueError(f"Expected 4D tensor (B,C,H,W) or 5D tensor (B,S,C,H,W), but got shape {images.shape} for key {key}")
        processed_images = []
        
        for b in range(B):
            img = images[b]  # (C, H, W)
            
            if mode == "pad":
                # Make the largest dimension 518px while maintaining aspect ratio
                if W >= H:
                    new_width = target_size
                    new_height = round(H * (new_width / W) / 14) * 14  # Make divisible by 14
                else:
                    new_height = target_size
                    new_width = round(W * (new_height / H) / 14) * 14  # Make divisible by 14
            else:  # mode == "crop"
                # Set width to 518px
                new_width = target_size
                # Calculate height maintaining aspect ratio, divisible by 14
                new_height = round(H * (new_width / W) / 14) * 14
            
            # Resize the image
            img_resized = torch.nn.functional.interpolate(
                img.unsqueeze(0),  # Add batch dimension for interpolate
                size=(new_height, new_width),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)  # Remove batch dimension
            
            # Center crop height if it's larger than 518 (only in crop mode)
            if mode == "crop" and new_height > target_size:
                start_y = (new_height - target_size) // 2
                img_resized = img_resized[:, start_y:start_y + target_size, :]
            
            # For pad mode, pad to make a square of target_size x target_size
            if mode == "pad":
                h_padding = target_size - img_resized.shape[1]
                w_padding = target_size - img_resized.shape[2]
                
                if h_padding > 0 or w_padding > 0:
                    pad_top = h_padding // 2
                    pad_bottom = h_padding - pad_top
                    pad_left = w_padding // 2
                    pad_right = w_padding - pad_left
                    
                    # Pad with white (value=1.0)
                    img_resized = torch.nn.functional.pad(
                        img_resized,
                        (pad_left, pad_right, pad_top, pad_bottom),
                        mode="constant",
                        value=1.0
                    )
            
            processed_images.append(img_resized)
        
        # Stack processed images back into a batch
        batch[key] = torch.stack(processed_images)
    
    return batch
