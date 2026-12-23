# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import math
import random
from PIL import Image

import cv2
import numpy as np
import torch
from torchvision import transforms
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode


class MaxLongEdgeMinShortEdgeResize(torch.nn.Module):
    """Resize the input image so that its longest side and shortest side are within a specified range,
    ensuring that both sides are divisible by a specified stride.

    Args:
        max_size (int): Maximum size for the longest edge of the image.
        min_size (int): Minimum size for the shortest edge of the image.
        stride (int): Value by which the height and width of the image must be divisible.
        max_pixels (int): Maximum pixels for the full image.
        interpolation (InterpolationMode): Desired interpolation enum defined by
            :class:`torchvision.transforms.InterpolationMode`. Default is ``InterpolationMode.BILINEAR``.
            If input is Tensor, only ``InterpolationMode.NEAREST``, ``InterpolationMode.NEAREST_EXACT``,
            ``InterpolationMode.BILINEAR``, and ``InterpolationMode.BICUBIC`` are supported.
            The corresponding Pillow integer constants, e.g., ``PIL.Image.BILINEAR`` are also accepted.
        antialias (bool, optional): Whether to apply antialiasing (default is True).
    """

    def __init__(
        self, 
        max_size: int, 
        min_size: int, 
        stride: int, 
        max_pixels: int,
        interpolation=InterpolationMode.BICUBIC, 
        antialias=True
    ):
        super().__init__()
        self.max_size = max_size
        self.min_size = min_size
        self.stride = stride
        self.max_pixels = max_pixels
        self.interpolation = interpolation
        self.antialias = antialias

    def _make_divisible(self, value, stride):
        """Ensure the value is divisible by the stride."""
        return max(stride, int(round(value / stride) * stride))

    def _apply_scale(self, width, height, scale):
        new_width = round(width * scale)
        new_height = round(height * scale)
        new_width = self._make_divisible(new_width, self.stride)
        new_height = self._make_divisible(new_height, self.stride)
        return new_width, new_height

    def forward(self, img, img_num=1):
        """
        Args:
            img (PIL Image): Image to be resized.
            img_num (int): Number of images, used to change max_tokens.
        Returns:
            PIL Image or Tensor: Rescaled image with divisible dimensions.
        """
        if isinstance(img, torch.Tensor):
            height, width = img.shape[-2:]
        else:
            width, height = img.size

        scale = min(self.max_size / max(width, height), 1.0)
        scale = max(scale, self.min_size / min(width, height))
        new_width, new_height = self._apply_scale(width, height, scale)

        # Ensure the number of pixels does not exceed max_pixels
        if new_width * new_height > self.max_pixels / img_num:
            scale = self.max_pixels / img_num / (new_width * new_height)
            new_width, new_height = self._apply_scale(new_width, new_height, scale)

        # Ensure longest edge does not exceed max_size
        if max(new_width, new_height) > self.max_size:
            scale = self.max_size / max(new_width, new_height)
            new_width, new_height = self._apply_scale(new_width, new_height, scale)

        return F.resize(img, (new_height, new_width), self.interpolation, antialias=self.antialias)


class FixedSizeResize(torch.nn.Module):
    """Resize directly to a configured ``[height, width]`` without preserving aspect ratio."""

    def __init__(
        self,
        size,
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ):
        super().__init__()
        if isinstance(size, int):
            size = (size, size)
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError("fixed_image_size must be an int or [height, width]")
        self.size = tuple(int(value) for value in size)
        if any(value <= 0 for value in self.size):
            raise ValueError("fixed_image_size dimensions must be positive")
        self.interpolation = interpolation
        self.antialias = antialias

    def forward(self, img, img_num=1):
        del img_num
        return F.resize(
            img,
            self.size,
            self.interpolation,
            antialias=self.antialias,
        )


class MaxAreaResize(torch.nn.Module):
    """Resize near a pixel-area budget while preserving the source aspect ratio.

    The continuous target uses one isotropic scale whose area is exactly
    ``max_area``.  Since model inputs must be divisible by ``stride``, the final
    dimensions are selected on the stride grid to stay as close as possible to
    that continuous target without exceeding the area budget.

    Small images are intentionally upsampled: this mode is a token-budget mode,
    not merely a maximum-size guard.
    """

    def __init__(
        self,
        max_area,
        stride,
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ):
        super().__init__()
        self.max_area = int(max_area)
        self.stride = int(stride)
        if self.max_area < 1:
            raise ValueError("max_image_area must be positive")
        if self.stride < 1:
            raise ValueError("image_stride must be positive")
        if self.max_area < self.stride ** 2:
            raise ValueError(
                "max_image_area must fit at least one image_stride x image_stride patch"
            )
        self.interpolation = interpolation
        self.antialias = antialias

    def _aligned_size(self, width, height):
        width = int(width)
        height = int(height)
        if width < 1 or height < 1:
            raise ValueError(f"Image dimensions must be positive, got {(width, height)}")

        scale = math.sqrt(self.max_area / float(width * height))
        target_patch_width = width * scale / self.stride
        target_patch_height = height * scale / self.stride
        max_patch_area = self.max_area // (self.stride ** 2)

        # Search the small integer patch grid.  Distance to the continuous
        # isotropic target is the primary objective; token count breaks ties.
        best = None
        for patch_height in range(1, max_patch_area + 1):
            max_patch_width = max_patch_area // patch_height
            if max_patch_width < 1:
                continue
            ideal_width = min(target_patch_width, float(max_patch_width))
            width_candidates = {
                max(1, min(max_patch_width, int(math.floor(ideal_width)))),
                max(1, min(max_patch_width, int(math.ceil(ideal_width)))),
                max_patch_width,
            }
            for patch_width in width_candidates:
                distance = (
                    math.log(patch_width / target_patch_width) ** 2
                    + math.log(patch_height / target_patch_height) ** 2
                )
                patch_area = patch_width * patch_height
                candidate = (distance, -patch_area, patch_width, patch_height)
                if best is None or candidate < best:
                    best = candidate

        _, _, patch_width, patch_height = best
        return patch_width * self.stride, patch_height * self.stride

    def forward(self, img, img_num=1):
        del img_num
        if isinstance(img, torch.Tensor):
            height, width = img.shape[-2:]
        else:
            width, height = img.size
        new_width, new_height = self._aligned_size(width, height)
        return F.resize(
            img,
            (new_height, new_width),
            self.interpolation,
            antialias=self.antialias,
        )


class TrainingImageAugmentation:
    """Opt-in Verse training augmentation before deterministic image preprocessing.

    Crop scale is an area fraction; preserve the original aspect ratio and
    resize back to the original dimensions so image/token budgets stay fixed.
    """

    def __init__(self, color_jitter=None, random_crop=None, intrinsic_view=None):
        color = dict(color_jitter or {})
        crop_config = dict(random_crop or {})
        color_enabled = color.pop("enabled", False)
        self.color_jitter = (
            transforms.ColorJitter(**color) if color_enabled else None
        )
        self.crop_enabled = crop_config.pop("enabled", False)
        self.crop_scale = tuple(crop_config.pop("scale", (0.9, 1.0)))
        if crop_config:
            raise ValueError(f"Unknown random_crop options: {sorted(crop_config)}")
        if (len(self.crop_scale) != 2
                or not 0 < self.crop_scale[0] <= self.crop_scale[1] <= 1):
            raise ValueError("random_crop.scale must satisfy 0 < min <= max <= 1")
        self.intrinsic_view = intrinsic_view

    def __call__(self, image, rng):
        geometry = None
        if self.crop_enabled:
            width, height = image.size
            scale = math.sqrt(float(rng.uniform(*self.crop_scale)))
            crop_width = max(1, min(width, round(width * scale)))
            crop_height = max(1, min(height, round(height * scale)))
            left = int(rng.integers(width - crop_width + 1))
            top = int(rng.integers(height - crop_height + 1))
            geometry = (left / width, top / height,
                        crop_width / width, crop_height / height)
            image = F.resized_crop(
                image, top, left, crop_height, crop_width, (height, width),
                interpolation=InterpolationMode.BICUBIC, antialias=True,
            )
        if self.color_jitter is not None:
            image = self.color_jitter(image)
        return image, geometry

    @staticmethod
    def adjust_intrinsic(values, geometry):
        """Adjust normalized [fx/W, fy/H, 2cx/W-1, 2cy/H-1] for a crop."""
        if geometry is None:
            return values
        left, top, scale_x, scale_y = geometry
        values = np.asarray(values, dtype=np.float32).copy()
        values[0] /= scale_x
        values[1] /= scale_y
        values[2] = (values[2] + 1.0 - 2.0 * left) / scale_x - 1.0
        values[3] = (values[3] + 1.0 - 2.0 * top) / scale_y - 1.0
        return values


class ImageTransform:
    def __init__(
        self, 
        max_image_size=None,
        min_image_size=None,
        image_stride=16,
        max_pixels=14*14*9*1024,
        image_mean=[0.5, 0.5, 0.5], 
        image_std=[0.5, 0.5, 0.5],
        fixed_image_size=None,
        max_image_area=None,
    ):
        self.stride = image_stride

        if fixed_image_size is not None and max_image_area is not None:
            raise ValueError(
                "ImageTransform cannot combine fixed_image_size and max_image_area"
            )
        if fixed_image_size is not None:
            self.resize_transform = FixedSizeResize(fixed_image_size)
            height, width = self.resize_transform.size
            if height % image_stride or width % image_stride:
                raise ValueError(
                    f"fixed_image_size {(height, width)} must be divisible by "
                    f"image_stride={image_stride}"
                )
        elif max_image_area is not None:
            if max_image_size is not None or min_image_size is not None:
                raise ValueError(
                    "ImageTransform cannot combine max_image_area with "
                    "max_image_size/min_image_size"
                )
            self.resize_transform = MaxAreaResize(
                max_area=max_image_area,
                stride=image_stride,
            )
        else:
            if max_image_size is None or min_image_size is None:
                raise ValueError(
                    "ImageTransform requires fixed_image_size, max_image_area, "
                    "or both max_image_size and min_image_size"
                )
            self.resize_transform = MaxLongEdgeMinShortEdgeResize(
                max_size=max_image_size,
                min_size=min_image_size,
                stride=image_stride,
                max_pixels=max_pixels,
            )
        self.to_tensor_transform = transforms.ToTensor()
        self.normalize_transform = transforms.Normalize(mean=image_mean, std=image_std, inplace=True)

    def __call__(self, img, img_num=1):
        img = self.resize_transform(img, img_num=img_num)
        img = self.to_tensor_transform(img)
        img = self.normalize_transform(img)
        return img


def decolorization(image):
    gray_image = image.convert('L')
    return Image.merge(image.mode, [gray_image] * 3) if image.mode in ('RGB', 'L') else gray_image


def downscale(image, scale_factor):
    new_width = int(round(image.width * scale_factor))
    new_height = int(round(image.height * scale_factor))
    new_width = max(1, new_width)
    new_height = max(1, new_height)
    return image.resize((new_width, new_height), resample=Image.BICUBIC)


def crop(image, crop_factors):
    target_h, target_w = crop_factors
    img_w, img_h = image.size

    if target_h > img_h or target_w > img_w:
        raise ValueError("Crop size exceeds image dimensions")

    x = random.randint(0, img_w - target_w)
    y = random.randint(0, img_h - target_h)

    return image.crop((x, y, x + target_w, y + target_h)), [[x, y], [x + target_w, y + target_h]]


def motion_blur_opencv(image, kernel_size=15, angle=0):
    # 线性核
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = np.ones(kernel_size, dtype=np.float32)

    # 旋转核
    center = (kernel_size / 2 - 0.5, kernel_size / 2 - 0.5)
    M = cv2.getRotationMatrix2D(center, angle, 1)
    rotated_kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))

    # 归一化核
    rotated_kernel /= rotated_kernel.sum() if rotated_kernel.sum() != 0 else 1

    img = np.array(image)
    if img.ndim == 2:
        blurred = cv2.filter2D(img, -1, rotated_kernel, borderType=cv2.BORDER_REFLECT)
    else:
        # 对于彩色图像，各通道独立卷积
        blurred = np.zeros_like(img)
        for c in range(img.shape[2]):
            blurred[..., c] = cv2.filter2D(img[..., c], -1, rotated_kernel, borderType=cv2.BORDER_REFLECT)

    return Image.fromarray(blurred.astype(np.uint8))


def shuffle_patch(image, num_splits, gap_size=2):
    """将图像分割为块（允许尺寸不整除），随机打乱后拼接，块间保留间隙"""
    h_splits, w_splits = num_splits
    img_w, img_h = image.size

    base_patch_h = img_h // h_splits
    patch_heights = [base_patch_h] * (h_splits - 1)
    patch_heights.append(img_h - sum(patch_heights))

    base_patch_w = img_w // w_splits
    patch_widths = [base_patch_w] * (w_splits - 1)
    patch_widths.append(img_w - sum(patch_widths))

    patches = []
    current_y = 0
    for i in range(h_splits):
        current_x = 0
        patch_h = patch_heights[i]
        for j in range(w_splits):
            patch_w = patch_widths[j]
            patch = image.crop((current_x, current_y, current_x + patch_w, current_y + patch_h))
            patches.append(patch)
            current_x += patch_w
        current_y += patch_h

    random.shuffle(patches)

    total_width = sum(patch_widths) + (w_splits - 1) * gap_size
    total_height = sum(patch_heights) + (h_splits - 1) * gap_size
    new_image = Image.new(image.mode, (total_width, total_height), color=(255, 255, 255))

    current_y = 0  # 当前行的起始 Y 坐标
    patch_idx = 0  # 当前处理的块索引
    for i in range(h_splits):
        current_x = 0  # 当前列的起始 X 坐标
        patch_h = patch_heights[i]  # 当前行块的高度
        for j in range(w_splits):
            # 取出打乱后的块
            patch = patches[patch_idx]
            patch_w = patch_widths[j]  # 当前列块的宽度
            # 粘贴块（左上角坐标为 (current_x, current_y)）
            new_image.paste(patch, (current_x, current_y))
            # 更新 X 坐标（下一个块的起始位置 = 当前块宽度 + 间隙）
            current_x += patch_w + gap_size
            patch_idx += 1
        # 更新 Y 坐标（下一行的起始位置 = 当前行高度 + 间隙）
        current_y += patch_h + gap_size

    return new_image


def inpainting(image, num_splits, blank_ratio=0.3, blank_color=(255, 255, 255)):
    """
    图像分割后随机空白部分patch，用于inpainting任务
    
    参数：
        image: PIL.Image 输入图像（RGB模式）
        h_splits: int 行分割数（垂直方向分割块数）
        w_splits: int 列分割数（水平方向分割块数）
        blank_ratio: float 空白patch的比例（0~1）
        blank_color: tuple 空白区域的颜色（RGB，如白色(255,255,255)）
    
    返回：
        PIL.Image 处理后拼接的图像
    """
    h_splits, w_splits = num_splits
    img_w, img_h = image.size

    base_patch_h = img_h // h_splits
    patch_heights = [base_patch_h] * (h_splits - 1)
    patch_heights.append(img_h - sum(patch_heights))

    base_patch_w = img_w // w_splits
    patch_widths = [base_patch_w] * (w_splits - 1)
    patch_widths.append(img_w - sum(patch_widths))

    patches = []
    current_y = 0
    for i in range(h_splits):
        current_x = 0
        patch_h = patch_heights[i]
        for j in range(w_splits):
            patch_w = patch_widths[j]
            patch = image.crop((current_x, current_y, current_x + patch_w, current_y + patch_h))
            patches.append(patch)
            current_x += patch_w
        current_y += patch_h

    total_patches = h_splits * w_splits
    num_blank = int(total_patches * blank_ratio)
    num_blank = max(0, min(num_blank, total_patches))
    blank_indices = random.sample(range(total_patches), num_blank)

    processed_patches = []
    for idx, patch in enumerate(patches):
        if idx in blank_indices:
            blank_patch = Image.new("RGB", patch.size, color=blank_color)
            processed_patches.append(blank_patch)
        else:
            processed_patches.append(patch)

    # 创建结果图像（尺寸与原图一致）
    result_image = Image.new("RGB", (img_w, img_h))
    current_y = 0
    patch_idx = 0
    for i in range(h_splits):
        current_x = 0
        patch_h = patch_heights[i]
        for j in range(w_splits):
            # 取出处理后的patch
            patch = processed_patches[patch_idx]
            patch_w = patch_widths[j]
            # 粘贴到原位置
            result_image.paste(patch, (current_x, current_y))
            current_x += patch_w
            patch_idx += 1
        current_y += patch_h

    return result_image
