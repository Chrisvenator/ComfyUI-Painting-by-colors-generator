"""Shared helpers for the paint-by-numbers nodes."""

import functools

import numpy as np
import torch
from PIL import Image, ImageFont

# Data type passed between nodes describing the numbered colors of a template.
# Shape: {"numbers": [1, 2, ...], "rgb_colors": np.ndarray (K, 3) float32, "hex_colors": ["#RRGGBB", ...],
#         "names": [str | None, ...], "pixel_counts": [int, ...]}
PALETTE_TYPE = "PBN_PALETTE"

_FONT_CANDIDATES = (
    "arial.ttf",
    "Arial.ttf",
    "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

_BOLD_FONT_CANDIDATES = (
    "arialbd.ttf",
    "Arial Bold.ttf",
    "DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)


@functools.lru_cache(maxsize=128)
def load_font(size, bold=False):
    """Load a scalable TrueType font of the given pixel size.

    Falls back to Pillow's bundled scalable font (Pillow >= 10.1) and finally to the
    fixed-size bitmap default, so ``size`` is honoured on every platform where possible.
    """
    size = max(1, int(size))
    candidates = _BOLD_FONT_CANDIDATES + _FONT_CANDIDATES if bold else _FONT_CANDIDATES
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except (OSError, ValueError):
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def tensor_to_pil(tensor):
    """Convert a ComfyUI IMAGE tensor ([B,]H,W,C in 0..1) to an RGB PIL image (first batch item)."""
    if len(tensor.shape) == 4:
        tensor = tensor[0]
    tensor = torch.clamp(tensor, 0, 1)
    np_image = (tensor.cpu().numpy() * 255).round().astype(np.uint8)
    if np_image.ndim == 3 and np_image.shape[2] == 1:
        np_image = np_image[:, :, 0]
    elif np_image.ndim == 3 and np_image.shape[2] == 4:
        np_image = np_image[:, :, :3]
    return Image.fromarray(np_image)


def pil_to_tensor(pil_image):
    """Convert a PIL image to a ComfyUI IMAGE tensor of shape (1, H, W, 3)."""
    if pil_image.mode not in ("RGB", "L"):
        pil_image = pil_image.convert("RGB")
    np_image = np.array(pil_image).astype(np.float32) / 255.0
    if np_image.ndim == 2:
        np_image = np.stack([np_image] * 3, axis=2)
    return torch.from_numpy(np_image).unsqueeze(0)


def nearest_color_indices(pixels, palette, chunk_size=262144):
    """Return, for each pixel (N,3), the index of the nearest palette color (K,3).

    Works in chunks so memory stays bounded even for very large images.
    """
    pixels = np.asarray(pixels, dtype=np.float32).reshape(-1, 3)
    palette = np.asarray(palette, dtype=np.float32).reshape(-1, 3)
    out = np.empty(len(pixels), dtype=np.int32)
    palette_sq = np.sum(palette ** 2, axis=1)
    for start in range(0, len(pixels), chunk_size):
        chunk = pixels[start:start + chunk_size]
        # |p - c|^2 = |p|^2 - 2 p.c + |c|^2 ; |p|^2 is constant per row, drop it
        distances = palette_sq[np.newaxis, :] - 2.0 * chunk @ palette.T
        out[start:start + chunk_size] = np.argmin(distances, axis=1)
    return out


def pack_rgb(image_np):
    """Pack an (..., 3) uint8 array into one int32 per pixel - much faster to compare/unique than rows."""
    image_np = np.asarray(image_np, dtype=np.uint8)
    return (image_np[..., 0].astype(np.int32) << 16) | (image_np[..., 1].astype(np.int32) << 8) | image_np[..., 2]


def unique_colors(image_np):
    """Return (colors (K,3) uint8, labels same shape as image[..., 0], counts (K,))."""
    packed = pack_rgb(image_np)
    values, labels, counts = np.unique(packed.ravel(), return_inverse=True, return_counts=True)
    colors = np.stack([(values >> 16) & 255, (values >> 8) & 255, values & 255], axis=1).astype(np.uint8)
    return colors, labels.reshape(packed.shape).astype(np.int32), counts


def rgb_to_hex(rgb):
    r, g, b = (int(round(float(v))) for v in rgb[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def hex_to_rgb(hex_color, fallback=(255, 255, 255)):
    """Parse '#RGB' or '#RRGGBB' (hash optional). Returns ``fallback`` if invalid."""
    value = str(hex_color).strip().lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    try:
        if len(value) != 6:
            raise ValueError
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return fallback


def contrast_text_color(rgb):
    """Black or white, whichever is more readable on ``rgb`` (relative luminance)."""
    r, g, b = (float(v) for v in rgb[:3])
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return (0, 0, 0) if luminance > 140 else (255, 255, 255)
