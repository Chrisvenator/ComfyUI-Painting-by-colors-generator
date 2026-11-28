"""Paint Mixer: extend a Hex Color Stack with colors you can mix from the paints you already have."""

import math
import re

import numpy as np
from PIL import Image, ImageDraw

from .color_science import mix_colors, rgb_to_oklab
from .utils import load_font, pil_to_tensor, rgb_to_hex

MIX_MODELS = ["kubelka_munk", "average_rgb"]
PARTNERS = ["any paint", "white and black only"]


def parse_ratios(text):
    """'1:1, 1:3, 3:1' -> [(1, 1), (1, 3), (3, 1)] (invalid parts are ignored, duplicates removed)."""
    ratios = []
    for a, b in re.findall(r"(\d+)\s*:\s*(\d+)", str(text)):
        pair = (int(a), int(b))
        if pair[0] > 0 and pair[1] > 0 and pair not in ratios:
            ratios.append(pair)
    return ratios or [(1, 1)]


def extend_with_mixes(hex_stack, ratios=((1, 1),), model="kubelka_munk", partners="any paint", min_difference=3.0):
    """Return a new HEX_STACK: the original paints first, then predicted two-paint mixes.

    Mixes that look almost the same as a color already in the list (closer than ``min_difference`` in
    OKLab x100) are skipped. Each mix gets a readable recipe as its name, e.g. "Cadmium Red + White (1:3)".
    """
    base_rgb = np.asarray(hex_stack.get("rgb_colors", []), dtype=np.float64).reshape(-1, 3)
    base_hex = list(hex_stack.get("hex_colors") or [rgb_to_hex(c) for c in base_rgb])
    base_names = list(hex_stack.get("names") or [None] * len(base_rgb))
    n = len(base_rgb)

    rgb, hexes, names = [list(c) for c in base_rgb], list(base_hex), list(base_names)
    recipes = [None] * n
    labs = np.zeros((n + n * n * len(ratios), 3), dtype=np.float32)
    labs[:n] = rgb_to_oklab(base_rgb) if n else labs[:0]
    used = n

    if partners == "white and black only" and n:
        partner_set = {int(np.argmax(labs[:n, 0])), int(np.argmin(labs[:n, 0]))}
    else:
        partner_set = set(range(n))

    label = [names[i] or hexes[i] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if i not in partner_set and j not in partner_set:
                continue
            for a, b in ratios:
                mixed = np.clip(np.round(mix_colors(base_rgb[[i, j]], [a, b], model)), 0, 255)
                lab = rgb_to_oklab(mixed)
                if used and np.min(np.linalg.norm(labs[:used] - lab, axis=1)) < min_difference:
                    continue
                rgb.append(list(mixed))
                hexes.append(rgb_to_hex(mixed))
                names.append(f"{label[i]} + {label[j]} ({a}:{b})")
                recipes.append([(i, a), (j, b)])
                labs[used] = lab
                used += 1

    return {
        "hex_colors": hexes,
        "rgb_colors": np.array(rgb, dtype=np.float32).reshape(-1, 3),
        "names": names,
        "recipes": recipes,
        "base_count": n,
        "count": len(hexes),
    }


def mixes_preview(stack, swatch=26, per_row=24):
    base = stack.get("base_count", stack["count"])
    colors = np.asarray(stack["rgb_colors"])
    title_h = 30
    rows_base = max(1, math.ceil(base / per_row))
    rows_mix = math.ceil((len(colors) - base) / per_row)
    width = per_row * (swatch + 2) + 10
    height = title_h + (rows_base + rows_mix) * (swatch + 2) + 20
    img = Image.new("RGB", (width, height), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.text((6, 6), f"{base} paints + {len(colors) - base} mixes", fill=(0, 0, 0), font=load_font(16))
    for i, color in enumerate(colors):
        block, idx = (0, i) if i < base else (rows_base * (swatch + 2) + 10, i - base)
        x = 5 + (idx % per_row) * (swatch + 2)
        y = title_h + block + (idx // per_row) * (swatch + 2)
        draw.rectangle([x, y, x + swatch, y + swatch], fill=tuple(int(v) for v in color), outline=(0, 0, 0))
    return img


class PaintMixerNode:
    """Adds two-paint mixes (e.g. 1:1, 1:3) of your Hex Color Stack, so the image can use colors you don't own as
    tubes. The recipes appear as names in the color guide and in the Color Legend."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "hex_stack": ("HEX_STACK",),
                "ratios": ("STRING", {"default": "1:1, 1:3, 3:1", "multiline": False,
                                      "tooltip": "Mixing ratios to try for every pair of paints."}),
                "mix_model": (MIX_MODELS, {
                    "default": "kubelka_munk",
                    "tooltip": "kubelka_munk predicts real paint (blue + yellow = green); average_rgb mixes like light."}),
                "mix_with": (PARTNERS, {
                    "default": "any paint",
                    "tooltip": "'white and black only' adds just lighter tints and darker shades of each paint."}),
                "min_difference": ("FLOAT", {
                    "default": 3.0, "min": 0.0, "max": 30.0, "step": 0.5,
                    "tooltip": "Skip mixes that look almost like a color already in the list (OKLab x100)."}),
            }
        }

    RETURN_TYPES = ("HEX_STACK", "IMAGE")
    RETURN_NAMES = ("hex_stack", "preview")
    FUNCTION = "mix"
    CATEGORY = "image/artistic"

    def mix(self, hex_stack, ratios, mix_model, mix_with, min_difference):
        stack = extend_with_mixes(hex_stack, parse_ratios(ratios), mix_model, mix_with, min_difference)
        return stack, pil_to_tensor(mixes_preview(stack))
