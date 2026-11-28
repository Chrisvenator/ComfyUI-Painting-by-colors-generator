"""Color legend: a numbered swatch list that can be drawn into a corner of the template."""

import math

import numpy as np
import torch
from PIL import Image, ImageDraw

from .utils import PALETTE_TYPE, contrast_text_color, hex_to_rgb, load_font, pil_to_tensor, rgb_to_hex, tensor_to_pil

POSITIONS = ["bottom-right", "bottom-left", "top-right", "top-left", "custom"]


def palette_entries(palette=None, hex_stack=None):
    """Normalise a PBN_PALETTE or HEX_STACK into a list of legend entries.

    Each entry: {"number": int, "rgb": (r, g, b), "hex": "#RRGGBB", "name": str | None}
    """
    if palette is not None and len(palette.get("rgb_colors", [])) > 0:
        rgb = np.asarray(palette["rgb_colors"], dtype=np.float32).reshape(-1, 3)
        numbers = palette.get("numbers") or list(range(1, len(rgb) + 1))
        hexes = palette.get("hex_colors") or [rgb_to_hex(c) for c in rgb]
        names = palette.get("names") or [None] * len(rgb)
    elif hex_stack is not None and hex_stack.get("count", len(hex_stack.get("rgb_colors", []))) > 0:
        rgb = np.asarray(hex_stack["rgb_colors"], dtype=np.float32).reshape(-1, 3)
        numbers = list(range(1, len(rgb) + 1))
        hexes = hex_stack.get("hex_colors") or [rgb_to_hex(c) for c in rgb]
        names = hex_stack.get("names") or [None] * len(rgb)
    else:
        return []

    entries = [
        {"number": int(n), "rgb": tuple(int(round(float(v))) for v in c), "hex": h, "name": name}
        for n, c, h, name in zip(numbers, rgb, hexes, names)
    ]
    return sorted(entries, key=lambda e: e["number"])


def render_legend(entries, columns=0, swatch_size=40, font_size=0, show_hex=True, show_names=True,
                  title="", background=(255, 255, 255), text_color=(0, 0, 0), border_color=(0, 0, 0),
                  border_width=2, padding=None, max_width=None):
    """Render legend entries to an RGB PIL image.

    ``columns`` = 0 picks a roughly square layout (or the most columns that fit ``max_width``).
    ``font_size`` = 0 derives the label size from ``swatch_size``.
    """
    swatch_size = max(8, int(swatch_size))
    font_size = int(font_size) if font_size and font_size > 0 else max(8, int(swatch_size * 0.45))
    number_font = load_font(max(6, int(swatch_size * 0.5)), bold=True)
    label_font = load_font(font_size)
    title_font = load_font(int(font_size * 1.3), bold=True)
    padding = int(padding) if padding is not None else max(6, swatch_size // 4)
    gap = max(4, swatch_size // 5)

    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def text_size(text, font):
        if not text:
            return 0, 0
        box = measure.textbbox((0, 0), text, font=font)
        return box[2] - box[0], box[3] - box[1]

    def label_lines(entry):
        lines = []
        named = show_names and entry.get("name")
        if named:
            lines.append(entry["name"])
        if show_hex or (show_names and not named):  # a paint without a name is identified by its hex code
            lines.append(entry["hex"])
        return lines

    n = max(1, len(entries))
    label_width = 0
    for entry in entries:
        for line in label_lines(entry):
            label_width = max(label_width, text_size(line, label_font)[0])
    cell_w = swatch_size + (gap + label_width if label_width else 0) + gap * 2
    cell_h = swatch_size + gap

    if columns and columns > 0:
        cols = min(int(columns), n)
    else:
        cols = max(1, math.ceil(math.sqrt(n * cell_h / max(cell_w, 1))))
        if max_width:
            cols = min(cols, max(1, (int(max_width) - 2 * padding) // cell_w))
        cols = min(cols, n)
    rows = math.ceil(n / cols)

    title_w, title_h = text_size(title, title_font)
    title_block = title_h + gap * 2 if title else 0

    width = max(cols * cell_w, title_w) + 2 * padding
    height = rows * cell_h - gap + 2 * padding + title_block
    img = Image.new("RGB", (width, height), tuple(background))
    draw = ImageDraw.Draw(img)

    if border_width > 0:
        draw.rectangle([0, 0, width - 1, height - 1], outline=tuple(border_color), width=border_width)

    if title:
        box = draw.textbbox((0, 0), title, font=title_font)
        draw.text(((width - title_w) // 2 - box[0], padding - box[1]), title, fill=tuple(text_color), font=title_font)

    line_h = text_size("Hg#0", label_font)[1]
    for i, entry in enumerate(entries):
        col, row = i % cols, i // cols
        x = padding + col * cell_w
        y = padding + title_block + row * cell_h

        draw.rectangle([x, y, x + swatch_size, y + swatch_size], fill=entry["rgb"], outline=(0, 0, 0), width=1)
        number = str(entry["number"])
        box = draw.textbbox((0, 0), number, font=number_font)
        nx = x + (swatch_size - (box[2] - box[0])) / 2 - box[0]
        ny = y + (swatch_size - (box[3] - box[1])) / 2 - box[1]
        draw.text((nx, ny), number, fill=contrast_text_color(entry["rgb"]), font=number_font)

        lines = label_lines(entry)
        if lines:
            block_h = len(lines) * line_h + (len(lines) - 1) * 2
            ty = y + (swatch_size - block_h) / 2
            for line in lines:
                box = draw.textbbox((0, 0), line, font=label_font)
                draw.text((x + swatch_size + gap, ty - box[1]), line, fill=tuple(text_color), font=label_font)
                ty += line_h + 2

    return img


def place_legend(base, legend, position="bottom-right", margin=20, x=0, y=0, extend_canvas=False,
                 opacity=1.0, canvas_color=(255, 255, 255)):
    """Paste ``legend`` onto ``base`` at a corner or custom (x, y). Returns a new RGB image."""
    base = base.convert("RGB")
    bw, bh = base.size
    lw, lh = legend.size
    margin = max(0, int(margin))

    if extend_canvas:
        offset_y = 0
        if position == "custom":
            new_w, new_h = max(bw, x + lw), max(bh, y + lh)
        else:
            new_w = max(bw, lw + 2 * margin)
            new_h = bh + lh + 2 * margin
            if position.startswith("top"):
                offset_y = lh + 2 * margin
        canvas = Image.new("RGB", (new_w, new_h), tuple(canvas_color))
        canvas.paste(base, (0, offset_y))
        base = canvas
        bw, bh = base.size

    if position == "custom":
        px, py = int(x), int(y)
    else:
        px = margin if position.endswith("left") else bw - lw - margin
        py = margin if position.startswith("top") else bh - lh - margin

    # keep the legend on the canvas
    px = int(min(max(px, 0), max(bw - lw, 0)))
    py = int(min(max(py, 0), max(bh - lh, 0)))

    result = base.copy()
    if opacity >= 1.0:
        result.paste(legend, (px, py))
    else:
        region = result.crop((px, py, px + lw, py + lh))
        blended = Image.blend(region, legend.crop((0, 0, region.width, region.height)), max(0.0, float(opacity)))
        result.paste(blended, (px, py))
    return result


class ColorLegendNode:
    """Draws the list of required colors (number + swatch + hex/name) into a corner or at x/y."""

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),
                "position": (POSITIONS, {"default": "bottom-right"}),
                "margin": ("INT", {"default": 20, "min": 0, "max": 2000, "step": 1,
                                   "tooltip": "Distance from the image edge (corner positions only)."}),
                "x": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1,
                              "tooltip": "Left edge of the legend when position = custom."}),
                "y": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 1,
                              "tooltip": "Top edge of the legend when position = custom."}),
                "columns": ("INT", {"default": 0, "min": 0, "max": 50, "step": 1,
                                    "tooltip": "0 = automatic layout."}),
                "swatch_size": ("INT", {"default": 0, "min": 0, "max": 500, "step": 1,
                                        "tooltip": "Swatch edge in pixels. 0 = scale with the image."}),
                "font_size": ("INT", {"default": 0, "min": 0, "max": 200, "step": 1,
                                      "tooltip": "Label font size. 0 = derived from the swatch size."}),
                "show_hex": ("BOOLEAN", {"default": True}),
                "show_names": ("BOOLEAN", {"default": True,
                                           "tooltip": "Show paint names given in the Hex Color Stack (e.g. '#E53935 Cadmium Red')."}),
                "extend_canvas": ("BOOLEAN", {"default": False,
                                              "tooltip": "Grow the image so the legend does not cover the picture."}),
                "opacity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "palette": (PALETTE_TYPE, {"tooltip": "From 'Paint by Numbers: Calculate numbers' - lists exactly the colors used."}),
                "hex_stack": ("HEX_STACK", {"tooltip": "Used when no palette is connected: lists every color in the stack."}),
                "title": ("STRING", {"default": "", "multiline": False}),
                "background_color": ("STRING", {"default": "#FFFFFF", "multiline": False}),
                "text_color": ("STRING", {"default": "#000000", "multiline": False}),
                "border_width": ("INT", {"default": 2, "min": 0, "max": 50, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("image", "legend")
    FUNCTION = "add_legend"
    CATEGORY = "image/artistic"

    def add_legend(self, image, position, margin, x, y, columns, swatch_size, font_size, show_hex, show_names,
                   extend_canvas, opacity, palette=None, hex_stack=None, title="", background_color="#FFFFFF",
                   text_color="#000000", border_width=2):
        entries = palette_entries(palette, hex_stack)
        if not entries:
            raise ValueError("Color Legend needs a 'palette' (from Calculate numbers) or a 'hex_stack' input with colors.")

        batch = image if len(image.shape) == 4 else image.unsqueeze(0)
        h, w = int(batch.shape[1]), int(batch.shape[2])
        if not swatch_size:
            swatch_size = max(16, min(w, h) // 30)

        background = hex_to_rgb(background_color, (255, 255, 255))
        legend = render_legend(
            entries, columns=columns, swatch_size=swatch_size, font_size=font_size, show_hex=show_hex,
            show_names=show_names, title=title, background=background,
            text_color=hex_to_rgb(text_color, (0, 0, 0)), border_width=border_width,
            max_width=None if extend_canvas else max(1, w - 2 * margin),
        )

        results = [
            pil_to_tensor(place_legend(tensor_to_pil(img), legend, position, margin, x, y, extend_canvas,
                                       opacity, canvas_color=background))
            for img in batch
        ]
        return torch.cat(results, dim=0), pil_to_tensor(legend)
