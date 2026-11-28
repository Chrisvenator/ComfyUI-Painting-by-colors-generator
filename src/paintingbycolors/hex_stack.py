import re

import numpy as np
from PIL import Image, ImageDraw

from .utils import load_font, pil_to_tensor


class HexStackNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "hex_colors": ("STRING", {
                    "multiline": True,
                    "default": "#FFFFFF\n#F6D300\n#F88A00\n#E53935\n#EF5AA9\n#C2187E\n#7E3F98\n#53307A\n#2847A5\n#0062B8\n#4FA8F6\n#00A9B7\n#5AC9B3\n#8BC63F\n#3AAA35\n#00783E\n#C4D600\n#F4B183\n#C5863A\n#8B5C2F\n#000000\n",
                    "display": "text"
                }),
                "show_preview": ("BOOLEAN", {
                    "default": True,
                    "display": "checkbox"
                }),
            }
        }

    RETURN_TYPES = ("HEX_STACK", "IMAGE")
    RETURN_NAMES = ("hex_stack", "color_preview")
    FUNCTION = "create_hex_stack"
    CATEGORY = "image/artistic"

    # A hex code is a standalone token: "#RGB", "#RRGGBB" or a bare "RRGGBB".
    # It must not be glued to other hex/word characters (so "#1234567" or "#12345" are rejected).
    _HEX_PATTERN = re.compile(r"(?<![0-9A-Za-z#])(?:#([0-9A-Fa-f]{6}|[0-9A-Fa-f]{3})|([0-9A-Fa-f]{6}))(?![0-9A-Za-z])")

    def parse_hex_entries(self, hex_string):
        """Parse lines into (hex_colors, rgb_colors, names).

        Each line may contain one color, optionally followed by a paint name, e.g.
        ``#E53935 Cadmium Red`` or ``#0062B8 - Ultramarine``. Text after the code becomes the name.
        """
        hex_colors, rgb_colors, names = [], [], []
        for line in hex_string.splitlines():
            line = line.strip()
            if not line:
                continue
            match = self._HEX_PATTERN.search(line)
            if not match:
                continue
            hex_color = match.group(1) or match.group(2)
            if len(hex_color) == 3:
                hex_color = "".join(c * 2 for c in hex_color)
            hex_colors.append(f"#{hex_color.upper()}")
            rgb_colors.append([int(hex_color[i:i + 2], 16) for i in (0, 2, 4)])
            name = line[match.end():].strip().lstrip("-:=|,;").strip()
            if name.startswith("(") and name.endswith(")"):
                name = name[1:-1].strip()
            names.append(name or None)
        return hex_colors, np.array(rgb_colors, dtype=np.float32).reshape(-1, 3), names

    def parse_hex_colors(self, hex_string):
        """Parse hex colors from string input. Returns (hex_colors, rgb_colors)."""
        hex_colors, rgb_colors, _ = self.parse_hex_entries(hex_string)
        return hex_colors, rgb_colors

    def create_color_preview(self, hex_colors, rgb_colors):
        """Create a visual preview of the color stack"""
        if len(hex_colors) == 0:
            # Return empty white image if no colors
            img = Image.new('RGB', (400, 100), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            font = load_font(16)
            draw.text((10, 40), "No valid colors found", fill=(0, 0, 0), font=font)
            return img

        # Calculate dimensions
        colors_per_row = min(8, len(hex_colors))
        num_rows = (len(hex_colors) + colors_per_row - 1) // colors_per_row

        swatch_size = 60
        margin = 10
        text_height = 20

        img_width = colors_per_row * (swatch_size + margin) + margin
        img_height = num_rows * (swatch_size + text_height + margin) + margin + 40

        # Create image
        img = Image.new('RGB', (img_width, img_height), (240, 240, 240))
        draw = ImageDraw.Draw(img)

        # Load fonts
        title_font = load_font(18)
        hex_font = load_font(10)

        # Title
        title = f"Hex Color Stack ({len(hex_colors)} colors)"
        title_bbox = draw.textbbox((0, 0), title, font=title_font)
        title_x = (img_width - (title_bbox[2] - title_bbox[0])) // 2
        draw.text((title_x, 10), title, fill=(0, 0, 0), font=title_font)

        # Draw color swatches
        for i, (hex_color, rgb_color) in enumerate(zip(hex_colors, rgb_colors)):
            row = i // colors_per_row
            col = i % colors_per_row

            x = margin + col * (swatch_size + margin)
            y = 40 + row * (swatch_size + text_height + margin)

            # Draw color swatch
            rgb_tuple = tuple(rgb_color.astype(int))
            draw.rectangle([x, y, x + swatch_size, y + swatch_size],
                           fill=rgb_tuple, outline=(0, 0, 0), width=1)

            # Draw hex label
            text_bbox = draw.textbbox((0, 0), hex_color, font=hex_font)
            text_x = x + (swatch_size - (text_bbox[2] - text_bbox[0])) // 2
            text_y = y + swatch_size + 2
            draw.text((text_x, text_y), hex_color, fill=(0, 0, 0), font=hex_font)

        return img

    def pil_to_tensor(self, pil_image):
        """Convert PIL Image to ComfyUI tensor format"""
        return pil_to_tensor(pil_image)

    def create_hex_stack(self, hex_colors, show_preview):
        """Create hex stack data structure"""
        # Parse the hex colors
        hex_list, rgb_array, names = self.parse_hex_entries(hex_colors)

        # Create hex stack data structure
        hex_stack = {
            'hex_colors': hex_list,
            'rgb_colors': rgb_array,
            'names': names,
            'count': len(hex_list)
        }

        # Create preview image
        if show_preview:
            preview_img = self.create_color_preview(hex_list, rgb_array)
        else:
            # Create minimal preview
            preview_img = Image.new('RGB', (200, 50), (240, 240, 240))
            draw = ImageDraw.Draw(preview_img)
            font = load_font(14)
            draw.text((10, 15), f"{len(hex_list)} colors loaded", fill=(0, 0, 0), font=font)

        preview_tensor = self.pil_to_tensor(preview_img)

        return (hex_stack, preview_tensor)
