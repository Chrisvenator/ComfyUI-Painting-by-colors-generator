import numpy as np
import pytest
import torch
from PIL import Image

from paintingbycolors.calculate_numbers import ImprovedPaintByNumbersTemplateNode
from paintingbycolors.color_legend import ColorLegendNode, palette_entries, place_legend, render_legend
from paintingbycolors.hex_stack import HexStackNode

PALETTE = {
    "numbers": [1, 2, 3],
    "rgb_colors": np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.float32),
    "hex_colors": ["#FF0000", "#00FF00", "#0000FF"],
    "names": ["Red", None, "Blue"],
}


def white_image(w=400, h=300):
    return torch.ones(1, h, w, 3)


def legend_bbox(result, original):
    """Bounding box (x0, y0, x1, y1) of pixels that differ from the original image."""
    diff = np.any(np.abs(result[0].numpy() - original[0].numpy()) > 1e-3, axis=2)
    ys, xs = np.nonzero(diff)
    return xs.min(), ys.min(), xs.max(), ys.max()


def run(image, **overrides):
    args = dict(position="bottom-right", margin=10, x=0, y=0, columns=0, swatch_size=20, font_size=0,
                show_hex=True, show_names=True, extend_canvas=False, opacity=1.0, palette=PALETTE)
    args.update(overrides)
    return ColorLegendNode().add_legend(image, **args)


def test_palette_entries_from_palette_sorted_by_number():
    palette = dict(PALETTE, numbers=[3, 1, 2])
    entries = palette_entries(palette)
    assert [e["number"] for e in entries] == [1, 2, 3]
    assert entries[0]["hex"] == "#00FF00"


def test_palette_entries_from_hex_stack_keeps_names():
    stack, _ = HexStackNode().create_hex_stack("#FF0000 Cadmium Red\n#0000FF - Ultramarine\n#00FF00", False)
    entries = palette_entries(hex_stack=stack)
    assert [e["name"] for e in entries] == ["Cadmium Red", "Ultramarine", None]
    assert [e["number"] for e in entries] == [1, 2, 3]


def test_render_legend_contains_swatch_colors():
    legend = render_legend(palette_entries(PALETTE), swatch_size=30)
    pixels = {tuple(p) for p in np.array(legend).reshape(-1, 3)}
    assert (255, 0, 0) in pixels and (0, 255, 0) in pixels and (0, 0, 255) in pixels


@pytest.mark.parametrize("position", ["top-left", "top-right", "bottom-left", "bottom-right"])
def test_corner_positions(position):
    image = white_image()
    result, legend = run(image, position=position)
    assert result.shape == image.shape
    x0, y0, x1, y1 = legend_bbox(result, image)
    lw, lh = legend.shape[2], legend.shape[1]
    expected_x = 10 if position.endswith("left") else 400 - lw - 10
    expected_y = 10 if position.startswith("top") else 300 - lh - 10
    assert abs(x0 - expected_x) <= 1 and abs(y0 - expected_y) <= 1
    assert x1 - x0 <= lw and y1 - y0 <= lh


def test_custom_position():
    image = white_image()
    result, _ = run(image, position="custom", x=50, y=70)
    x0, y0, _, _ = legend_bbox(result, image)
    assert (x0, y0) == (50, 70)


def test_custom_position_is_clamped_inside_image():
    image = white_image()
    result, legend = run(image, position="custom", x=10000, y=10000)
    _, _, x1, y1 = legend_bbox(result, image)
    assert x1 == 399 and y1 == 299


def test_extend_canvas_keeps_original_image_intact():
    image = torch.rand(1, 300, 400, 3)
    result, legend = run(image, position="top-left", extend_canvas=True)
    lh = legend.shape[1]
    assert result.shape[1] == 300 + lh + 20
    # original picture is shifted below the legend strip, untouched
    shifted = result[0, lh + 20:, :400]
    assert torch.allclose(shifted, image[0], atol=1 / 255 + 1e-6)


def test_hex_stack_fallback_and_missing_input():
    image = white_image()
    stack, _ = HexStackNode().create_hex_stack("#FF0000\n#00FF00", False)
    result, _ = run(image, palette=None, hex_stack=stack)
    assert result.shape == image.shape
    with pytest.raises(ValueError):
        run(image, palette=None)


def test_batch_is_preserved():
    image = torch.ones(3, 120, 160, 3)
    result, _ = run(image, swatch_size=10)
    assert result.shape == image.shape


def test_place_legend_opacity_blends():
    base = Image.new("RGB", (100, 100), (255, 255, 255))
    legend = Image.new("RGB", (10, 10), (0, 0, 0))
    out = place_legend(base, legend, "top-left", margin=0, opacity=0.5)
    assert 120 <= out.getpixel((5, 5))[0] <= 135


def test_calculate_numbers_palette_feeds_legend():
    """Palette output lists exactly the colors used, with the numbers printed in the template."""
    img = np.full((60, 90, 3), 255, dtype=np.uint8)
    img[:, 30:60] = (200, 30, 30)
    img[:, 60:] = (20, 20, 160)
    tensor = torch.from_numpy(img.astype(np.float32) / 255).unsqueeze(0)
    stack, _ = HexStackNode().create_hex_stack("#FFFF00 Yellow\n#C81E1E Red\n#FFFFFF White\n#1414A0 Blue", False)

    node = ImprovedPaintByNumbersTemplateNode()
    _, _, palette = node.create_template(tensor, 20, 10, 10, 0.0, 5.0, hex_stack=stack, numbering="hex_stack_order")

    assert palette["hex_colors"] == ["#C81E1E", "#FFFFFF", "#1414A0"]  # yellow unused -> not listed
    assert palette["numbers"] == [2, 3, 4]  # numbers follow the stack lines
    assert palette["names"] == ["Red", "White", "Blue"]

    result, _ = run(torch.ones(1, 200, 300, 3), palette=palette)
    assert result.shape == (1, 200, 300, 3)
