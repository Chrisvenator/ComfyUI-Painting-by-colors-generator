import numpy as np
import pytest
import torch

from paintingbycolors.advanced_preprocessor import AdvancedPaintByNumbersNode
from paintingbycolors.calculate_numbers import ImprovedPaintByNumbersTemplateNode
from paintingbycolors.hex_stack import HexStackNode
from paintingbycolors.paint_mixer import extend_with_mixes
from paintingbycolors.regions import label_facets
from paintingbycolors.utils import unique_colors

DEFAULTS = dict(num_colors=8, palette_method="kmeans", color_space="oklab", rare_color_boost=0.3,
                smoothing="bilateral", smoothing_strength=2.0, border_smoothing=1.0, min_region_size=60,
                keep_details=True, detail_min_size=20)


def make_image(h=96, w=128, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    img = np.stack([xx * 255 / w, yy * 255 / h, (xx + yy) * 127 / (w + h)], axis=2)
    img[20:60, 30:90] = (200, 40, 60)
    img += rng.normal(0, 6, img.shape)
    return torch.from_numpy(np.clip(img, 0, 255).astype(np.float32) / 255).unsqueeze(0)


def run(image, **overrides):
    args = dict(DEFAULTS)
    args.update(overrides)
    return AdvancedPaintByNumbersNode().process(image, **args)[0]


def output_colors(result):
    return {tuple(c) for c in (result[0].numpy() * 255).round().astype(int).reshape(-1, 3)}


@pytest.mark.parametrize("method", ["kmeans", "som"])
@pytest.mark.parametrize("space", ["oklab", "rgb"])
def test_flat_output_with_at_most_num_colors(method, space):
    result = run(make_image(), palette_method=method, color_space=space)
    assert result.shape == (1, 96, 128, 3)
    assert 2 <= len(output_colors(result)) <= 8


@pytest.mark.parametrize("smoothing", ["bilateral", "edge_preserving", "none"])
def test_smoothing_modes(smoothing):
    assert run(make_image(), smoothing=smoothing).shape == (1, 96, 128, 3)


def test_deterministic():
    image = make_image()
    assert torch.equal(run(image), run(image))


def test_uses_only_hex_stack_paints():
    stack, _ = HexStackNode().create_hex_stack("#FFFFFF\n#000000\n#C83C3C\n#2847A5\n#3AAA35\n#F6D300", False)
    colors = output_colors(run(make_image(), hex_stack=stack, num_colors=4))
    allowed = {tuple(int(v) for v in c) for c in stack["rgb_colors"]}
    assert colors <= allowed and len(colors) <= 4


def test_uses_mixes_from_paint_mixer():
    stack, _ = HexStackNode().create_hex_stack("#FFFFFF\n#000000\n#E53935\n#2847A5\n#F6D300", False)
    mixed = extend_with_mixes(stack, [(1, 1), (1, 3), (3, 1)])
    colors = output_colors(run(make_image(), hex_stack=mixed, num_colors=8))
    allowed = {tuple(int(v) for v in c) for c in mixed["rgb_colors"]}
    assert colors <= allowed
    assert colors - {tuple(int(v) for v in c) for c in stack["rgb_colors"]}  # at least one mix got used


def test_no_region_below_min_size_without_details():
    result = run(make_image(seed=3), keep_details=False, min_region_size=80)
    img = (result[0].numpy() * 255).round().astype(np.uint8)
    _, labels, _ = unique_colors(img)
    facets, _, n = label_facets(labels)
    assert np.bincount(facets.ravel(), minlength=n).min() >= 80


def test_batch_and_single_color():
    batch = torch.cat([make_image(seed=1), make_image(seed=2)])
    assert run(batch).shape == (2, 96, 128, 3)
    flat = torch.full((1, 32, 32, 3), 0.5)
    assert len(output_colors(run(flat))) == 1


def test_output_feeds_calculate_numbers_exactly():
    stack, _ = HexStackNode().create_hex_stack("#FFFFFF\n#000000\n#E53935\n#2847A5\n#F6D300", False)
    mixed = extend_with_mixes(stack, [(1, 1), (1, 3), (3, 1)])
    pre = run(make_image(), hex_stack=mixed, num_colors=8)
    _, _, palette = ImprovedPaintByNumbersTemplateNode().create_template(pre, 20, 10, 20, 0.0, 5.0, hex_stack=mixed)
    assert set(palette["hex_colors"]) == {"#%02X%02X%02X" % c for c in output_colors(pre)}
    assert any(name and "+" in name for name in palette["names"])  # mix recipes reach the color guide
