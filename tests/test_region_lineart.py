import numpy as np
import torch

from paintingbycolors.calculate_numbers import ImprovedPaintByNumbersTemplateNode
from paintingbycolors.region_lineart import RegionLineartNode


def two_region_tensor():
    img = np.full((40, 40, 3), 255, dtype=np.uint8)
    img[:, 20:] = (255, 0, 0)
    return torch.from_numpy(img.astype(np.float32) / 255).unsqueeze(0)


def test_single_border_line():
    lineart, mask = RegionLineartNode().create_lineart(two_region_tensor(), 1, "#000000", "white", 0.25)
    assert lineart.shape == (1, 40, 40, 3)
    assert mask.shape == (1, 40, 40)
    columns = np.nonzero(mask[0].numpy().any(axis=0))[0]
    assert list(columns) == [19]  # exactly one pixel wide, on the border
    assert torch.all(lineart[0, :, 19] == 0)
    assert torch.all(lineart[0, :, 0] == 1)


def test_thickness_and_faint_background():
    lineart, mask = RegionLineartNode().create_lineart(two_region_tensor(), 3, "#0000FF", "faint_colors", 0.5)
    assert mask[0].sum() > 40 * 2
    assert torch.allclose(lineart[0, 20, 19], torch.tensor([0.0, 0.0, 1.0]))
    # right side is a light tint of red, not white
    tint = lineart[0, 5, 35]
    assert tint[0] > 0.99 and 0.4 < tint[1] < 0.6


def test_single_color_has_no_lines():
    img = torch.ones(1, 10, 10, 3)
    _, mask = RegionLineartNode().create_lineart(img, 2, "#000000", "white", 0.25)
    assert mask.sum() == 0


def test_numbers_work_with_region_lineart():
    tensor = two_region_tensor()
    lineart, _ = RegionLineartNode().create_lineart(tensor, 1, "#000000", "white", 0.25)
    numbers, _, palette = ImprovedPaintByNumbersTemplateNode().create_template(
        tensor, 10, 10, 10, 0.0, 5.0, lineart_image=lineart)
    assert len(palette["numbers"]) == 2
    arr = numbers[0].numpy()
    assert (arr[:, :19] < 0.5).any() and (arr[:, 21:] < 0.5).any()  # a number on each side
