import numpy as np
import torch

from paintingbycolors.calculate_numbers import ImprovedPaintByNumbersTemplateNode, similarity_order
from paintingbycolors.hex_stack import HexStackNode
from paintingbycolors.region_lineart import RegionLineartNode


def to_tensor(img):
    return torch.from_numpy(img.astype(np.float32) / 255).unsqueeze(0)


def test_hex_stack_colors_are_never_merged_even_above_num_colors():
    """21 paints used, num_colors 20: every paint must keep its own number (used to be k-means-merged)."""
    hexes = [f"#{(i * 12) % 256:02X}{(255 - i * 11) % 256:02X}{(i * 37) % 256:02X}" for i in range(21)]
    stack, _ = HexStackNode().create_hex_stack("\n".join(hexes), False)
    img = np.zeros((30, 21 * 20, 3), np.uint8)
    for i, rgb in enumerate(stack["rgb_colors"].astype(np.uint8)):
        img[:, i * 20:(i + 1) * 20] = rgb
    _, _, palette = ImprovedPaintByNumbersTemplateNode().create_template(to_tensor(img), 20, 8, 10, 0.0, 5.0,
                                                                         hex_stack=stack)
    assert sorted(palette["hex_colors"]) == sorted(stack["hex_colors"])


def test_quantized_image_with_more_colors_than_num_colors_is_used_exactly():
    img = np.zeros((20, 30 * 10, 3), np.uint8)
    for i in range(30):
        img[:, i * 10:(i + 1) * 10] = (i * 8, 255 - i * 8, (i * 50) % 256)
    _, _, palette = ImprovedPaintByNumbersTemplateNode().create_template(to_tensor(img), 20, 8, 10, 0.0, 5.0)
    assert len(palette["numbers"]) == 30


def test_similarity_order_walks_through_similar_colors():
    greys = np.array([[200] * 3, [20] * 3, [120] * 3, [255] * 3, [60] * 3], dtype=np.float64)
    order = similarity_order(greys)
    assert [int(greys[i, 0]) for i in order] == [255, 200, 120, 60, 20]
    assert sorted(similarity_order(np.array([[255, 0, 0], [0, 0, 255]], float)).tolist()) == [0, 1]


def test_similar_numbering_mode():
    img = np.zeros((20, 60, 3), np.uint8)
    img[:, :20], img[:, 20:40], img[:, 40:] = (250, 250, 250), (10, 10, 10), (130, 130, 130)
    _, _, palette = ImprovedPaintByNumbersTemplateNode().create_template(
        to_tensor(img), 20, 8, 10, 0.0, 5.0, numbering="similar_colors_adjacent")
    assert palette["hex_colors"] == ["#FAFAFA", "#828282", "#0A0A0A"]
    assert palette["numbers"] == [1, 2, 3]


def test_thin_regions_hidden_by_lines_still_get_a_number():
    """A 4 px stripe disappears under the dilated line mask; it must still be numbered."""
    img = np.full((80, 200, 3), 255, np.uint8)
    img[38:42, 20:180] = (200, 30, 30)
    pre = to_tensor(img)
    lineart, _ = RegionLineartNode().create_lineart(pre, 1, "#000000", "white", 0.25)
    numbers, _, palette = ImprovedPaintByNumbersTemplateNode().create_template(
        pre, 10, 12, 50, 0.0, 5.0, lineart_image=lineart)
    dark = numbers[0].numpy().mean(axis=2) < 0.5
    red_number = palette["numbers"][palette["hex_colors"].index("#C81E1E")]
    assert red_number in (1, 2)
    assert dark[30:50, 20:180].any(), "the stripe got no number"


def test_place_numbers_reports_positions():
    node = ImprovedPaintByNumbersTemplateNode()
    color_map = np.ones((40, 40), dtype=np.int32)
    color_map[:, 20:] = 2
    placed = []
    node.place_numbers(node.find_regions(color_map, np.zeros_like(color_map, bool)), (40, 40), 0.0, 10,
                       None, 10, placed=placed)
    assert len(placed) == 2
    xs = sorted(x for x, _ in placed)
    assert xs[0] < 20 <= xs[1]


def test_colors_missing_from_the_stack_keep_their_own_number():
    """Preprocessor used mixes, but Calculate numbers got the plain stack: mixes must not merge into paints."""
    stack, _ = HexStackNode().create_hex_stack("#FFFFFF\n#E53935", False)
    img = np.zeros((20, 60, 3), np.uint8)
    img[:, :20], img[:, 20:40], img[:, 40:] = (255, 255, 255), (0xE5, 0x39, 0x35), (0xF8, 0x9D, 0x99)  # last = a mix
    _, _, palette = ImprovedPaintByNumbersTemplateNode().create_template(to_tensor(img), 20, 8, 10, 0.0, 5.0,
                                                                         hex_stack=stack, numbering="hex_stack_order")
    assert len(palette["numbers"]) == 3 == len(set(palette["numbers"]))
    assert "#F89D99" in palette["hex_colors"]
    assert palette["numbers"][palette["hex_colors"].index("#FFFFFF")] == 1
    assert palette["numbers"][palette["hex_colors"].index("#E53935")] == 2
