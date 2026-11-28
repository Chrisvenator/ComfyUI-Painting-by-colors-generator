import numpy as np
import torch

from paintingbycolors.hex_stack import HexStackNode
from paintingbycolors.paint_mixer import PaintMixerNode, extend_with_mixes, parse_ratios


def stack(text="#FF0000 Red\n#0000FF Blue\n#FFFFFF White\n#000000"):
    return HexStackNode().create_hex_stack(text, False)[0]


def test_parse_ratios():
    assert parse_ratios("1:1, 1:3, 3:1") == [(1, 1), (1, 3), (3, 1)]
    assert parse_ratios("2 : 5; 2:5, 0:1, junk") == [(2, 5)]
    assert parse_ratios("") == [(1, 1)]


def test_all_pairs_and_ratios_without_deduplication():
    out = extend_with_mixes(stack(), [(1, 1), (1, 3)], min_difference=0.0)
    assert out["base_count"] == 4
    assert out["count"] == 4 + 6 * 2 == len(out["hex_colors"]) == len(out["rgb_colors"]) == len(out["names"])
    assert out["hex_colors"][:4] == ["#FF0000", "#0000FF", "#FFFFFF", "#000000"]
    assert out["names"][:4] == ["Red", "Blue", "White", None]
    assert out["recipes"][:4] == [None] * 4
    assert "Red + White (1:3)" in out["names"]
    assert "Blue + #000000 (1:1)" in out["names"]  # unnamed paints are referred to by hex code
    recipe = out["recipes"][out["names"].index("Red + White (1:3)")]
    assert recipe == [(0, 1), (2, 3)]


def test_hex_codes_match_rgb_values():
    out = extend_with_mixes(stack(), [(1, 1)])
    for hex_code, rgb in zip(out["hex_colors"], out["rgb_colors"]):
        assert hex_code == "#%02X%02X%02X" % tuple(int(v) for v in rgb)


def test_white_and_black_only_makes_tints_and_shades():
    out = extend_with_mixes(stack(), [(1, 1)], partners="white and black only", min_difference=0.0)
    mixes = out["names"][out["base_count"]:]
    assert "Red + Blue (1:1)" not in mixes
    assert "Red + White (1:1)" in mixes and "Red + #000000 (1:1)" in mixes


def test_near_duplicates_are_skipped():
    twins = stack("#808080\n#808080\n#FFFFFF")
    out = extend_with_mixes(twins, [(1, 1)], min_difference=3.0)
    # grey+grey equals grey (skipped); the two grey+white mixes are identical (second skipped)
    assert out["count"] == 3 + 1


def test_node_outputs_stack_and_preview():
    out, preview = PaintMixerNode().mix(stack(), "1:1, 1:3, 3:1", "kubelka_munk", "any paint", 3.0)
    assert out["count"] > 4
    assert isinstance(preview, torch.Tensor) and preview.shape[0] == 1 and preview.shape[3] == 3
    assert np.asarray(out["rgb_colors"]).dtype == np.float32
