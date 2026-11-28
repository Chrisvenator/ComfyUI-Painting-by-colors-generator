import numpy as np
import pytest

from paintingbycolors.color_science import mix_colors, oklab_to_rgb, rgb_to_oklab


def test_oklab_roundtrip():
    rgb = np.random.default_rng(0).integers(0, 256, (2000, 3)).astype(np.uint8)
    assert np.abs(oklab_to_rgb(rgb_to_oklab(rgb)) - rgb).max() < 0.01


def test_oklab_reference_values():
    np.testing.assert_allclose(rgb_to_oklab(np.array([255, 255, 255], np.uint8)), [100, 0, 0], atol=0.01)
    np.testing.assert_allclose(rgb_to_oklab(np.array([0, 0, 0], np.uint8)), [0, 0, 0], atol=0.01)
    # published OKLab value for sRGB red: L 0.628, a 0.225, b 0.126
    np.testing.assert_allclose(rgb_to_oklab(np.array([255, 0, 0], np.uint8)), [62.8, 22.5, 12.6], atol=0.1)


def test_uint8_and_float_inputs_agree():
    rgb = np.array([[12, 200, 99], [250, 1, 128]], dtype=np.uint8)
    np.testing.assert_allclose(rgb_to_oklab(rgb), rgb_to_oklab(rgb.astype(np.float64)), atol=1e-3)


@pytest.mark.parametrize("color", [(229, 57, 53), (0, 0, 0), (255, 255, 255), (40, 71, 165)])
def test_mixing_a_paint_with_itself_keeps_its_color(color):
    np.testing.assert_allclose(mix_colors([color, color], [1, 3]), color, atol=0.5)


def test_blue_and_yellow_make_green_not_grey():
    mixed = mix_colors([(0xF6, 0xD3, 0x00), (0x28, 0x47, 0xA5)], [1, 1])
    assert mixed[1] > mixed[0] + 10 and mixed[1] > mixed[2] + 10
    averaged = mix_colors([(0xF6, 0xD3, 0x00), (0x28, 0x47, 0xA5)], [1, 1], model="average_rgb")
    np.testing.assert_allclose(averaged, [(0xF6 + 0x28) / 2, (0xD3 + 0x47) / 2, 0xA5 / 2])


def test_white_tints_lighten_but_keep_hue():
    red = np.array([229, 57, 53])
    tint = mix_colors([red, (255, 255, 255)], [1, 3])
    lab_red, lab_tint = rgb_to_oklab(red.astype(float)), rgb_to_oklab(tint)
    assert lab_tint[0] > lab_red[0] + 10                      # clearly lighter
    assert lab_tint[1] > 5 and tint[0] > tint[1] and tint[0] > tint[2]  # still a red/pink


def test_more_black_is_darker():
    one = mix_colors([(0, 0, 0), (255, 255, 255)], [1, 10])
    two = mix_colors([(0, 0, 0), (255, 255, 255)], [1, 1])
    assert 0 < two[0] < one[0] < 255
