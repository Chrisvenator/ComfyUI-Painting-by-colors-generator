import numpy as np
import pytest

from paintingbycolors.advanced_preprocessor import AdvancedPaintByNumbersNode
from paintingbycolors.color_science import rgb_to_oklab
from paintingbycolors.palette_algorithms import (color_histogram, kmeans_palette, rare_color_weights,
                                                 select_from_candidates, som_palette)

FOUR = np.array([[230, 30, 30], [30, 200, 40], [40, 60, 220], [240, 240, 240]], dtype=np.uint8)


def four_color_image():
    img = np.zeros((80, 80, 3), dtype=np.uint8)
    img[:40, :40], img[:40, 40:], img[40:, :40], img[40:, 40:] = FOUR
    return img


def test_color_histogram_keeps_exact_means_and_counts():
    colors, counts, bins, occupied = color_histogram(four_color_image())
    assert counts.sum() == 80 * 80
    assert sorted(map(tuple, np.round(colors).astype(int))) == sorted(map(tuple, FOUR.astype(int)))
    assert bins.shape == (32, 32, 32) and occupied.sum() == 4


@pytest.mark.parametrize("learn", [kmeans_palette, som_palette])
def test_learners_find_the_four_colors(learn):
    colors, counts, _, _ = color_histogram(four_color_image())
    centers = learn(rgb_to_oklab(colors), counts, 4)
    truth = rgb_to_oklab(FOUR)
    distances = np.linalg.norm(truth[:, None] - centers[None], axis=2).min(axis=1)
    assert distances.max() < 0.5


def test_som_is_deterministic_and_ordered():
    ramp = np.repeat(np.linspace(0, 255, 256).astype(np.uint8)[None, :, None], 3, axis=2)  # black -> white
    colors, counts, _, _ = color_histogram(np.repeat(ramp, 20, axis=0))
    samples = rgb_to_oklab(colors)
    first = som_palette(samples, counts, 8)
    second = som_palette(samples, counts, 8)
    np.testing.assert_array_equal(first, second)
    lightness = first[:, 0]
    assert np.all(np.diff(lightness) > 0) or np.all(np.diff(lightness) < 0)  # neighbours in the chain are neighbours in color


def test_select_from_candidates_picks_the_paints_in_the_image():
    colors, counts, _, _ = color_histogram(four_color_image())
    distractors = np.array([[128, 128, 0], [255, 0, 255], [0, 128, 128], [90, 90, 90]], dtype=np.float64)
    candidates = np.vstack([distractors[:2], FOUR, distractors[2:]]).astype(np.float64)
    chosen = select_from_candidates(rgb_to_oklab(colors), counts, rgb_to_oklab(candidates), 4)
    assert sorted(chosen.tolist()) == [2, 3, 4, 5]


def test_select_returns_everything_when_k_is_large():
    chosen = select_from_candidates(np.zeros((3, 3)), np.ones(3), np.eye(3), 10)
    assert chosen.tolist() == [0, 1, 2]


def test_rare_color_weights():
    colors, counts, bins, occupied = color_histogram(four_color_image())
    assert rare_color_weights(counts, bins, occupied, 0.0) is counts
    big_and_rare = np.zeros((100, 100, 3), np.uint8)
    big_and_rare[:2, :2] = (255, 0, 0)
    colors, counts, bins, occupied = color_histogram(big_and_rare)
    plain = counts / counts.sum()
    boosted = rare_color_weights(counts, bins, occupied, 1.0)
    boosted = boosted / boosted.sum()
    red = np.argmax(colors[:, 0])
    assert boosted[red] > 10 * plain[red]


def test_rare_color_boost_keeps_a_small_vivid_color():
    """1 % red among big grey areas: without boost K-means spends all 3 colors on greys."""
    img = np.zeros((100, 100, 3), np.uint8)
    img[:40], img[40:70], img[70:] = (90, 90, 90), (130, 130, 130), (170, 170, 170)
    img[:10, :10] = (220, 20, 20)
    node = AdvancedPaintByNumbersNode()
    red = rgb_to_oklab(np.array([220, 20, 20], np.uint8))

    def closest_to_red(boost):
        palette = node.build_palette(img, 3, "kmeans", "oklab", boost)
        return np.linalg.norm(rgb_to_oklab(palette) - red, axis=1).min()

    assert closest_to_red(0.0) > 15
    assert closest_to_red(1.0) < 1
