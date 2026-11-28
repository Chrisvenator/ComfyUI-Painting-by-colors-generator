import numpy as np

from paintingbycolors.color_science import rgb_to_oklab
from paintingbycolors.regions import label_facets, merge_small_facets, smooth_label_borders
from paintingbycolors.utils import unique_colors


def test_label_facets_uses_four_connectivity():
    labels = np.zeros((6, 6), dtype=np.int32)
    labels[1, 1] = labels[2, 2] = 1  # diagonal neighbours: two separate areas
    facets, facet_labels, n = label_facets(labels)
    assert n == 3
    assert sorted(facet_labels.tolist()) == [0, 1, 1]
    assert facets[1, 1] != facets[2, 2]


def test_smooth_label_borders_removes_specks_keeps_shapes():
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[10:30, 10:30] = 1
    labels[3, 3] = 2  # single pixel speck
    smoothed = smooth_label_borders(labels, 1.0)
    assert smoothed[3, 3] == 0
    assert (smoothed == 1).sum() > 0.9 * 400
    np.testing.assert_array_equal(smooth_label_borders(labels, 0), labels)


def _merge(img, min_size, **kwargs):
    palette, labels, _ = unique_colors(img)
    merged = merge_small_facets(labels, rgb_to_oklab(palette), min_size, source_lab=rgb_to_oklab(img), **kwargs)
    return palette[merged]


def test_small_region_merges_into_most_similar_neighbour():
    img = np.zeros((60, 60, 3), np.uint8)
    img[:, :30] = (220, 40, 40)   # red
    img[:, 30:] = (40, 40, 220)   # blue
    img[25:35, 24:34] = (235, 90, 90)  # light red patch straddling the red/blue border
    out = _merge(img, 200)
    assert np.all(out[25:35, 24:34] == (220, 40, 40))  # became red: similar color wins over position
    assert np.all(out[:, 40:] == (40, 40, 220))


def test_large_regions_are_untouched():
    img = np.zeros((50, 50, 3), np.uint8)
    img[:, 25:] = 255
    np.testing.assert_array_equal(_merge(img, 100), img)


def _skin_with_line_and_sliver():
    img = np.full((80, 120, 3), (240, 180, 150), np.uint8)        # skin
    img[20:22, 20:70] = (30, 20, 25)                               # thin dark line: 100 px, a real detail
    img[50:, :] = (120, 40, 120)                                   # purple area below
    img[49, 20:110] = (180, 110, 135)                              # 90 px blend of skin and purple (soft edge)
    return img


def test_keep_details_keeps_distinct_lines_but_not_blend_slivers():
    img = _skin_with_line_and_sliver()
    kept = _merge(img, 300, keep_details=True, detail_min_size=50, detail_contrast=20)
    assert np.all(kept[20:22, 20:70] == (30, 20, 25))                       # the line survives
    assert not np.any(np.all(kept == (180, 110, 135), axis=2))              # the blend sliver is merged away

    plain = _merge(img, 300, keep_details=False)
    assert not np.any(np.all(plain == (30, 20, 25), axis=2))                # without details the line goes too


def test_details_below_min_detail_size_are_merged():
    img = _skin_with_line_and_sliver()
    out = _merge(img, 300, keep_details=True, detail_min_size=150, detail_contrast=20)
    assert not np.any(np.all(out == (30, 20, 25), axis=2))
