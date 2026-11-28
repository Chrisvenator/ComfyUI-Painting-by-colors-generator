"""Region ("facet") cleanup on a label map (one palette index per pixel)."""

import cv2
import numpy as np
from scipy import ndimage

FOUR_CONNECTED = ndimage.generate_binary_structure(2, 1)


def smooth_label_borders(labels, sigma):
    """Smooth jagged region borders: each pixel takes the label that dominates a Gaussian neighbourhood.

    Like a majority filter with a round, adjustable kernel. Features thinner than about ``sigma`` pixels
    disappear, so keep it small (around 1) to preserve fine lines.
    """
    if sigma <= 0:
        return labels
    best = labels.copy()
    best_score = np.full(labels.shape, -1.0, dtype=np.float32)
    for label in np.unique(labels):
        score = cv2.GaussianBlur((labels == label).astype(np.float32), (0, 0), sigmaX=float(sigma),
                                 borderType=cv2.BORDER_REPLICATE)
        better = score > best_score
        best[better] = label
        best_score[better] = score[better]
    return best


def label_facets(labels):
    """Split a label map into facets (4-connected areas of one label).

    Returns (facet id map, label of each facet, number of facets).
    """
    facets = np.empty(labels.shape, dtype=np.int32)
    facet_labels = []
    offset = 0
    for label in np.unique(labels):
        components, count = ndimage.label(labels == label, structure=FOUR_CONNECTED)
        mask = components > 0
        facets[mask] = components[mask] - 1 + offset
        facet_labels.append(np.full(count, label, dtype=np.int64))
        offset += count
    return facets, np.concatenate(facet_labels), offset


def _adjacency(facets, n):
    """CSR adjacency (indptr, neighbours) between facets that share a pixel edge."""
    pairs = []
    for a, b in ((facets[:, :-1], facets[:, 1:]), (facets[:-1, :], facets[1:, :])):
        differs = a != b
        pairs.append(np.stack([a[differs], b[differs]], axis=1))
    pairs = np.concatenate(pairs).astype(np.int64)
    keys = np.unique(np.minimum(pairs[:, 0], pairs[:, 1]) * n + np.maximum(pairs[:, 0], pairs[:, 1]))
    lo, hi = keys // n, keys % n
    src = np.concatenate([lo, hi])
    dst = np.concatenate([hi, lo])
    order = np.argsort(src, kind="stable")
    return np.searchsorted(src[order], np.arange(n + 1)), dst[order]


def _distance_to_blends(color, neighbour_colors):
    """Distance from ``color`` to the closest neighbour color or to any 50/50-style blend of two neighbours."""
    nbrs = np.asarray(neighbour_colors, dtype=np.float64)
    best = np.min(np.linalg.norm(nbrs - color, axis=1))
    if len(nbrs) > 1:
        i, j = np.triu_indices(len(nbrs), k=1)
        start, direction = nbrs[i], nbrs[j] - nbrs[i]
        length2 = np.maximum((direction ** 2).sum(axis=1), 1e-12)
        t = np.clip(((color - start) * direction).sum(axis=1) / length2, 0.0, 1.0)
        best = min(best, float(np.min(np.linalg.norm(start + t[:, None] * direction - color, axis=1))))
    return float(best)


def merge_small_facets(labels, palette_lab, min_size, source_lab=None, keep_details=False,
                       detail_min_size=50, detail_contrast=20.0):
    """Merge facets smaller than ``min_size`` pixels into the neighbouring facet of the most similar color.

    With ``keep_details`` a small facet survives when it is at least ``detail_min_size`` pixels and its real
    color (from ``source_lab``, the image in OKLab) stands out from its surroundings by more than
    ``detail_contrast`` - i.e. it is not just a blend of the colors around it (like the soft edge between two
    areas) but a feature of its own, like a mouth line or an eye highlight.
    """
    if min_size <= 1:
        return labels
    facets, facet_labels, n = label_facets(labels)
    sizes = np.bincount(facets.ravel(), minlength=n).astype(np.int64)
    if n <= 1 or sizes.min() >= min_size:
        return labels

    indptr, neighbours = _adjacency(facets, n)
    palette_lab = np.asarray(palette_lab, dtype=np.float64)
    parent = list(range(n))
    size = sizes.tolist()
    extra = {}  # root -> raw facet ids that became neighbours through merges
    check_details = keep_details and source_lab is not None
    slices = ndimage.find_objects(facets + 1) if check_details else None

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def raw_neighbours(f):
        ids = set(neighbours[indptr[f]:indptr[f + 1]].tolist())
        ids |= extra.get(f, set())
        return ids

    def union(into, other):
        """Attach facet ``other`` to ``into`` (both roots)."""
        parent[other] = into
        size[into] += size[other]
        if size[into] < min_size:  # still small: it will be looked at again and needs the full neighbour list
            extra[into] = raw_neighbours(into) | raw_neighbours(other)
        extra.pop(other, None)

    def is_distinct_detail(f):
        slc = slices[f]
        pad = 2
        y0, x0 = max(slc[0].start - pad, 0), max(slc[1].start - pad, 0)
        y1, x1 = min(slc[0].stop + pad, labels.shape[0]), min(slc[1].stop + pad, labels.shape[1])
        window = facets[y0:y1, x0:x1]
        inside = window == f
        ring = cv2.dilate(inside.astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)).astype(bool) & ~inside
        if not ring.any():
            return False
        colors = source_lab[y0:y1, x0:x1]
        own = colors[inside].mean(axis=0)
        ring_ids, inverse = np.unique(window[ring], return_inverse=True)
        ring_roots = np.array([find(int(i)) for i in ring_ids])[inverse]
        ring_colors = colors[ring]
        around = [ring_colors[ring_roots == r].mean(axis=0) for r in np.unique(ring_roots) if r != f]
        return bool(around) and _distance_to_blends(own, around) > detail_contrast

    for f in np.argsort(sizes, kind="stable").tolist():
        if sizes[f] >= min_size:
            break
        if parent[f] != f or size[f] >= min_size:
            continue
        candidates = {find(i) for i in raw_neighbours(f)} - {f}
        if not candidates:
            continue
        if check_details and size[f] >= detail_min_size and is_distinct_detail(f):
            continue

        own = palette_lab[facet_labels[f]]
        target = min(candidates, key=lambda r: (float(((palette_lab[facet_labels[r]] - own) ** 2).sum()), -size[r]))
        union(target, f)
        # neighbours of f with the target's color now touch the target: they are one area
        for r in candidates:
            if r != target and facet_labels[r] == facet_labels[target]:
                root = find(target)
                small, big = (r, root) if size[r] <= size[root] else (root, r)
                union(big, small)

    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    return facet_labels[roots][facets].astype(labels.dtype)
