"""Palette construction: color histograms, K-means, a Kohonen self-organizing map, and best-fit paint selection.

All functions work in whatever color space the samples are given in (RGB or OKLab).
"""

import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans


def squared_distances(points, centers):
    """(n, d) x (k, d) -> (n, k) squared Euclidean distances (non-negative)."""
    points = np.asarray(points, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    d = (points ** 2).sum(1)[:, None] - 2.0 * points @ centers.T + (centers ** 2).sum(1)[None, :]
    return np.maximum(d, 0.0)


def color_histogram(image_rgb, bits=5):
    """Reduce an image to weighted color samples.

    Pixels are grouped into 2**(3*bits) RGB bins; each occupied bin becomes one sample at the exact mean
    color of its pixels. Returns (colors (n,3) float RGB, counts (n,), bin_counts 3-D array, occupied mask).
    """
    pixels = np.asarray(image_rgb, dtype=np.uint8).reshape(-1, 3)
    q = (pixels >> (8 - bits)).astype(np.int32)
    index = (q[:, 0] << (2 * bits)) | (q[:, 1] << bits) | q[:, 2]
    n_bins = 1 << (3 * bits)
    counts = np.bincount(index, minlength=n_bins).astype(np.float64)
    sums = np.stack([np.bincount(index, weights=pixels[:, c], minlength=n_bins) for c in range(3)], axis=1)
    occupied = counts > 0
    colors = sums[occupied] / counts[occupied, None]
    return colors, counts[occupied], counts.reshape((1 << bits,) * 3), occupied


def rare_color_weights(counts, bin_counts, occupied, boost):
    """Sample weights that give small-but-distinct colors more say.

    boost = 0 -> plain pixel counts (big areas dominate, classic K-means behaviour).
    boost = 1 -> every *region of color space* counts about the same, no matter how many pixels it covers.
    """
    boost = float(np.clip(boost, 0.0, 1.0))
    if boost == 0.0:
        return counts
    density = ndimage.gaussian_filter(bin_counts, sigma=1.0, mode="constant").ravel()[occupied]
    return counts / np.power(np.maximum(density, 1e-9), boost)


def kmeans_palette(samples, weights, k, seed=0):
    """Weighted K-means (K-means++ init, best of 4 runs). Returns (k, d) centers."""
    samples = np.asarray(samples, dtype=np.float64)
    k = int(min(k, len(samples)))
    if len(samples) <= k:
        return samples.copy()
    model = KMeans(n_clusters=k, n_init=4, random_state=seed, max_iter=300)
    model.fit(samples, sample_weight=np.asarray(weights, dtype=np.float64))
    return model.cluster_centers_


def som_palette(samples, weights, k, epochs=40, sigma_end=0.3, polish_iterations=10):
    """Kohonen self-organizing map (batch algorithm) with a 1-D chain of ``k`` neurons.

    The chain starts along the main axis of the color cloud and is trained with a shrinking neighbourhood,
    so neighbouring neurons end up with similar colors (the palette comes out *ordered*). Neurons that win no
    samples at the end are moved to the worst-represented colors, then a few plain K-means steps polish it.
    Deterministic: the same image always gives the same palette.
    """
    x = np.asarray(samples, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    k = int(min(k, len(x)))
    if len(x) <= k:
        return x.copy()

    # ordered initialisation: weighted quantiles along the first principal component
    mean = w @ x
    centered = x - mean
    _, vectors = np.linalg.eigh((centered * w[:, None]).T @ centered)
    order = np.argsort(centered @ vectors[:, -1])
    cdf = np.cumsum(w[order])
    picks = np.searchsorted(cdf, (np.arange(k) + 0.5) / k * cdf[-1])
    neurons = x[order[np.minimum(picks, len(x) - 1)]].copy()

    grid = np.arange(k, dtype=np.float64)
    sigma_start = max(1.0, k / 4.0)
    for epoch in range(epochs):
        sigma = sigma_start * (sigma_end / sigma_start) ** (epoch / max(epochs - 1, 1))
        winner = np.argmin(squared_distances(x, neurons), axis=1)
        hits = np.bincount(winner, weights=w, minlength=k)
        sums = np.stack([np.bincount(winner, weights=w * x[:, c], minlength=k) for c in range(x.shape[1])], axis=1)
        neighbourhood = np.exp(-((grid[:, None] - grid[None, :]) ** 2) / (2.0 * sigma ** 2))
        denominator = neighbourhood @ hits
        ok = denominator > 1e-12
        neurons[ok] = (neighbourhood @ sums)[ok] / denominator[ok, None]

    return _revive_and_polish(x, w, neurons, polish_iterations)


def _revive_and_polish(x, w, centers, iterations):
    centers = centers.copy()
    k = len(centers)
    for _ in range(iterations + 1):
        dist = squared_distances(x, centers)
        winner = np.argmin(dist, axis=1)
        hits = np.bincount(winner, weights=w, minlength=k)
        dead = np.flatnonzero(hits <= 0)
        if len(dead):
            error = w * dist[np.arange(len(x)), winner]
            for neuron in dead:
                worst = int(np.argmax(error))
                centers[neuron] = x[worst]
                error = np.minimum(error, w * squared_distances(x, x[worst:worst + 1])[:, 0])
            continue
        sums = np.stack([np.bincount(winner, weights=w * x[:, c], minlength=k) for c in range(x.shape[1])], axis=1)
        new_centers = sums / hits[:, None]
        if np.allclose(new_centers, centers, atol=1e-6):
            break
        centers = new_centers
    return centers


def select_from_candidates(samples, weights, candidates, k, refine_iterations=10):
    """Pick the ``k`` candidate colors (e.g. your paints) that reproduce the image with the least total error.

    Greedy forward selection (each step adds the paint that lowers the weighted squared error most), then
    Voronoi refinement: for each group of image colors, swap in the paint that fits that group best.
    Returns sorted candidate indices.
    """
    distances = squared_distances(samples, candidates).astype(np.float32)
    w = np.asarray(weights, dtype=np.float64)
    w = (w / w.sum()).astype(np.float32)
    n_candidates = distances.shape[1]
    k = int(min(k, n_candidates))
    if k >= n_candidates:
        return np.arange(n_candidates)

    selected = []
    best = None
    for _ in range(k):
        cost = w @ (distances if best is None else np.minimum(distances, best[:, None]))
        cost[selected] = np.inf
        choice = int(np.argmin(cost))
        selected.append(choice)
        best = distances[:, choice].copy() if best is None else np.minimum(best, distances[:, choice])

    total = float(w @ best)
    for _ in range(refine_iterations):
        assignment = np.argmin(distances[:, selected], axis=1)
        group_weights = np.zeros((len(selected), len(w)), dtype=np.float32)
        group_weights[assignment, np.arange(len(w))] = w
        group_cost = group_weights @ distances  # (k, candidates): cost of serving each group with each paint
        proposal = list(selected)
        for group in np.argsort(-group_weights.sum(axis=1)):
            order = np.argsort(group_cost[group])
            for candidate in order:
                if candidate == proposal[group] or candidate not in proposal:
                    proposal[group] = int(candidate)
                    break
        new_total = float(w @ distances[:, proposal].min(axis=1))
        if new_total >= total - 1e-9:
            break
        selected, total = proposal, new_total

    return np.array(sorted(selected))
