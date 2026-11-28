"""Perceptual color math: sRGB <-> OKLab, and a simple Kubelka-Munk model for mixing paints.

OKLab (Björn Ottosson, 2020) is a perceptual color space: straight-line (Euclidean) distances in it match
how different two colors *look* far better than distances in RGB. Values here are scaled by 100, so
L runs 0..100 and a difference of ~2 is roughly the smallest difference people notice.
"""

import numpy as np

OKLAB_SCALE = 100.0

_RGB_TO_LMS = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_LMS_TO_LAB = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])
_LMS_TO_RGB = np.linalg.inv(_RGB_TO_LMS)
_LAB_TO_LMS = np.linalg.inv(_LMS_TO_LAB)


def srgb_to_linear(rgb):
    """sRGB values 0..255 -> linear light 0..1."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear):
    """Linear light 0..1 -> sRGB 0..255 (float, clipped to the displayable range)."""
    lin = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return 255.0 * np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


_SRGB_LUT = srgb_to_linear(np.arange(256)).astype(np.float32)


def rgb_to_oklab(rgb):
    """RGB (..., 3) in 0..255 (uint8 or float) -> OKLab (..., 3) float32, scaled by 100."""
    arr = np.asarray(rgb)
    linear = _SRGB_LUT[arr] if arr.dtype == np.uint8 else srgb_to_linear(arr).astype(np.float32)
    shape = linear.shape
    lms = linear.reshape(-1, 3) @ _RGB_TO_LMS.T.astype(np.float32)
    lab = np.cbrt(lms) @ _LMS_TO_LAB.T.astype(np.float32)
    return (lab * OKLAB_SCALE).reshape(shape).astype(np.float32)


def oklab_to_rgb(lab):
    """OKLab (..., 3) scaled by 100 -> RGB (..., 3) float 0..255 (out-of-gamut colors are clipped)."""
    lab = np.asarray(lab, dtype=np.float64)
    shape = lab.shape
    lms = (lab.reshape(-1, 3) / OKLAB_SCALE) @ _LAB_TO_LMS.T
    linear = (lms ** 3) @ _LMS_TO_RGB.T
    return linear_to_srgb(linear).reshape(shape)


# Real paints never reflect exactly 0% or 100% of the light; this keeps black from being infinitely strong.
_MIN_REFLECTANCE, _MAX_REFLECTANCE = 0.02, 0.995


def mix_colors(rgb_colors, parts, model="kubelka_munk"):
    """Predict the color of mixing paints.

    rgb_colors: (n, 3) RGB 0..255, parts: n relative amounts (e.g. [1, 3]).
    model:
      * "kubelka_munk" - subtractive mixing like real pigments (blue + yellow -> green, a little black darkens a lot).
      * "average_rgb"  - plain average of the RGB values (what a screen would do).
    Returns RGB (3,) float 0..255. This is an approximation: real paints differ in tinting strength.
    """
    rgb = np.asarray(rgb_colors, dtype=np.float64).reshape(-1, 3)
    amounts = np.asarray(parts, dtype=np.float64).reshape(-1)
    amounts = amounts / amounts.sum()
    if model == "average_rgb":
        return (amounts[:, None] * rgb).sum(axis=0)

    # Two-constant Kubelka-Munk: every paint absorbs (K) and scatters (S) light. K/S follows from the
    # paint's reflectance; S is unknown from a color alone, so light paints (white!) are assumed to scatter
    # more - that is what makes a little white lighten a mix so strongly.
    span = _MAX_REFLECTANCE - _MIN_REFLECTANCE
    linear = srgb_to_linear(rgb)
    reflectance = _MIN_REFLECTANCE + span * linear
    k_over_s = (1.0 - reflectance) ** 2 / (2.0 * reflectance)
    scattering = 0.1 + linear @ np.array([0.2126, 0.7152, 0.0722])  # relative luminance
    absorption = k_over_s * scattering[:, None]
    mixed_ks = (amounts[:, None] * absorption).sum(axis=0) / (amounts * scattering).sum()
    mixed = 1.0 + mixed_ks - np.sqrt(mixed_ks ** 2 + 2.0 * mixed_ks)
    return linear_to_srgb((mixed - _MIN_REFLECTANCE) / span)
