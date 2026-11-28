"""Paint by Numbers Preprocessor: Advanced - perceptual palettes, SOM, paint selection and smart region cleanup."""

import cv2
import numpy as np
import torch
from PIL import Image

from .color_science import oklab_to_rgb, rgb_to_oklab
from .palette_algorithms import (color_histogram, kmeans_palette, rare_color_weights, select_from_candidates,
                                 som_palette)
from .regions import merge_small_facets, smooth_label_borders
from .utils import nearest_color_indices, pil_to_tensor, tensor_to_pil

PALETTE_METHODS = ["kmeans", "som"]
COLOR_SPACES = ["oklab", "rgb"]
SMOOTHING_MODES = ["bilateral", "edge_preserving", "none"]


class AdvancedPaintByNumbersNode:
    """Turns an image into flat, paintable color regions.

    Compared with the K-Mean preprocessor it measures color differences the way eyes see them (OKLab),
    can build the palette with a self-organizing map, picks the best-fitting paints from a Hex Color Stack,
    and merges tiny regions into the most *similar* neighbour while keeping distinct details (mouths, eye
    highlights) that are big enough to paint.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "num_colors": ("INT", {
                    "default": 20, "min": 2, "max": 64, "step": 1,
                    "tooltip": "Maximum number of colors. With a Hex Color Stack: how many of its paints may be used."}),
                "palette_method": (PALETTE_METHODS, {
                    "default": "kmeans",
                    "tooltip": "How the palette is learned when no Hex Color Stack is connected. "
                               "som = Kohonen self-organizing map (deterministic, ordered palette)."}),
                "color_space": (COLOR_SPACES, {
                    "default": "oklab",
                    "tooltip": "oklab measures color differences like the human eye; rgb is the classic behaviour."}),
                "rare_color_boost": ("FLOAT", {
                    "default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Give small but distinct colors (eyes, lips, highlights) more weight against big areas."}),
                "smoothing": (SMOOTHING_MODES, {
                    "default": "bilateral",
                    "tooltip": "Edge-preserving smoothing before quantization (removes noise and fine texture)."}),
                "smoothing_strength": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 5.0, "step": 0.1}),
                "border_smoothing": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 5.0, "step": 0.1,
                    "tooltip": "Rounds off jagged region borders. Features thinner than about this many pixels vanish."}),
                "min_region_size": ("INT", {
                    "default": 300, "min": 0, "max": 100000, "step": 10,
                    "tooltip": "Regions with fewer pixels are merged into the most similar neighbouring region."}),
                "keep_details": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Keep small regions whose color clearly stands out from everything around them "
                               "(e.g. a mouth line) instead of merging them away."}),
                "detail_min_size": ("INT", {
                    "default": 50, "min": 1, "max": 100000, "step": 5,
                    "tooltip": "Kept details must still have at least this many pixels (match 'min_region_size' of "
                               "Calculate numbers so every kept detail gets a number)."}),
            },
            "optional": {
                "hex_stack": ("HEX_STACK",),
                "paint_lightness_weight": ("FLOAT", {
                    "default": 0.5, "min": 0.1, "max": 2.0, "step": 0.05,
                    "tooltip": "Only when matching Hex Color Stack paints in oklab: below 1, a paint with the right hue "
                               "beats one with the right brightness (keeps pale eye whites white, blush pink not brown)."}),
                "detail_contrast": ("FLOAT", {
                    "default": 20.0, "min": 1.0, "max": 100.0, "step": 1.0,
                    "tooltip": "How much (OKLab x100) a small region must differ from its surroundings to count as a detail."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("preprocessed_image",)
    FUNCTION = "process"
    CATEGORY = "image/artistic"

    # ------------------------------------------------------------------ steps
    @staticmethod
    def smooth_image(rgb, mode, strength):
        if strength <= 0 or mode == "none":
            return rgb
        if mode == "edge_preserving":
            return cv2.edgePreservingFilter(rgb, flags=cv2.RECURS_FILTER, sigma_s=10.0 + 15.0 * strength,
                                            sigma_r=float(min(0.05 + 0.06 * strength, 1.0)))
        diameter = int(strength * 3 + 3)
        sigma = strength * 20
        return cv2.bilateralFilter(rgb, diameter, sigma, sigma)

    @staticmethod
    def _to_space(rgb, space, lightness_weight=1.0):
        if space != "oklab":
            return np.asarray(rgb, dtype=np.float32)
        lab = rgb_to_oklab(rgb)
        if lightness_weight != 1.0:
            lab[..., 0] *= lightness_weight
        return lab

    @staticmethod
    def has_paints(hex_stack):
        return hex_stack is not None and hex_stack.get("count", len(hex_stack.get("rgb_colors", []))) > 0

    def build_palette(self, rgb, num_colors, method, space, rare_color_boost, hex_stack=None, lightness_weight=1.0):
        """Return palette as (k, 3) uint8 RGB."""
        colors, counts, bin_counts, occupied = color_histogram(rgb)
        weights = rare_color_weights(counts, bin_counts, occupied, rare_color_boost)

        if self.has_paints(hex_stack):
            candidates = np.asarray(hex_stack["rgb_colors"], dtype=np.float64).reshape(-1, 3)
            chosen = select_from_candidates(self._to_space(colors, space, lightness_weight), weights,
                                            self._to_space(candidates, space, lightness_weight), num_colors)
            return np.clip(np.round(candidates[chosen]), 0, 255).astype(np.uint8)

        samples = self._to_space(colors, space)

        learn = som_palette if method == "som" else kmeans_palette
        centers = learn(samples, weights, num_colors)
        centers_rgb = oklab_to_rgb(centers) if space == "oklab" else np.clip(centers, 0, 255)
        palette = np.clip(np.round(centers_rgb), 0, 255).astype(np.uint8)
        return np.unique(palette, axis=0)

    def quantize(self, rgb, palette, space, lightness_weight=1.0):
        h, w = rgb.shape[:2]
        labels = nearest_color_indices(self._to_space(rgb, space, lightness_weight).reshape(-1, 3),
                                       self._to_space(palette, space, lightness_weight))
        return labels.reshape(h, w)

    def process_one(self, rgb, num_colors, palette_method, color_space, rare_color_boost, smoothing,
                    smoothing_strength, border_smoothing, min_region_size, keep_details, detail_min_size,
                    hex_stack=None, detail_contrast=20.0, paint_lightness_weight=0.5):
        smoothed = self.smooth_image(rgb, smoothing, smoothing_strength)
        weight = paint_lightness_weight if self.has_paints(hex_stack) else 1.0
        palette = self.build_palette(smoothed, num_colors, palette_method, color_space, rare_color_boost, hex_stack, weight)
        labels = self.quantize(smoothed, palette, color_space, weight)
        labels = smooth_label_borders(labels, border_smoothing)
        if min_region_size > 1:
            labels = merge_small_facets(
                labels, rgb_to_oklab(palette), min_region_size,
                source_lab=rgb_to_oklab(smoothed) if keep_details else None,
                keep_details=keep_details, detail_min_size=detail_min_size, detail_contrast=detail_contrast,
            )
        return palette[labels]

    def process(self, original_image, num_colors, palette_method, color_space, rare_color_boost, smoothing,
                smoothing_strength, border_smoothing, min_region_size, keep_details, detail_min_size,
                hex_stack=None, detail_contrast=20.0, paint_lightness_weight=0.5):
        batch = original_image if len(original_image.shape) == 4 else original_image.unsqueeze(0)
        results = []
        for image in batch:
            rgb = np.array(tensor_to_pil(image).convert("RGB"))
            out = self.process_one(rgb, num_colors, palette_method, color_space, rare_color_boost, smoothing,
                                   smoothing_strength, border_smoothing, min_region_size, keep_details,
                                   detail_min_size, hex_stack, detail_contrast, paint_lightness_weight)
            results.append(pil_to_tensor(Image.fromarray(out)))
        return (torch.cat(results, dim=0),)
