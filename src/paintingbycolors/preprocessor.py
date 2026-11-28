import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy import ndimage
from sklearn.cluster import KMeans

from .utils import nearest_color_indices, pil_to_tensor, tensor_to_pil, unique_colors

_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


class EnhancedPaintByNumbersNode:
    """Reduces an image to a small set of flat color regions.

    Internally everything works on a *label map* (one palette index per pixel), so the output
    only ever contains palette colors - no blended in-between shades that would later need
    their own number.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "original_image": ("IMAGE",),
                "blur_radius": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 100.0,
                    "step": 0.1,
                    "display": "number"
                }),
                "color_intensity": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.5,
                    "max": 2.0,
                    "step": 0.1,
                    "display": "number"
                }),
                "noise_reduction_strength": ("FLOAT", {
                    "default": 5.0,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.1,
                    "display": "number"
                }),
                "bilateral_filter": ("BOOLEAN", {
                    "default": True,
                    "display": "checkbox"
                }),
                "morphological_cleanup": ("BOOLEAN", {
                    "default": True,
                    "display": "checkbox"
                }),
                "min_region_size": ("INT", {
                    "default": 800,
                    "min": 0,
                    "max": 100000,
                    "step": 10,
                    "display": "number",
                    "tooltip": "Regions smaller than about half this many pixels are merged into their surroundings.",
                }),
            },
            "optional": {
                "hex_stack": ("HEX_STACK",),
                "num_colors": ("INT", {
                    "default": 20,
                    "min": 2,
                    "max": 50,
                    "step": 1,
                    "display": "number"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("preprocessed_image",)
    FUNCTION = "process"
    CATEGORY = "image/artistic"

    # ------------------------------------------------------------------ conversions
    def tensor_to_pil(self, tensor):
        """Convert ComfyUI tensor to PIL Image"""
        return tensor_to_pil(tensor)

    def pil_to_tensor(self, pil_image):
        """Convert PIL Image to ComfyUI tensor format"""
        return pil_to_tensor(pil_image)

    # ------------------------------------------------------------------ filtering
    def denoise_image(self, image_pil, noise_reduction_strength, use_bilateral):
        """Apply denoising to reduce compression artifacts"""
        img = np.array(image_pil.convert("RGB"))

        if use_bilateral and noise_reduction_strength > 0:
            # Bilateral filter preserves edges while reducing noise
            diameter = int(noise_reduction_strength * 3 + 3)
            sigma = noise_reduction_strength * 20
            img = cv2.bilateralFilter(img, diameter, sigma, sigma)

        # Additional Gaussian blur for very noisy images
        if noise_reduction_strength > 2.0:
            kernel_size = int((noise_reduction_strength - 2.0) * 2 + 1)
            if kernel_size % 2 == 0:
                kernel_size += 1
            img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

        return Image.fromarray(img)

    # ------------------------------------------------------------------ quantization
    @staticmethod
    def _prepare_pixels(image_pil, intensity):
        pixels = np.array(image_pil.convert("RGB")).reshape(-1, 3).astype(np.float32)
        if intensity != 1.0:
            pixels = np.clip(pixels * intensity, 0, 255)
        return pixels

    def _kmeans_palette(self, pixels, num_colors):
        """Cluster colors with K-means on a pixel sample. Returns palette (K,3) float32."""
        n_samples = min(50000, len(pixels))
        if len(pixels) > n_samples:
            step = len(pixels) // n_samples
            sampled = pixels[::step]
        else:
            sampled = pixels

        unique = np.unique(sampled, axis=0)
        n_clusters = max(1, min(num_colors, len(unique)))
        if len(unique) <= n_clusters:
            return unique.astype(np.float32)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
        kmeans.fit(sampled)
        return kmeans.cluster_centers_.astype(np.float32)

    def _quantize_labels(self, image_pil, num_colors, intensity, hex_stack=None):
        """Return (labels HxW int32, palette Kx3 uint8)."""
        w, h = image_pil.size
        pixels = self._prepare_pixels(image_pil, intensity)

        if hex_stack is not None and hex_stack.get("count", 0) > 0:
            palette = np.asarray(hex_stack["rgb_colors"], dtype=np.float32)
            if len(palette) > num_colors:
                palette = self.select_optimal_colors_from_palette(image_pil, palette, num_colors)
        else:
            palette = self._kmeans_palette(pixels, num_colors)

        labels = nearest_color_indices(pixels, palette).reshape(h, w)
        palette_u8 = np.clip(np.round(palette), 0, 255).astype(np.uint8)
        return labels, palette_u8

    def quantize_colors_improved(self, image_pil, num_colors, intensity=1.0):
        """Automatic color quantization via K-means."""
        labels, palette = self._quantize_labels(image_pil, num_colors, intensity)
        return Image.fromarray(palette[labels])

    def quantize_to_hex_palette(self, image_pil, hex_colors, rgb_colors, intensity=1.0):
        """Quantize image colors to the provided palette (nearest color)."""
        w, h = image_pil.size
        palette = np.asarray(rgb_colors, dtype=np.float32)
        labels = nearest_color_indices(self._prepare_pixels(image_pil, intensity), palette).reshape(h, w)
        return Image.fromarray(np.clip(np.round(palette), 0, 255).astype(np.uint8)[labels])

    def select_optimal_colors_from_palette(self, image_pil, rgb_colors, max_colors):
        """Select the palette colors that best represent the image."""
        rgb_colors = np.asarray(rgb_colors, dtype=np.float32)
        pixels = np.array(image_pil.convert("RGB")).reshape(-1, 3).astype(np.float32)

        n_samples = min(20000, len(pixels))
        if len(pixels) > n_samples:
            rng = np.random.default_rng(42)
            pixels = pixels[rng.choice(len(pixels), n_samples, replace=False)]

        distances = np.sum((pixels[:, np.newaxis, :] - rgb_colors[np.newaxis, :, :]) ** 2, axis=2)
        usage = np.bincount(np.argmin(distances, axis=1), minlength=len(rgb_colors))
        avg_distance = distances.mean(axis=0)
        scores = usage / (1.0 + avg_distance / 100.0)

        num_to_select = min(max_colors, len(rgb_colors))
        selected = np.argsort(-scores, kind="stable")[:num_to_select]
        return rgb_colors[np.sort(selected)]

    # ------------------------------------------------------------------ label-map cleanup
    @staticmethod
    def remove_small_regions_labels(labels, min_size, max_passes=3):
        """Merge connected regions smaller than ``min_size`` pixels into the nearest larger region."""
        if min_size <= 1:
            return labels
        labels = labels.copy()
        for _ in range(max_passes):
            small = np.zeros(labels.shape, dtype=bool)
            for k in np.unique(labels):
                components, n = ndimage.label(labels == k, structure=_EIGHT_CONNECTED)
                if n == 0:
                    continue
                sizes = np.bincount(components.ravel())
                is_small = sizes < min_size
                is_small[0] = False
                if is_small.any():
                    small |= is_small[components]
            if not small.any() or small.all():
                break
            # every small-region pixel takes the label of the nearest pixel that is not in a small region
            _, (iy, ix) = ndimage.distance_transform_edt(small, return_indices=True)
            labels = labels[iy, ix]
        return labels

    @staticmethod
    def majority_filter_labels(labels, num_labels, ksize=3):
        """Replace each label with the 3x3 majority label (only when there is a clear majority)."""
        best = labels.copy()
        best_count = np.zeros(labels.shape, dtype=np.float32)
        for k in range(num_labels):
            mask = (labels == k).astype(np.float32)
            if not mask.any():
                continue
            count = cv2.boxFilter(mask, -1, (ksize, ksize), normalize=False, borderType=cv2.BORDER_REPLICATE)
            better = count > best_count
            best[better] = k
            best_count[better] = count[better]
        return np.where(best_count > (ksize * ksize) / 2.0, best, labels).astype(labels.dtype)

    @staticmethod
    def _image_to_labels(image_np):
        palette, labels, _ = unique_colors(image_np)
        return labels, palette

    def clean_small_regions(self, image_np, min_size):
        """Remove small isolated regions (works on an RGB image of flat colors)."""
        if min_size <= 0:
            return image_np
        labels, palette = self._image_to_labels(image_np)
        labels = self.remove_small_regions_labels(labels, min_size)
        return palette[labels].astype(image_np.dtype)

    def apply_gentle_cleanup(self, image_np):
        """Smooth jagged region borders with a majority filter (never introduces new colors)."""
        image_np = np.asarray(image_np).astype(np.uint8)
        labels, palette = self._image_to_labels(image_np)
        if len(palette) > 256:  # not a quantized image - nothing sensible to do
            return image_np.copy()
        labels = self.majority_filter_labels(labels, len(palette))
        return palette[labels].astype(np.uint8)

    # ------------------------------------------------------------------ pipeline
    def create_color_quantized_image(self, original_pil, hex_stack, num_colors, blur_radius,
                                     color_intensity, noise_reduction_strength,
                                     use_bilateral, use_morphological, min_region_size):
        """Create clean color quantized image optimized for paint-by-numbers"""
        image = original_pil.convert("RGB")

        if noise_reduction_strength > 0:
            image = self.denoise_image(image, noise_reduction_strength * 0.7, use_bilateral)

        if blur_radius > 0:
            image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius * 0.8))

        labels, palette = self._quantize_labels(image, num_colors, color_intensity, hex_stack)

        if use_morphological:
            labels = self.majority_filter_labels(labels, len(palette))

        if min_region_size > 0:
            labels = self.remove_small_regions_labels(labels, max(min_region_size // 2, 10))

        return Image.fromarray(palette[labels])

    def process(self, original_image, blur_radius, color_intensity,
                noise_reduction_strength, bilateral_filter, morphological_cleanup,
                min_region_size, hex_stack=None, num_colors=20):
        """Process every image in the batch and return the color quantized result"""
        batch = original_image if len(original_image.shape) == 4 else original_image.unsqueeze(0)
        results = []
        for image in batch:
            result_pil = self.create_color_quantized_image(
                self.tensor_to_pil(image).convert("RGB"), hex_stack, num_colors, blur_radius,
                color_intensity, noise_reduction_strength, bilateral_filter,
                morphological_cleanup, min_region_size
            )
            results.append(self.pil_to_tensor(result_pil))
        return (torch.cat(results, dim=0),)
