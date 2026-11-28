"""Lineart generated directly from the borders between color regions of a preprocessed image."""

import cv2
import numpy as np
import torch

from PIL import Image

from .utils import hex_to_rgb, pack_rgb, pil_to_tensor, tensor_to_pil


class RegionLineartNode:
    """Draws a line wherever two neighbouring pixels have different colors.

    Unlike a generic lineart model, the lines match the paint regions exactly, so every
    region that gets a number is closed.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "preprocessed_image": ("IMAGE",),
                "line_thickness": ("INT", {"default": 1, "min": 1, "max": 20, "step": 1}),
                "line_color": ("STRING", {"default": "#000000", "multiline": False}),
                "background": (["white", "faint_colors"], {
                    "default": "white",
                    "tooltip": "faint_colors keeps a light tint of each region (handy as a painting preview)."}),
                "faint_strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("lineart", "line_mask")
    FUNCTION = "create_lineart"
    CATEGORY = "image/artistic"

    @staticmethod
    def region_borders(image_np, thickness=1):
        """Boolean mask of region borders (one pixel wide, then grown to ``thickness``)."""
        labels = pack_rgb(image_np)

        edges = np.zeros(labels.shape, dtype=bool)
        edges[:, :-1] |= labels[:, 1:] != labels[:, :-1]
        edges[:-1, :] |= labels[1:, :] != labels[:-1, :]
        if thickness > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
            edges = cv2.dilate(edges.astype(np.uint8), kernel).astype(bool)
        return edges

    def create_lineart(self, preprocessed_image, line_thickness, line_color, background, faint_strength):
        batch = preprocessed_image if len(preprocessed_image.shape) == 4 else preprocessed_image.unsqueeze(0)
        line_rgb = np.array(hex_to_rgb(line_color, (0, 0, 0)), dtype=np.uint8)
        images, masks = [], []
        for image in batch:
            img = np.array(tensor_to_pil(image).convert("RGB"))
            edges = self.region_borders(img, line_thickness)

            if background == "faint_colors":
                out = (255 - (255 - img.astype(np.float32)) * faint_strength).astype(np.uint8)
            else:
                out = np.full_like(img, 255)
            out[edges] = line_rgb

            images.append(pil_to_tensor(Image.fromarray(out)))
            masks.append(torch.from_numpy(edges.astype(np.float32)).unsqueeze(0))
        return torch.cat(images, dim=0), torch.cat(masks, dim=0)
