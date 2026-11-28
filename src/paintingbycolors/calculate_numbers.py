import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from sklearn.cluster import KMeans

from .color_legend import render_legend
from .color_science import rgb_to_oklab
from .regions import label_facets
from .utils import PALETTE_TYPE, load_font, nearest_color_indices, pil_to_tensor, rgb_to_hex, tensor_to_pil, unique_colors

_FOUR_CONNECTED = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
NUMBERING_MODES = ["brightness", "hex_stack_order", "most_used_first", "similar_colors_adjacent"]
# An image with at most this many colors is treated as already quantized: its colors are used exactly.
EXACT_COLOR_LIMIT = 64


def similarity_order(colors_rgb):
    """Order colors along a short path through OKLab (lightest first), so similar colors get adjacent numbers."""
    lab = rgb_to_oklab(np.asarray(colors_rgb, dtype=np.float64)).astype(np.float64)
    n = len(lab)
    if n <= 2:
        return np.argsort(-lab[:, 0], kind="stable")
    dist = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=2)
    path = [int(np.argmax(lab[:, 0]))]
    remaining = set(range(n)) - set(path)
    while remaining:
        nxt = min(remaining, key=lambda j: dist[path[-1], j])
        path.append(nxt)
        remaining.remove(nxt)
    improved = True
    while improved:  # 2-opt on an open path
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                before = dist[path[i - 1], path[i]] + (dist[path[j], path[j + 1]] if j + 1 < n else 0.0)
                after = dist[path[i - 1], path[j]] + (dist[path[i], path[j + 1]] if j + 1 < n else 0.0)
                if after < before - 1e-9:
                    path[i:j + 1] = path[i:j + 1][::-1]
                    improved = True
    return np.array(path)


class ImprovedPaintByNumbersTemplateNode:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "preprocessed_image": ("IMAGE",),
                "num_colors": ("INT", {
                    "default": 20,
                    "min": 2,
                    "max": 1000,
                    "step": 1,
                    "display": "number"
                }),
                "font_size": ("INT", {
                    "default": 14,
                    "min": 2,
                    "max": 100,
                    "step": 1,
                    "display": "number"
                }),
                "min_region_size": ("INT", {
                    "default": 50,
                    "min": 0,
                    "max": 100000,
                    "step": 10,
                    "display": "number",
                    "tooltip": "Regions with fewer pixels get no number.",
                }),
                "numbers_density": ("FLOAT", {
                    "default": 0.000,
                    "min": 0.0,
                    "max": 1,
                    "step": 0.0005,
                    "display": "number",
                    "tooltip": "0 = one number per region. Higher = extra numbers in large regions (numbers per pixel).",
                }),
                "color_merge_threshold": ("FLOAT", {
                    "default": 5.0,
                    "min": 5.0,
                    "max": 50.0,
                    "step": 2.5,
                    "display": "number"
                }),
            },
            "optional": {
                "lineart_image": ("IMAGE", {
                    "tooltip": "Optional. Without it, region borders are taken straight from the preprocessed image."}),
                "hex_stack": ("HEX_STACK",),
                "numbering": (NUMBERING_MODES, {
                    "default": "brightness",
                    "tooltip": "hex_stack_order keeps each paint's number equal to its line in the Hex Color Stack. "
                               "similar_colors_adjacent gives similar colors neighbouring numbers."}),
                "auto_shrink_font": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Shrink numbers that would not fit inside small regions."}),
                "min_font_size": ("INT", {"default": 6, "min": 2, "max": 100, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", PALETTE_TYPE)
    RETURN_NAMES = ("numbers_image", "color_palette", "palette")
    FUNCTION = "create_template"
    CATEGORY = "image/artistic"

    def tensor_to_pil(self, tensor):
        """Convert ComfyUI tensor to PIL Image"""
        return tensor_to_pil(tensor)

    def pil_to_tensor(self, pil_image):
        """Convert PIL Image to ComfyUI tensor format"""
        return pil_to_tensor(pil_image)

    # ------------------------------------------------------------------ colors
    def get_colors_from_hex_stack(self, hex_stack, num_colors):
        """Extract colors from hex stack, limited to num_colors, sorted by brightness"""
        if hex_stack is None or 'rgb_colors' not in hex_stack:
            return None
        rgb_colors = np.asarray(hex_stack['rgb_colors'])
        if len(rgb_colors) == 0:
            return None
        limited = rgb_colors[:num_colors]
        return limited[np.argsort(np.mean(limited, axis=1), kind="stable")]

    def _image_colors(self, image_pil, num_colors, merge_threshold, exact=False):
        """Colors present in the image.

        Exact colors are used when ``exact`` is set (a hex stack decides the colors) or the image is clearly
        already quantized; otherwise K-means + merging reduces them to ``num_colors``.
        """
        unique, _, counts = unique_colors(np.array(image_pil.convert("RGB")))
        if exact or len(unique) <= max(num_colors, EXACT_COLOR_LIMIT):
            return unique.astype(np.float32), counts

        unique = unique.astype(np.float32)
        initial_clusters = min(num_colors * 2, len(unique))
        kmeans = KMeans(n_clusters=initial_clusters, random_state=42, n_init=10)
        kmeans.fit(unique, sample_weight=counts)
        centers = kmeans.cluster_centers_
        weights = np.bincount(kmeans.labels_, weights=counts, minlength=initial_clusters)

        # Merge near-identical centers, biggest clusters first
        merged, merged_weights = [], []
        used = np.zeros(len(centers), dtype=bool)
        for i in np.argsort(-weights):
            if used[i]:
                continue
            group = (~used) & (np.linalg.norm(centers - centers[i], axis=1) <= merge_threshold)
            used |= group
            merged.append(np.average(centers[group], axis=0, weights=weights[group] + 1e-9))
            merged_weights.append(weights[group].sum())
            if len(merged) >= num_colors:
                break
        return np.array(merged, dtype=np.float32), np.array(merged_weights)

    def extract_dominant_colors(self, paint_by_numbers_pil, num_colors, merge_threshold, hex_stack=None):
        """Colors to number, sorted by brightness.

        With a hex stack, every image color is snapped to its nearest stack color and only the stack
        colors actually used are returned (so the numbers match the paints in the preprocessed image).
        """
        has_stack = hex_stack is not None and len(hex_stack.get('rgb_colors', [])) > 0
        colors, _ = self._image_colors(paint_by_numbers_pil, num_colors, merge_threshold, exact=has_stack)
        if has_stack:
            stack_rgb = np.asarray(hex_stack['rgb_colors'], dtype=np.float32)
            used = np.unique(nearest_color_indices(colors, stack_rgb))
            colors = stack_rgb[used]
        return colors[np.argsort(np.mean(colors, axis=1), kind="stable")]

    def build_palette(self, paint_by_numbers_pil, num_colors, merge_threshold, hex_stack=None, numbering="brightness"):
        """Return a PBN_PALETTE dict (colors + the number painted for each color)."""
        has_stack = hex_stack is not None and len(hex_stack.get('rgb_colors', [])) > 0
        colors, weights = self._image_colors(paint_by_numbers_pil, num_colors, merge_threshold, exact=has_stack)
        names = [None] * len(colors)
        hexes = [rgb_to_hex(c) for c in colors]
        stack_index = list(range(len(colors)))

        if has_stack:
            stack_rgb = np.asarray(hex_stack['rgb_colors'], dtype=np.float32)
            stack_hex = list(hex_stack.get('hex_colors') or [rgb_to_hex(c) for c in stack_rgb])
            stack_names = list(hex_stack.get('names') or [None] * len(stack_rgb))
            nearest = nearest_color_indices(colors, stack_rgb)
            # An already-quantized image may contain colors that are not in this stack (e.g. the preprocessor got
            # the Paint Mixer's stack but this node the plain one). Those keep their own entry instead of being
            # silently snapped onto another paint's number.
            quantized = len(colors) <= EXACT_COLOR_LIMIT
            in_stack = np.abs(stack_rgb[nearest] - colors).max(axis=1) <= 1.5
            groups = {}
            for i in range(len(colors)):
                key = int(nearest[i]) if (in_stack[i] or not quantized) else len(stack_rgb) + i
                groups[key] = groups.get(key, 0.0) + float(weights[i])
            stack_index = sorted(groups)
            weights = np.array([groups[k] for k in stack_index])
            colors = np.array([stack_rgb[k] if k < len(stack_rgb) else colors[k - len(stack_rgb)] for k in stack_index])
            hexes = [stack_hex[k] if k < len(stack_rgb) else rgb_to_hex(colors[j]) for j, k in enumerate(stack_index)]
            names = [stack_names[k] if k < len(stack_rgb) else None for k in stack_index]

        if numbering == "most_used_first":
            order = np.argsort(-np.asarray(weights), kind="stable")
        elif numbering == "hex_stack_order" and hex_stack is not None:
            order = np.arange(len(colors))  # already in stack order
        elif numbering == "similar_colors_adjacent":
            order = similarity_order(colors)
        else:
            order = np.argsort(np.mean(colors, axis=1), kind="stable")

        if numbering == "hex_stack_order" and hex_stack is not None:
            numbers = [stack_index[i] + 1 for i in order]
        else:
            numbers = list(range(1, len(order) + 1))

        return {
            "numbers": numbers,
            "rgb_colors": np.asarray(colors, dtype=np.float32)[order],
            "hex_colors": [hexes[i] for i in order],
            "names": [names[i] for i in order],
            "pixel_counts": [int(weights[i]) for i in order],
        }

    def create_color_map(self, paint_by_numbers_pil, colors):
        """Map each pixel to its closest color (1-indexed)."""
        img = np.array(paint_by_numbers_pil.convert("RGB"))
        h, w = img.shape[:2]
        return (nearest_color_indices(img.reshape(-1, 3), colors) + 1).reshape(h, w).astype(np.int32)

    # ------------------------------------------------------------------ lines / regions
    def create_line_mask(self, lineart_pil, paint_by_numbers_size):
        """Mask of line pixels (dark pixels in the lineart), slightly dilated."""
        lineart_gray = lineart_pil.convert('L')
        if lineart_gray.size != paint_by_numbers_size:
            lineart_gray = lineart_gray.resize(paint_by_numbers_size, Image.Resampling.LANCZOS)
        line_mask = np.array(lineart_gray) < 128
        kernel = np.ones((5, 5), np.uint8)
        return cv2.dilate(line_mask.astype(np.uint8), kernel, iterations=1).astype(bool)

    @staticmethod
    def boundary_mask(color_map):
        """Pixels that touch a different color (used when no lineart is given)."""
        edges = np.zeros(color_map.shape, dtype=bool)
        diff_x = color_map[:, 1:] != color_map[:, :-1]
        diff_y = color_map[1:, :] != color_map[:-1, :]
        edges[:, 1:] |= diff_x
        edges[:, :-1] |= diff_x
        edges[1:, :] |= diff_y
        edges[:-1, :] |= diff_y
        return edges

    def iter_regions(self, color_map, line_mask):
        """Yield (color_index, labeled_regions) for each color - one label array at a time."""
        for color_num in np.unique(color_map):
            if color_num == 0:
                continue
            clean_mask = (color_map == color_num)
            clean_mask &= ~line_mask
            labeled, num_regions = ndimage.label(clean_mask, structure=_FOUR_CONNECTED)
            if num_regions > 0:
                yield int(color_num), labeled

    def find_regions(self, color_map, line_mask):
        """Find connected regions for each color"""
        return dict(self.iter_regions(color_map, line_mask))

    # ------------------------------------------------------------------ number placement
    @staticmethod
    def _pick_positions(dist, target_count, spacing):
        """Greedy pick of the most 'inside' points (distance-transform maxima), at least ``spacing`` apart."""
        dist = dist.copy()
        positions = []
        yy, xx = np.ogrid[:dist.shape[0], :dist.shape[1]]
        for _ in range(target_count):
            idx = int(np.argmax(dist))
            y, x = divmod(idx, dist.shape[1])
            radius = dist[y, x]
            if radius <= 0 or (positions and radius < 1.5):
                break
            positions.append((x, y, float(radius)))
            dist[(xx - x) ** 2 + (yy - y) ** 2 < spacing ** 2] = 0
        return positions

    def _fit_font(self, text, radius, font_size, min_font_size, auto_shrink, draw):
        size = font_size
        while True:
            font = load_font(size)
            box = draw.textbbox((0, 0), text, font=font)
            tw, th = box[2] - box[0], box[3] - box[1]
            if not auto_shrink or size <= min_font_size or (tw / 2) ** 2 + (th / 2) ** 2 <= radius ** 2:
                return font, box
            size = max(min_font_size, int(size * 0.85))

    def _draw_number(self, draw, text, cx, cy, radius, font_size, min_font_size, auto_shrink_font):
        font, box = self._fit_font(text, radius, font_size, min_font_size, auto_shrink_font, draw)
        draw.text((cx - (box[0] + box[2]) / 2, cy - (box[1] + box[3]) / 2), text, fill=(0, 0, 0), font=font)

    def place_numbers(self, regions_by_color, size, numbers_density, min_region_size, line_mask, font_size,
                      number_labels=None, auto_shrink_font=False, min_font_size=6, placed=None, numbers_img=None):
        """Draw a number in every region at its most interior point.

        ``regions_by_color`` maps (or yields) color index -> labeled region array.
        ``number_labels`` maps color index -> printed number (defaults to the color index).
        ``placed`` (optional list) collects the (x, y) of every number drawn.
        """
        if numbers_img is None:
            numbers_img = Image.new('RGB', size, (255, 255, 255))
        draw = ImageDraw.Draw(numbers_img)
        min_font_size = min(min_font_size, font_size)
        items = regions_by_color.items() if hasattr(regions_by_color, "items") else regions_by_color

        for color_num, labeled_regions in items:
            text = str(number_labels.get(color_num, color_num) if number_labels else color_num)
            for region_id, slc in enumerate(ndimage.find_objects(labeled_regions), start=1):
                if slc is None:
                    continue
                mask = labeled_regions[slc] == region_id
                area = int(mask.sum())
                if area < max(min_region_size, 1):
                    continue

                # distance to the region border; the maximum is the point furthest from every edge
                dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]

                target_count = 1 if numbers_density == 0 else max(1, int(area * numbers_density))
                spacing = max(20, int(np.sqrt(area / target_count)))
                for x, y, radius in self._pick_positions(dist, target_count, spacing):
                    cx, cy = x + slc[1].start, y + slc[0].start
                    self._draw_number(draw, text, cx, cy, radius, font_size, min_font_size, auto_shrink_font)
                    if placed is not None:
                        placed.append((cx, cy))

        return numbers_img

    def number_missing_regions(self, numbers_img, color_map, placed, min_region_size, number_labels, font_size,
                               auto_shrink_font=True, min_font_size=6):
        """Give a number to every color region big enough to paint that has none yet.

        Thin regions can vanish completely under the (dilated) line mask; they still need a number.
        Returns how many numbers were added.
        """
        facets, facet_colors, _ = label_facets(color_map)
        numbered = np.zeros(int(facets.max()) + 1, dtype=bool)
        if placed:
            xs, ys = np.array(placed, dtype=np.int64).T
            numbered[facets[ys, xs]] = True
        draw = ImageDraw.Draw(numbers_img)
        min_font_size = min(min_font_size, font_size)
        added = 0
        for facet_id, slc in enumerate(ndimage.find_objects(facets + 1)):
            if slc is None or numbered[facet_id] or facet_colors[facet_id] == 0:
                continue
            mask = facets[slc] == facet_id
            if int(mask.sum()) < max(min_region_size, 1):
                continue
            dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            y, x = divmod(int(np.argmax(dist)), dist.shape[1])
            text = str(number_labels.get(int(facet_colors[facet_id]), facet_colors[facet_id]))
            self._draw_number(draw, text, x + slc[1].start, y + slc[0].start, float(dist[y, x]),
                              font_size, min_font_size, auto_shrink_font)
            added += 1
        return added

    # ------------------------------------------------------------------ palette chart
    def create_color_palette_chart(self, colors, hex_stack=None, palette=None):
        """Printable color guide: number, swatch, hex code (and paint name if known)."""
        if palette is None:
            colors = np.asarray(colors, dtype=np.float32)
            hexes, names = [rgb_to_hex(c) for c in colors], [None] * len(colors)
            if hex_stack is not None and len(hex_stack.get('rgb_colors', [])) > 0:
                stack_rgb = np.asarray(hex_stack['rgb_colors'], dtype=np.float32)
                stack_hex = hex_stack.get('hex_colors') or [rgb_to_hex(c) for c in stack_rgb]
                stack_names = hex_stack.get('names') or [None] * len(stack_rgb)
                for i, j in enumerate(nearest_color_indices(colors, stack_rgb)):
                    if np.allclose(stack_rgb[j], colors[i], atol=1.0):
                        hexes[i], names[i] = stack_hex[j], stack_names[j]
            palette = {"numbers": list(range(1, len(colors) + 1)), "rgb_colors": colors,
                       "hex_colors": hexes, "names": names}

        entries = [
            {"number": n, "rgb": tuple(int(round(float(v))) for v in c), "hex": h, "name": name}
            for n, c, h, name in zip(palette["numbers"], palette["rgb_colors"], palette["hex_colors"], palette["names"])
        ]
        title = "Paint by Numbers Color Guide"
        return render_legend(entries, columns=4, swatch_size=60, font_size=16, title=title,
                             background=(245, 245, 245), border_width=0, padding=20)

    # ------------------------------------------------------------------ main
    def create_template(self, preprocessed_image, num_colors, font_size, min_region_size, numbers_density,
                        color_merge_threshold, lineart_image=None, hex_stack=None, numbering="brightness",
                        auto_shrink_font=True, min_font_size=6):
        """Main function"""
        paint_pil = self.tensor_to_pil(preprocessed_image).convert('RGB')

        palette = self.build_palette(paint_pil, num_colors, color_merge_threshold, hex_stack, numbering)
        color_map = self.create_color_map(paint_pil, palette["rgb_colors"])
        if lineart_image is not None:
            line_mask = self.create_line_mask(self.tensor_to_pil(lineart_image), paint_pil.size)
        else:
            line_mask = self.boundary_mask(color_map)

        number_labels = {i + 1: n for i, n in enumerate(palette["numbers"])}
        placed = []
        numbers_only = self.place_numbers(
            self.iter_regions(color_map, line_mask), paint_pil.size, numbers_density, min_region_size,
            line_mask, font_size, number_labels=number_labels,
            auto_shrink_font=auto_shrink_font, min_font_size=min_font_size, placed=placed,
        )
        self.number_missing_regions(numbers_only, color_map, placed, min_region_size, number_labels, font_size,
                                    auto_shrink_font, min_font_size)

        # Only list colors that actually got painted somewhere
        used = set(np.unique(color_map).tolist())
        keep = [i for i in range(len(palette["numbers"])) if (i + 1) in used]
        palette = {key: ([value[i] for i in keep] if isinstance(value, list) else value[keep])
                   for key, value in palette.items()}

        palette_chart = self.create_color_palette_chart(None, palette=palette)
        return self.pil_to_tensor(numbers_only), self.pil_to_tensor(palette_chart), palette
