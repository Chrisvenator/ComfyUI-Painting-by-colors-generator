from .advanced_preprocessor import AdvancedPaintByNumbersNode
from .calculate_numbers import ImprovedPaintByNumbersTemplateNode
from .color_legend import ColorLegendNode
from .hex_stack import HexStackNode
from .paint_mixer import PaintMixerNode
from .paste_numbers_on_image import NumbersOverlayNode, NumbersOverlayAdvancedNode
from .preprocessor import EnhancedPaintByNumbersNode
from .region_lineart import RegionLineartNode

NODE_CLASS_MAPPINGS = {
    "PaintByNumbersNode": EnhancedPaintByNumbersNode,
    "PaintByNumbersTemplateNode": ImprovedPaintByNumbersTemplateNode,
    "NumbersOverlayNode": NumbersOverlayNode,
    "NumbersOverlayAdvancedNode": NumbersOverlayAdvancedNode,
    "HexStackNode": HexStackNode,
    "PaintByNumbersColorLegendNode": ColorLegendNode,
    "PaintByNumbersRegionLineartNode": RegionLineartNode,
    "PaintByNumbersAdvancedNode": AdvancedPaintByNumbersNode,
    "PaintByNumbersPaintMixerNode": PaintMixerNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PaintByNumbersNode": "Paint by Numbers Preprocessor: K-Mean",
    "PaintByNumbersTemplateNode": "Paint by Numbers: Calculate numbers",
    "NumbersOverlayNode": "Paint by Numbers: overlay Numbers",
    "NumbersOverlayAdvancedNode": "Paint by Numbers: overlay Numbers (Advanced)",
    "HexStackNode": "Hex Color Stack",
    "PaintByNumbersColorLegendNode": "Paint by Numbers: Color Legend",
    "PaintByNumbersRegionLineartNode": "Paint by Numbers: Lineart from Regions",
    "PaintByNumbersAdvancedNode": "Paint by Numbers Preprocessor: Advanced (OKLab / SOM)",
    "PaintByNumbersPaintMixerNode": "Paint by Numbers: Paint Mixer",
}
