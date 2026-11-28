import importlib
import pathlib
import sys

import numpy as np
import pytest

# Make `src/` importable so `paintingbycolors` resolves to the real package
# (the repo root also has an __init__.py that ComfyUI loads, which would shadow it).
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

# Tests import node modules by their bare names (e.g. `import calculate_numbers`).
for _name in ("calculate_numbers", "hex_stack", "paste_numbers_on_image", "preprocessor",
              "color_legend", "region_lineart", "utils", "color_science", "palette_algorithms", "regions",
              "advanced_preprocessor", "paint_mixer"):
    try:
        sys.modules.setdefault(_name, importlib.import_module(f"paintingbycolors.{_name}"))
    except ModuleNotFoundError:
        pass

from paintingbycolors.hex_stack import HexStackNode  # noqa: E402


@pytest.fixture
def hex_stack_node():
    """Create a HexStackNode instance for testing"""
    return HexStackNode()


@pytest.fixture
def sample_hex_colors():
    """Sample hex color string with mixed formats"""
    return """#FFFFFF
#F6D300
#f88a00
#E53935
ef5aa9
C2187E
#7E3F98
#ABC
#def
invalid_color
#GGGGGG
123456
#12345
#1234567
"""


@pytest.fixture
def valid_hex_colors():
    """Clean list of valid hex colors for expected results"""
    return [
        "#FFFFFF", "#F6D300", "#F88A00", "#E53935",
        "#EF5AA9", "#C2187E", "#7E3F98", "#AABBCC", "#DDEEFF", "#123456"
    ]


@pytest.fixture
def expected_rgb_colors():
    """Expected RGB values for the valid hex colors"""
    return np.array([
        [255, 255, 255],  # #FFFFFF
        [246, 211, 0],    # #F6D300
        [248, 138, 0],    # #F88A00
        [229, 57, 53],    # #E53935
        [239, 90, 169],   # #EF5AA9
        [194, 24, 126],   # #C2187E
        [126, 63, 152],   # #7E3F98
        [170, 187, 204],  # #ABC -> #AABBCC
        [221, 238, 255],  # #def -> #DDEEFF
        [18, 52, 86],     # 123456 (bare 6-digit code)
    ], dtype=np.float32)


@pytest.fixture
def empty_hex_string():
    """Empty or whitespace-only hex string"""
    return "\n\n   \n  \n"


@pytest.fixture
def single_hex_color():
    """Single valid hex color"""
    return "#FF0000"
