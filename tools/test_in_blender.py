"""Runs the Blender tests inside a real Blender:

    blender --background --python tools/test_in_blender.py

Tests the code in src. Needs scipy and pytest in that Blender, see CONTRIBUTING.md.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", str(ROOT / "tests" / "test_blender.py")]))
