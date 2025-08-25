"""
Football Analysis Package

A comprehensive toolkit for analyzing football videos using computer vision
and machine learning techniques.
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Core modules - import only what's working
try:
    from . import io_utils
    from . import yolo_infer
    from . import tracker
    from . import pipeline
    __all__ = ["io_utils", "yolo_infer", "tracker", "pipeline"]
except ImportError as e:
    print(f"Warning: Some modules failed to import: {e}")
    __all__ = []
