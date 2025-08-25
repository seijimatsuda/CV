"""
Smoke test for video processing functionality.

This test verifies that the basic video processing components
can be imported and initialized without errors.
"""

import unittest
import sys
import tempfile
import numpy as np
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

class TestVideoProcessingImports(unittest.TestCase):
    """Test that video processing modules can be imported."""
    
    def test_import_config(self):
        """Test config module import."""
        try:
            from config import get_config, OUTPUTS_DIR
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import config module: {e}")
    
    def test_import_io_utils(self):
        """Test I/O utilities module import."""
        try:
            from io_utils import VideoHandler, VideoWriter
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import io_utils module: {e}")
    
    def test_import_yolo_infer(self):
        """Test YOLO inference module import."""
        try:
            from yolo_infer import YOLODetector
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import yolo_infer module: {e}")
    
    def test_import_tracker(self):
        """Test tracking module import."""
        try:
            from tracker import ByteTracker, Track
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import tracker module: {e}")
    
    def test_import_team_colors(self):
        """Test team colors module import."""
        try:
            from team_colors import TeamColorAnalyzer
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import team_colors module: {e}")
    
    def test_import_ball_assign(self):
        """Test ball assignment module import."""
        try:
            from ball_assign import BallPossessionAnalyzer
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import ball_assign module: {e}")
    
    def test_import_homography(self):
        """Test homography module import."""
        try:
            from homography import HomographyCalibrator
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import homography module: {e}")
    
    def test_import_speed_distance(self):
        """Test speed and distance module import."""
        try:
            from speed_distance import SpeedDistanceAnalyzer
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import speed_distance module: {e}")
    
    def test_import_pipeline(self):
        """Test pipeline module import."""
        try:
            from pipeline import FootballAnalysisPipeline
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Failed to import pipeline module: {e}")

class TestBasicFunctionality(unittest.TestCase):
    """Test basic functionality of core components."""
    
    def test_config_get_config(self):
        """Test config.get_config() function."""
        from config import get_config
        
        config = get_config()
        self.assertIsInstance(config, dict)
        self.assertIn('project_root', config)
        self.assertIn('outputs_dir', config)
    
    def test_track_creation(self):
        """Test Track object creation."""
        from tracker import Track
        
        # Create a mock detection
        detection = {
            'class_id': 0,
            'class_name': 'person',
            'bbox_x': 100,
            'bbox_y': 200,
            'bbox_w': 50,
            'bbox_h': 100,
            'confidence': 0.9,
            'center_x': 125,
            'center_y': 250
        }
        
        track = Track(1, detection, 0)
        
        self.assertEqual(track.track_id, 1)
        self.assertEqual(track.class_name, 'person')
        self.assertEqual(track.center, (125, 250))
        self.assertTrue(track.is_active())
    
    def test_homography_calibrator_creation(self):
        """Test HomographyCalibrator creation."""
        from homography import HomographyCalibrator
        
        calibrator = HomographyCalibrator(pitch_width_m=105.0, pitch_height_m=68.0)
        
        self.assertEqual(calibrator.pitch_width_m, 105.0)
        self.assertEqual(calibrator.pitch_height_m, 68.0)
        self.assertFalse(calibrator.calibration_complete)
        self.assertEqual(len(calibrator.source_points), 0)
    
    def test_speed_analyzer_creation(self):
        """Test SpeedDistanceAnalyzer creation."""
        from speed_distance import SpeedDistanceAnalyzer
        
        analyzer = SpeedDistanceAnalyzer(smoothing_window=5)
        
        self.assertEqual(analyzer.smoothing_window, 5)
        self.assertEqual(analyzer.frame_rate, 30.0)
        self.assertEqual(len(analyzer.player_trajectories), 0)
    
    def test_team_color_analyzer_creation(self):
        """Test TeamColorAnalyzer creation."""
        from team_colors import TeamColorAnalyzer
        
        analyzer = TeamColorAnalyzer(n_clusters=2, min_samples=10)
        
        self.assertEqual(analyzer.n_clusters, 2)
        self.assertEqual(analyzer.min_samples, 10)
        self.assertEqual(len(analyzer.team_colors), 0)
    
    def test_ball_possession_analyzer_creation(self):
        """Test BallPossessionAnalyzer creation."""
        from ball_assign import BallPossessionAnalyzer
        
        analyzer = BallPossessionAnalyzer(possession_threshold=50.0)
        
        self.assertEqual(analyzer.possession_threshold, 50.0)
        self.assertEqual(len(analyzer.ball_history), 0)
        self.assertEqual(len(analyzer.possession_history), 0)

class TestPipelineInitialization(unittest.TestCase):
    """Test pipeline initialization."""
    
    def test_pipeline_creation(self):
        """Test FootballAnalysisPipeline creation."""
        from pipeline import FootballAnalysisPipeline
        from config import get_config
        
        config = get_config()
        pipeline = FootballAnalysisPipeline(config)
        
        self.assertIsNotNone(pipeline.config)
        self.assertFalse(pipeline.enable_tracking)
        self.assertFalse(pipeline.enable_team_colors)
        self.assertFalse(pipeline.enable_ball_detection)
        self.assertFalse(pipeline.enable_homography)
        self.assertFalse(pipeline.enable_speed_analysis)

if __name__ == "__main__":
    # Run tests
    unittest.main(verbosity=2)
