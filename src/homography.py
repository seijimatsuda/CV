"""Automatic homography calibration for football field analysis using line detection."""

import cv2
import numpy as np
import json
from typing import Tuple, List, Optional, Dict
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class AutomaticHomography:
    """Automatic homography calibration using field line detection and intersection points."""
    
    def __init__(self, field_width_m: float = 105.0, field_height_m: float = 68.0):
        """
        Initialize automatic homography calibration.
        
        Args:
            field_width_m: Field width in meters
            field_height_m: Field height in meters
        """
        self.field_width_m = field_width_m
        self.field_height_m = field_height_m
        
        # Field dimensions in pixels (will be calibrated)
        self.field_width_px = 1050
        self.field_height_px = 680
        
        # Source points (video coordinates) - detected automatically
        self.src_points = []
        
        # Destination points (field coordinates in pixels)
        self.dst_points = np.array([
            [0, 0], [self.field_width_px, 0], 
            [self.field_width_px, self.field_height_px], [0, self.field_height_px]
        ], dtype=np.float32)
        
        # Homography matrix
        self.H = None
        self.H_inv = None
        
        # Meters per pixel
        self.meters_per_pixel_x = field_width_m / self.field_width_px
        self.meters_per_pixel_y = field_height_m / self.field_height_px
        
        # Calibration state
        self.is_calibrated = False
        self.calibration_frame = None
        
        # Line detection parameters
        self.min_line_length = 50
        self.max_line_gap = 10
        self.line_threshold = 50
        
        # Intersection detection parameters
        self.intersection_threshold = 20  # pixels
        self.min_intersections = 4
        
        logger.info(f"AutomaticHomography initialized for {field_width_m}x{field_height_m}m field")
    
    def set_field_dimensions(self, width_m: float, height_m: float):
        """Set field dimensions in meters."""
        self.field_width_m = width_m
        self.field_height_m = height_m
        self.meters_per_pixel_x = width_m / self.field_width_px
        self.meters_per_pixel_y = height_m / self.field_height_px
        logger.info(f"Field dimensions set to {width_m}x{height_m}m")
    
    def detect_field_lines(self, frame: np.ndarray) -> List[np.ndarray]:
        """Detect field lines using Hough line detection."""
        if frame is None:
            return []
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
        
        # Line detection using Hough transform
        lines = cv2.HoughLinesP(
            edges, 
            rho=1, 
            theta=np.pi/180, 
            threshold=self.line_threshold,
            minLineLength=self.min_line_length, 
            maxLineGap=self.max_line_gap
        )
        
        if lines is None:
            return []
        
        return lines
    
    def find_line_intersections(self, lines: List[np.ndarray]) -> List[Tuple[int, int]]:
        """Find intersection points between detected lines."""
        if len(lines) < 2:
            return []
        
        intersections = []
        
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                # Get line endpoints
                x1, y1, x2, y2 = lines[i][0]
                x3, y3, x4, y4 = lines[j][0]
                
                # Calculate intersection
                intersection = self._line_intersection(
                    (x1, y1), (x2, y2), (x3, y3), (x4, y4)
                )
                
                if intersection is not None:
                    intersections.append(intersection)
        
        return intersections
    
    def _line_intersection(self, p1: Tuple[int, int], p2: Tuple[int, int], 
                          p3: Tuple[int, int], p4: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """Calculate intersection point of two lines."""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4
        
        # Line equations: (y2-y1)x + (x1-x2)y = (y2-y1)x1 + (x1-x2)y1
        #                 (y4-y3)x + (x3-x4)y = (y4-y3)x3 + (x3-x4)y3
        
        denom = (y2 - y1) * (x4 - x3) - (y4 - y3) * (x2 - x1)
        if abs(denom) < 1e-10:  # Lines are parallel
            return None
        
        # Calculate intersection point
        t = ((x1 - x3) * (y4 - y3) - (y1 - y3) * (x4 - x3)) / denom
        
        if 0 <= t <= 1:  # Intersection is on first line segment
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            return (x, y)
        
        return None
    
    def cluster_intersections(self, intersections: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Cluster nearby intersection points to get unique intersections."""
        if not intersections:
            return []
        
        # Convert to numpy array
        points = np.array(intersections)
        
        # Simple clustering: group points within threshold distance
        clustered = []
        used = set()
        
        for i, point in enumerate(points):
            if i in used:
                continue
            
            # Find nearby points
            nearby = [i]
            used.add(i)
            
            for j, other_point in enumerate(points):
                if j in used:
                    continue
                
                distance = np.sqrt(np.sum((point - other_point) ** 2))
                if distance < self.intersection_threshold:
                    nearby.append(j)
                    used.add(j)
            
            # Use centroid of cluster
            cluster_points = points[nearby]
            centroid = np.mean(cluster_points, axis=0).astype(int)
            clustered.append(tuple(centroid))
        
        return clustered
    
    def select_calibration_points(self, intersections: List[Tuple[int, int]]) -> bool:
        """Select 4 best intersection points for calibration."""
        if len(intersections) < self.min_intersections:
            return False
        
        # Sort intersections by distance from image center
        center_x, center_y = 640, 360  # Assuming 1280x720, will be updated
        if hasattr(self, 'frame_shape'):
            center_x, center_y = self.frame_shape[1] // 2, self.frame_shape[0] // 2
        
        # Sort by distance from center (prioritize central intersections)
        sorted_intersections = sorted(
            intersections, 
            key=lambda p: np.sqrt((p[0] - center_x)**2 + (p[1] - center_y)**2)
        )
        
        # Take the first 4 intersections (closest to center)
        self.src_points = sorted_intersections[:4]
        
        # Ensure we have exactly 4 points
        if len(self.src_points) == 4:
            logger.info(f"Selected 4 calibration points: {self.src_points}")
            return True
        
        return False
    
    def calibrate_from_frame(self, frame: np.ndarray) -> bool:
        """Attempt to calibrate homography from a single frame."""
        if frame is None:
            return False
        
        # Store frame shape
        self.frame_shape = frame.shape
        
        # Detect field lines
        lines = self.detect_field_lines(frame)
        if len(lines) < 4:
            logger.debug(f"Not enough lines detected: {len(lines)}")
            return False
        
        # Find line intersections
        intersections = self.find_line_intersections(lines)
        if len(intersections) < self.min_intersections:
            logger.debug(f"Not enough intersections found: {len(intersections)}")
            return False
        
        # Cluster intersections
        clustered_intersections = self.cluster_intersections(intersections)
        if len(clustered_intersections) < self.min_intersections:
            logger.debug(f"Not enough clustered intersections: {len(clustered_intersections)}")
            return False
        
        # Select calibration points
        if self.select_calibration_points(clustered_intersections):
            # Compute homography
            return self._compute_homography()
        
        return False
    
    def _compute_homography(self) -> bool:
        """Compute homography matrix from source and destination points."""
        if len(self.src_points) != 4:
            return False
        
        try:
            # Convert to numpy arrays
            src_pts = np.array(self.src_points, dtype=np.float32)
            dst_pts = self.dst_points
            
            # Compute homography
            self.H = cv2.findHomography(src_pts, dst_pts)[0]
            self.H_inv = cv2.findHomography(dst_pts, src_pts)[0]
            
            if self.H is not None and self.H_inv is not None:
                self.is_calibrated = True
                self.calibration_frame = len(self.src_points)
                logger.info("Homography calibration successful!")
                return True
            
        except Exception as e:
            logger.error(f"Failed to compute homography: {e}")
        
        return False
    
    def get_field_coordinates(self, x: int, y: int) -> Optional[Tuple[float, float]]:
        """Convert video coordinates to field coordinates in meters."""
        if not self.is_calibrated or self.H is None:
            return None
        
        try:
            # Convert to homogeneous coordinates and reshape for perspectiveTransform: (N, 1, 2)
            point = np.array([[x, y]], dtype=np.float32).reshape(1, 1, 2)
            
            # Transform to field coordinates
            field_point = cv2.perspectiveTransform(point, self.H)
            
            # Convert to meters
            x_m = field_point[0][0] * self.meters_per_pixel_x
            y_m = field_point[0][1] * self.meters_per_pixel_y
            
            return (x_m, y_m)
            
        except Exception as e:
            logger.error(f"Failed to convert coordinates: {e}")
            return None
    
    def get_video_coordinates(self, x_m: float, y_m: float) -> Optional[Tuple[int, int]]:
        """Convert field coordinates in meters to video coordinates."""
        if not self.is_calibrated or self.H_inv is None:
            return None
        
        try:
            # Convert meters to pixels
            x_px = x_m / self.meters_per_pixel_x
            y_px = y_m / self.meters_per_pixel_y
            
            # Convert to homogeneous coordinates and reshape for perspectiveTransform: (N, 1, 2)
            field_point = np.array([[x_px, y_px]], dtype=np.float32).reshape(1, 1, 2)
            
            # Transform to video coordinates
            video_point = cv2.perspectiveTransform(field_point, self.H_inv)
            
            return (int(video_point[0][0]), int(video_point[0][1]))
            
        except Exception as e:
            logger.error(f"Failed to convert field coordinates: {e}")
            return None
    
    def save_calibration(self, filepath: str) -> bool:
        """Save calibration to file."""
        if not self.is_calibrated:
            return False
        
        try:
            # Convert numpy types to Python native types for JSON serialization
            calibration_data = {
                'field_width_m': float(self.field_width_m),
                'field_height_m': float(self.field_height_m),
                'field_width_px': int(self.field_width_px),
                'field_height_px': int(self.field_height_px),
                'src_points': [(int(x), int(y)) for x, y in self.src_points],
                'dst_points': self.dst_points.tolist(),
                'homography_matrix': self.H.tolist() if self.H is not None else None,
                'inverse_homography': self.H_inv.tolist() if self.H_inv is not None else None,
                'calibration_frame': int(self.calibration_frame) if self.calibration_frame is not None else None,
                'meters_per_pixel_x': float(self.meters_per_pixel_x),
                'meters_per_pixel_y': float(self.meters_per_pixel_y)
            }
            
            with open(filepath, 'w') as f:
                json.dump(calibration_data, f, indent=2)
            
            logger.info(f"Calibration saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save calibration: {e}")
            return False
    
    def load_calibration(self, filepath: str) -> bool:
        """Load calibration from file."""
        try:
            with open(filepath, 'r') as f:
                calibration_data = json.load(f)
            
            self.field_width_m = calibration_data['field_width_m']
            self.field_height_m = calibration_data['field_height_m']
            self.field_width_px = calibration_data['field_width_px']
            self.field_height_px = calibration_data['field_height_px']
            self.src_points = calibration_data['src_points']
            self.dst_points = np.array(calibration_data['dst_points'], dtype=np.float32)
            self.H = np.array(calibration_data['homography_matrix']) if calibration_data['homography_matrix'] else None
            self.H_inv = np.array(calibration_data['inverse_homography']) if calibration_data['inverse_homography'] else None
            self.calibration_frame = calibration_data['calibration_frame']
            self.meters_per_pixel_x = calibration_data['meters_per_pixel_x']
            self.meters_per_pixel_y = calibration_data['meters_per_pixel_y']
            self.is_calibrated = True
            
            logger.info(f"Calibration loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load calibration: {e}")
            return False
    
    def get_calibration_status(self) -> Dict:
        """Get current calibration status."""
        return {
            'is_calibrated': self.is_calibrated,
            'calibration_frame': self.calibration_frame,
            'field_dimensions_m': (self.field_width_m, self.field_height_m),
            'intersections_detected': len(self.src_points),
            'homography_matrix': self.H is not None,
            'inverse_homography': self.H_inv is not None
        }


# Backward compatibility
Homography = AutomaticHomography



