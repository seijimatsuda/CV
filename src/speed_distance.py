"""Speed and distance estimation for football video analysis with motion compensation."""

import cv2
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
import logging
from collections import defaultdict, deque
import time
from dataclasses import dataclass
from io_utils import save_tracking_to_csv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MotionVector:
    """Represents a motion vector with confidence."""
    dx: float
    dy: float
    confidence: float
    timestamp: float


@dataclass
class TrackPoint:
    """Represents a track point in field coordinates."""
    frame: int
    track_id: int
    team_id: Optional[int]
    x_m: float
    y_m: float
    timestamp: float


@dataclass
class SpeedMetrics:
    """Represents speed and distance metrics for a track."""
    frame: int
    track_id: int
    team_id: Optional[int]
    x_m: float
    y_m: float
    speed_mps: float
    distance_m: float
    delta_m: float
    acceleration_mps2: float


class MotionCompensator:
    """Camera motion compensation using optical flow analysis."""
    
    def __init__(self, max_features: int = 200, feature_quality: float = 0.01, 
                 min_distance: int = 10, window_size: int = 15, 
                 max_level: int = 2, criteria_eps: float = 1e-4,
                 max_iterations: int = 30, alpha: float = 0.1):
        """
        Initialize motion compensator.
        
        Args:
            max_features: Maximum number of features to track
            feature_quality: Minimum quality for feature detection
            min_distance: Minimum distance between features
            window_size: Window size for optical flow
            max_level: Maximum pyramid level for optical flow
            criteria_eps: Epsilon for termination criteria
            max_iterations: Maximum iterations for optical flow
            alpha: Exponential moving average factor (0-1)
        """
        self.max_features = max_features
        self.feature_quality = feature_quality
        self.min_distance = min_distance
        self.window_size = window_size
        self.max_level = max_level
        self.criteria_eps = criteria_eps
        self.max_iterations = max_iterations
        self.alpha = alpha
        
        # Previous frame and features
        self.prev_gray = None
        self.prev_features = None
        
        # Motion history for stabilization
        self.motion_history = deque(maxlen=30)
        self.stable_dx = 0.0
        self.stable_dy = 0.0
        
        # Termination criteria for optical flow
        self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 
                        max_iterations, criteria_eps)
        
        logger.info(f"MotionCompensator initialized with {max_features} max features")
    
    def detect_features(self, gray_frame: np.ndarray) -> np.ndarray:
        """Detect good features to track in the frame."""
        if gray_frame is None:
            return np.array([])
        
        try:
            # Ensure frame is valid
            if gray_frame.size == 0:
                return np.array([])
            
            # Detect good features to track
            features = cv2.goodFeaturesToTrack(
                gray_frame,
                maxCorners=self.max_features,
                qualityLevel=self.feature_quality,
                minDistance=self.min_distance,
                blockSize=3,
                useHarrisDetector=False
            )
            
            if features is not None and features.size > 0:
                # Ensure features are in correct format
                if len(features.shape) == 3:
                    features = features.reshape(-1, 2)
                elif len(features.shape) == 1:
                    features = features.reshape(-1, 2)
                
                # Validate feature points
                if features.shape[1] != 2:
                    logger.warning(f"Invalid feature shape: {features.shape}")
                    return np.array([])
                
                return features
            else:
                return np.array([])
                
        except Exception as e:
            logger.warning(f"Feature detection failed: {e}")
            return np.array([])
    
    def compute_optical_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray,
                            prev_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute optical flow between two frames.
        
        Args:
            prev_gray: Previous grayscale frame
            curr_gray: Current grayscale frame
            prev_features: Previous feature points
            
        Returns:
            Tuple of (next_features, status, error)
        """
        if prev_features is None or prev_features.size == 0:
            return np.array([]), np.array([]), np.array([])
        
        try:
            # Ensure features are in correct format
            if len(prev_features.shape) == 1:
                prev_features = prev_features.reshape(-1, 2)
            
            # Validate feature points
            if prev_features.shape[1] != 2:
                logger.warning(f"Invalid feature shape: {prev_features.shape}")
                return np.array([]), np.array([]), np.array([])
            
            # Additional validation: ensure features are finite and within image bounds
            if not np.all(np.isfinite(prev_features)):
                logger.warning("Non-finite features detected")
                return np.array([]), np.array([]), np.array([])
            
            # Ensure features are not empty
            if prev_features.size == 0:
                logger.warning("Empty features array")
                return np.array([]), np.array([]), np.array([])
            
            # Compute optical flow
            next_features, status, error = cv2.calcOpticalFlowPyrLK(
                prev_gray, curr_gray, prev_features, None,
                winSize=(self.window_size, self.window_size),
                maxLevel=self.max_level,
                criteria=self.criteria,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW
            )
            
            return next_features, status, error
            
        except Exception as e:
            # Only log the first few warnings to avoid spam
            if hasattr(self, '_warning_count'):
                self._warning_count += 1
            else:
                self._warning_count = 1
            
            if self._warning_count <= 5:  # Only show first 5 warnings
                logger.warning(f"Optical flow computation failed: {e}")
            return np.array([]), np.array([]), np.array([])
    
    def estimate_camera_motion(self, curr_gray: np.ndarray) -> Tuple[float, float, float]:
        """
        Estimate camera motion from current frame.
        
        Args:
            curr_gray: Current grayscale frame
            
        Returns:
            Tuple of (dx, dy, confidence)
        """
        try:
            if self.prev_gray is None or self.prev_features is None:
                # First frame, initialize
                self.prev_gray = curr_gray.copy()
                self.prev_features = self.detect_features(curr_gray)
                return 0.0, 0.0, 0.0
            
            # Detect features in current frame
            curr_features = self.detect_features(curr_gray)
            
            if curr_features.size == 0 or self.prev_features.size == 0:
                # No features detected, return previous motion
                return self.stable_dx, self.stable_dy, 0.5
            
            # Ensure features are in correct format
            if len(curr_features.shape) == 1:
                curr_features = curr_features.reshape(-1, 2)
            if len(self.prev_features.shape) == 1:
                self.prev_features = self.prev_features.reshape(-1, 2)
            
            # Validate feature shapes
            if curr_features.shape[1] != 2 or self.prev_features.shape[1] != 2:
                logger.warning(f"Invalid feature shapes: prev={self.prev_features.shape}, curr={curr_features.shape}")
                return self.stable_dx, self.stable_dy, 0.5
            
            # Additional validation: ensure features are finite
            if not np.all(np.isfinite(curr_features)) or not np.all(np.isfinite(self.prev_features)):
                logger.warning("Non-finite features detected in motion estimation")
                return self.stable_dx, self.stable_dy, 0.5
            
            # Compute optical flow
            next_features, status, error = self.compute_optical_flow(
                self.prev_gray, curr_gray, self.prev_features
            )
            
            if next_features.size == 0:
                return self.stable_dx, self.stable_dy, 0.5
            
            # Filter valid correspondences
            valid_prev = self.prev_features[status.ravel() == 1]
            valid_next = next_features[status.ravel() == 1]
            
            if valid_prev.size == 0 or valid_next.size == 0:
                return self.stable_dx, self.stable_dy, 0.5
            
            # Ensure we have enough valid features
            if len(valid_prev) < 3:
                return self.stable_dx, self.stable_dy, 0.5
            
            # Compute motion vectors
            motion_vectors = valid_next - valid_prev
            
            # Robust estimation using median
            dx = np.median(motion_vectors[:, 0])
            dy = np.median(motion_vectors[:, 1])
            
            # Update stable motion using exponential moving average
            self.stable_dx = self.alpha * dx + (1 - self.alpha) * self.stable_dx
            self.stable_dy = self.alpha * dy + (1 - self.alpha) * self.stable_dy
            
            # Store motion history
            self.motion_history.append((dx, dy))
            
            # Update previous frame and features
            self.prev_gray = curr_gray.copy()
            self.prev_features = curr_features
            
            # Return stable motion with confidence
            confidence = min(1.0, len(valid_prev) / 50.0)  # Normalize confidence
            return self.stable_dx, self.stable_dy, confidence
            
        except Exception as e:
            logger.warning(f"Motion estimation failed: {e}")
            return self.stable_dx, self.stable_dy, 0.1  # Low confidence on error
    
    def get_motion_stats(self) -> Dict:
        """Get motion compensation statistics."""
        if not self.motion_history:
            return {
                'total_frames': 0,
                'avg_dx': 0.0,
                'avg_dy': 0.0,
                'avg_confidence': 0.0,
                'motion_magnitude': 0.0
            }
        
        dx_values = [mv.dx for mv in self.motion_history]
        dy_values = [mv.dy for mv in self.motion_history]
        confidences = [mv.confidence for mv in self.motion_history]
        
        avg_dx = np.mean(dx_values)
        avg_dy = np.mean(dy_values)
        avg_confidence = np.mean(confidences)
        motion_magnitude = np.sqrt(avg_dx**2 + avg_dy**2)
        
        return {
            'total_frames': len(self.motion_history),
            'avg_dx': avg_dx,
            'avg_dy': avg_dy,
            'avg_confidence': avg_confidence,
            'motion_magnitude': motion_magnitude,
            'stable_dx': self.stable_dx,
            'stable_dy': self.stable_dy
        }
    
    def reset(self):
        """Reset motion compensator state."""
        self.prev_gray = None
        self.prev_features = None
        self.motion_history.clear()
        self.stable_dx = 0.0
        self.stable_dy = 0.0
        logger.info("MotionCompensator reset")


class SpeedDistanceEstimator:
    """Estimates player speed and distance using field coordinates and motion compensation."""
    
    def __init__(self, fps: float = 30.0, history_length: int = 60, 
                 min_speed_threshold: float = 0.1, max_speed_threshold: float = 20.0):
        """
        Initialize speed and distance estimator.
        
        Args:
            fps: Frames per second of the video
            history_length: Number of frames to keep in history
            min_speed_threshold: Minimum speed threshold in m/s
            max_speed_threshold: Maximum speed threshold in m/s
        """
        self.fps = fps
        self.history_length = history_length
        self.min_speed_threshold = min_speed_threshold
        self.max_speed_threshold = max_speed_threshold
        
        # Track history: track_id -> deque of TrackPoint
        self.track_history = defaultdict(lambda: deque(maxlen=history_length))
        
        # Speed and distance history: track_id -> deque of SpeedMetrics
        self.speed_history = defaultdict(lambda: deque(maxlen=history_length))
        
        # Frame counter
        self.frame_count = 0
        
        logger.info(f"SpeedDistanceEstimator initialized with {fps} FPS")
    
    def update_track(self, frame: int, track_id: int, team_id: Optional[int],
                    x_m: float, y_m: float, timestamp: Optional[float] = None) -> None:
        """
        Update track with new field coordinates.
        
        Args:
            frame: Current frame number
            track_id: Track identifier
            team_id: Team identifier (if available)
            x_m: X coordinate in meters
            y_m: Y coordinate in meters
            timestamp: Optional timestamp
        """
        if timestamp is None:
            timestamp = time.time()
        
        # Create track point
        track_point = TrackPoint(
            frame=frame,
            track_id=track_id,
            team_id=team_id,
            x_m=x_m,
            y_m=y_m,
            timestamp=timestamp
        )
        
        # Add to history
        self.track_history[track_id].append(track_point)
        
        # Update frame counter
        self.frame_count = max(self.frame_count, frame)
    
    def compute_speed_and_distance(self, track_id: int) -> Optional[SpeedMetrics]:
        """
        Compute speed and distance for a specific track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            SpeedMetrics object or None if insufficient data
        """
        if track_id not in self.track_history:
            return None
        
        track_points = self.track_history[track_id]
        if len(track_points) < 2:
            return None
        
        # Get current and previous points
        current = track_points[-1]
        previous = track_points[-2]
        
        # Compute delta in meters
        delta_x = current.x_m - previous.x_m
        delta_y = current.y_m - previous.y_m
        delta_m = np.sqrt(delta_x**2 + delta_y**2)
        
        # Compute time delta
        time_delta = (current.timestamp - previous.timestamp) if previous.timestamp > 0 else (1.0 / self.fps)
        
        # Compute speed in m/s
        speed_mps = delta_m / time_delta if time_delta > 0 else 0.0
        
        # Apply speed thresholds
        if speed_mps < self.min_speed_threshold:
            speed_mps = 0.0
        elif speed_mps > self.max_speed_threshold:
            speed_mps = self.max_speed_threshold
        
        # Compute accumulated distance
        total_distance = 0.0
        if len(track_points) > 1:
            for i in range(1, len(track_points)):
                p1 = track_points[i-1]
                p2 = track_points[i]
                segment_distance = np.sqrt((p2.x_m - p1.x_m)**2 + (p2.y_m - p1.y_m)**2)
                total_distance += segment_distance
        
        # Compute acceleration
        acceleration = 0.0
        if len(track_points) >= 3:
            prev_speed = 0.0
            if track_id in self.speed_history and self.speed_history[track_id]:
                prev_speed = self.speed_history[track_id][-1].speed_mps
            
            time_delta_acc = time_delta
            if time_delta_acc > 0:
                acceleration = (speed_mps - prev_speed) / time_delta_acc
        
        # Create speed metrics
        speed_metrics = SpeedMetrics(
            frame=current.frame,
            track_id=track_id,
            team_id=current.team_id,
            x_m=current.x_m,
            y_m=current.y_m,
            speed_mps=speed_mps,
            distance_m=total_distance,
            delta_m=delta_m,
            acceleration_mps2=acceleration
        )
        
        # Store in history
        self.speed_history[track_id].append(speed_metrics)
        
        return speed_metrics
    
    def get_all_speed_metrics(self, frame: int) -> List[SpeedMetrics]:
        """
        Get speed metrics for all active tracks in a frame.
        
        Args:
            frame: Frame number
            
        Returns:
            List of SpeedMetrics for all tracks
        """
        all_metrics = []
        
        for track_id in self.track_history:
            if track_id in self.speed_history and self.speed_history[track_id]:
                # Get the most recent metrics for this track
                latest_metrics = self.speed_history[track_id][-1]
                if latest_metrics.frame == frame:
                    all_metrics.append(latest_metrics)
        
        return all_metrics
    
    def get_track_speed_history(self, track_id: int) -> List[SpeedMetrics]:
        """
        Get complete speed history for a specific track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            List of SpeedMetrics for the track
        """
        if track_id in self.speed_history:
            return list(self.speed_history[track_id])
        return []
    
    def get_speed_statistics(self) -> Dict:
        """Get overall speed and distance statistics."""
        all_speeds = []
        all_distances = []
        
        for track_id in self.speed_history:
            for metrics in self.speed_history[track_id]:
                all_speeds.append(metrics.speed_mps)
                all_distances.append(metrics.distance_m)
        
        if not all_speeds:
            return {
                'total_tracks': 0,
                'avg_speed': 0.0,
                'max_speed': 0.0,
                'total_distance': 0.0,
                'avg_distance': 0.0
            }
        
        return {
            'total_tracks': len(self.speed_history),
            'avg_speed': np.mean(all_speeds),
            'max_speed': np.max(all_speeds),
            'min_speed': np.min(all_speeds),
            'speed_std': np.std(all_speeds),
            'total_distance': np.sum(all_distances),
            'avg_distance': np.mean(all_distances)
        }
    
    def export_to_dataframe(self, frame: int) -> pd.DataFrame:
        """
        Export speed metrics for a frame to a pandas DataFrame.
        
        Args:
            frame: Frame number
            
        Returns:
            DataFrame with speed metrics
        """
        metrics = self.get_all_speed_metrics(frame)
        
        if not metrics:
            return pd.DataFrame()
        
        data = []
        for metric in metrics:
            data.append({
                'frame': metric.frame,
                'id': metric.track_id,
                'team_id': metric.team_id,
                'X_m': metric.x_m,
                'Y_m': metric.y_m,
                'speed_mps': metric.speed_mps,
                'distance_m': metric.distance_m,
                'delta_m': metric.delta_m,
                'acceleration_mps2': metric.acceleration_mps2
            })
        
        return pd.DataFrame(data)
    
    def reset(self):
        """Reset all tracking and speed data."""
        self.track_history.clear()
        self.speed_history.clear()
        self.frame_count = 0
        logger.info("SpeedDistanceEstimator reset")


class SpeedDistanceAnalyzer:
    """Main class that combines motion compensation and speed/distance estimation."""
    
    def __init__(self, fps: float = 30.0, motion_compensation: bool = True):
        """
        Initialize the speed and distance analyzer.
        
        Args:
            fps: Frames per second of the video
            motion_compensation: Whether to enable motion compensation
        """
        self.fps = fps
        self.motion_compensation = motion_compensation
        
        # Initialize components
        if motion_compensation:
            self.motion_compensator = MotionCompensator()
        else:
            self.motion_compensator = None
        
        self.speed_estimator = SpeedDistanceEstimator(fps=fps)
        
        # Processing statistics
        self.total_frames_processed = 0
        self.processing_times = []
        
        logger.info(f"SpeedDistanceAnalyzer initialized with {fps} FPS, motion compensation: {motion_compensation}")
    
    def process_frame(self, frame: np.ndarray, frame_number: int,
                     tracking_data: List[Dict], homography_matrix: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[Dict]]:
        """
        Process a frame to compute speed and distance metrics.
        
        Args:
            frame: Input frame
            frame_number: Current frame number
            tracking_data: List of tracking detections
            homography_matrix: Homography matrix for field coordinate conversion
            
        Returns:
            Tuple of (annotated_frame, speed_metrics_list)
        """
        start_time = time.time()
        
        # Convert frame to grayscale for motion compensation
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Motion compensation
        if self.motion_compensator:
            dx, dy, confidence = self.motion_compensator.estimate_camera_motion(gray_frame)
            logger.debug(f"Frame {frame_number}: Camera motion dx={dx:.2f}, dy={dy:.2f}, confidence={confidence:.2f}")
        
        # Process tracking data
        speed_metrics_list = []
        annotated_frame = frame.copy()
        
        logger.debug(f"Processing {len(tracking_data)} tracks for speed analysis")
        
        for track in tracking_data:
            track_id = track.get('id')
            team_id = track.get('team_id')
            x1, y1, x2, y2 = track['x1'], track['y1'], track['x2'], track['y2']
            
            if track_id is None:
                continue
            
            # Only process person tracks (not balls) for speed analysis
            if track.get('cls_name') != 'person':
                continue
            
            # Convert to field coordinates if homography available
            if homography_matrix is not None:
                try:
                    # Validate homography matrix
                    if homography_matrix.shape != (3, 3):
                        logger.warning(f"Invalid homography matrix shape: {homography_matrix.shape}")
                        continue
                    
                    # Use center of bounding box
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    
                    # Apply homography transformation
                    point = np.array([[center_x, center_y]], dtype=np.float32)
                    
                    # Ensure point is in correct format for perspectiveTransform: (N, 1, 2)
                    if point.shape != (1, 1, 2):
                        point = point.reshape(1, 1, 2)
                    
                    logger.debug(f"Transforming point {point} with homography matrix shape {homography_matrix.shape}")
                    
                    # Apply transformation
                    transformed = cv2.perspectiveTransform(point, homography_matrix)
                    
                    logger.debug(f"Transformation result shape: {transformed.shape}, content: {transformed}")
                    
                    # Safely extract transformed coordinates
                    if transformed.shape[0] > 0 and transformed.shape[1] > 0:
                        x_px = transformed[0][0]
                        y_px = transformed[0][1]
                        
                        # Convert to meters (assuming 105x68 meter field)
                        field_width_m = 105.0
                        field_height_m = 68.0
                        field_width_px = 1050  # Default field width in pixels
                        field_height_px = 680   # Default field height in pixels
                        
                        x_m = (x_px / field_width_px) * field_width_m
                        y_m = (y_px / field_height_px) * field_height_m
                        
                        logger.debug(f"Field coordinates: ({x_m:.2f}, {y_m:.2f}) meters")
                        
                        # Update track with field coordinates (team_id can be None)
                        self.speed_estimator.update_track(frame_number, track_id, team_id, x_m, y_m)
                        
                        # Compute speed and distance
                        speed_metrics = self.speed_estimator.compute_speed_and_distance(track_id)
                        
                        if speed_metrics:
                            speed_metrics_list.append(speed_metrics)
                            logger.debug(f"Generated speed metrics for track {track_id}: {speed_metrics.speed_mps:.2f} m/s")
                            
                            # Draw speed information on frame
                            speed_text = f"{speed_metrics.speed_mps:.1f} m/s"
                            distance_text = f"{speed_metrics.distance_m:.1f} m"
                            
                            # Position text above player
                            text_x = int(x1)
                            text_y = int(y1) - 10
                            
                            # Background for text
                            cv2.rectangle(annotated_frame, 
                                         (text_x - 5, text_y - 40),
                                         (text_x + 80, text_y + 5), (0, 0, 0), -1)
                            
                            # Speed text
                            cv2.putText(annotated_frame, speed_text, (text_x, text_y - 20),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                            
                            # Distance text
                            cv2.putText(annotated_frame, distance_text, (text_x, text_y),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        else:
                            logger.debug(f"No speed metrics generated for track {track_id} (insufficient data)")
                except Exception as e:
                    # Only log the first few warnings to avoid spam
                    if frame_number < 10:  # Only show warnings for first 10 frames
                        logger.warning(f"Failed to transform coordinates for track {track_id}: {e}")
                        logger.warning(f"Point: ({center_x}, {center_y}), Homography shape: {homography_matrix.shape}")
                    continue
            else:
                logger.debug(f"No homography matrix available for speed analysis on frame {frame_number}")
        
        logger.debug(f"Generated {len(speed_metrics_list)} speed metrics for frame {frame_number}")
        
        # Update statistics
        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        self.total_frames_processed += 1
        
        return annotated_frame, speed_metrics_list
    
    def get_analysis_statistics(self) -> Dict:
        """Get comprehensive analysis statistics."""
        stats = {
            'total_frames_processed': self.total_frames_processed,
            'avg_processing_time': np.mean(self.processing_times) if self.processing_times else 0,
            'fps': self.fps,
            'motion_compensation_enabled': self.motion_compensation is not None
        }
        
        # Add motion compensation stats
        if self.motion_compensator:
            stats.update(self.motion_compensator.get_motion_stats())
        
        # Add speed and distance stats
        stats.update(self.speed_estimator.get_speed_statistics())
        
        return stats
    
    def export_frame_metrics(self, frame: int) -> pd.DataFrame:
        """
        Export speed metrics for a specific frame.
        
        Args:
            frame: Frame number
            
        Returns:
            DataFrame with frame metrics
        """
        return self.speed_estimator.export_to_dataframe(frame)
    
    def reset(self):
        """Reset all analysis data."""
        if self.motion_compensator:
            self.motion_compensator.reset()
        self.speed_estimator.reset()
        self.total_frames_processed = 0
        self.processing_times.clear()
        logger.info("SpeedDistanceAnalyzer reset")
