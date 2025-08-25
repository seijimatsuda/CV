"""Video I/O utilities and data export functions for football analysis."""

import cv2
import numpy as np
import pandas as pd
import json
import os
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoReader:
    """Enhanced video reader with progress tracking and error handling."""
    
    def __init__(self, video_path: str):
        """
        Initialize video reader.
        
        Args:
            video_path: Path to video file
        """
        self.video_path = video_path
        self.cap = None
        self.fps = 0
        self.width = 0
        self.height = 0
        self.frame_count = 0
        self.current_frame = 0
        
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        self._open_video()
    
    def _open_video(self):
        """Open video file and extract properties."""
        self.cap = cv2.VideoCapture(self.video_path)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {self.video_path}")
        
        # Extract video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Validate properties
        if self.fps <= 0 or self.width <= 0 or self.height <= 0:
            raise RuntimeError(f"Invalid video properties: FPS={self.fps}, Size={self.width}x{self.height}")
        
        logger.info(f"Video opened: {self.width}x{self.height}, {self.fps:.2f} FPS, {self.frame_count} frames")
    
    def read_frame(self) -> Optional[np.ndarray]:
        """
        Read next frame from video.
        
        Returns:
            Frame as numpy array or None if end of video
        """
        if self.cap is None:
            return None
        
        ret, frame = self.cap.read()
        if ret:
            self.current_frame += 1
            return frame
        return None
    
    def seek_frame(self, frame_number: int) -> bool:
        """
        Seek to specific frame number.
        
        Args:
            frame_number: Target frame number (0-indexed)
            
        Returns:
            True if seek successful
        """
        if self.cap is None:
            return False
        
        if frame_number < 0 or frame_number >= self.frame_count:
            return False
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        self.current_frame = frame_number
        return True
    
    def get_progress(self) -> float:
        """Get current progress as percentage."""
        if self.frame_count == 0:
            return 0.0
        return (self.current_frame / self.frame_count) * 100
    
    def close(self):
        """Close video reader."""
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class VideoWriter:
    """Enhanced video writer with multiple codec support and progress tracking."""
    
    def __init__(self, output_path: str, fps: float, size: Tuple[int, int], 
                 codec: str = 'mp4v', quality: int = 95):
        """
        Initialize video writer.
        
        Args:
            output_path: Output video path
            fps: Frames per second
            size: Video dimensions (width, height)
            codec: Video codec (mp4v, avc1, XVID, etc.)
            quality: Video quality (0-100)
        """
        self.output_path = output_path
        self.fps = fps
        self.width, self.height = size
        self.codec = codec
        self.quality = quality
        self.writer = None
        self.frame_count = 0
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        self._open_writer()
    
    def _open_writer(self):
        """Open video writer with specified codec."""
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        
        self.writer = cv2.VideoWriter(
            self.output_path, fourcc, self.fps, (self.width, self.height)
        )
        
        if not self.writer.isOpened():
            # Try fallback codec
            logger.warning(f"Failed to open writer with {self.codec}, trying mp4v")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(
                self.output_path, fourcc, self.fps, (self.width, self.height)
            )
            
            if not self.writer.isOpened():
                raise RuntimeError(f"Failed to open video writer with any codec")
        
        logger.info(f"Video writer opened: {self.output_path}, {self.width}x{self.height}, {self.fps} FPS")
    
    def write_frame(self, frame: np.ndarray) -> bool:
        """
        Write frame to video.
        
        Args:
            frame: Frame to write
            
        Returns:
            True if write successful
        """
        if self.writer is None:
            return False
        
        # Ensure frame has correct dimensions
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))
        
        success = self.writer.write(frame)
        if success:
            self.frame_count += 1
        
        return success
    
    def close(self):
        """Close video writer."""
        if self.writer:
            self.writer.release()
            self.writer = None
            logger.info(f"Video writer closed: {self.frame_count} frames written to {self.output_path}")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def open_video_reader(path: str) -> Tuple[cv2.VideoCapture, float, Tuple[int, int], int]:
    """
    Open video file and return reader with properties.
    
    Args:
        path: Path to video file
        
    Returns:
        Tuple of (VideoCapture, fps, (width, height), frame_count)
        
    Raises:
        FileNotFoundError: If video file doesn't exist
        RuntimeError: If video cannot be opened
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Video file not found: {path}")
    
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Validate properties
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video properties: FPS={fps}, Size={width}x{height}")
    
    logger.info(f"Video opened: {path} - {width}x{height}, {fps:.2f} FPS, {frame_count} frames")
    return cap, fps, (width, height), frame_count


def open_video_writer(path: str, fps: float, size: Tuple[int, int], 
                     codec: str = 'mp4v') -> cv2.VideoWriter:
    """
    Create video writer with specified parameters.
    
    Args:
        path: Output video path
        fps: Frames per second
        size: Video dimensions (width, height)
        codec: Video codec (default: mp4v)
        
    Returns:
        VideoWriter object
        
    Raises:
        RuntimeError: If writer cannot be created
    """
    # Ensure output directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(path, fourcc, fps, size)
    
    if not writer.isOpened():
        # Try fallback codec
        logger.warning(f"Failed to open writer with {codec}, trying mp4v")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(path, fourcc, fps, size)
        
        if not writer.isOpened():
            raise RuntimeError(f"Failed to create video writer with any codec")
    
    logger.info(f"Video writer created: {path}, {size[0]}x{size[1]}, {fps} FPS")
    return writer


def ensure_dir(path: str) -> str:
    """
    Ensure directory exists, create if necessary.
    
    Args:
        path: Directory path
        
    Returns:
        Created directory path
    """
    os.makedirs(path, exist_ok=True)
    return path


def save_detections_to_csv(detections: List[Dict], output_path: str, 
                          include_metadata: bool = True) -> bool:
    """
    Save detection results to CSV file.
    
    Args:
        detections: List of detection dictionaries
        output_path: Output CSV path
        include_metadata: Whether to include metadata columns
        
    Returns:
        True if save successful
    """
    if not detections:
        logger.warning("No detections to save")
        return False
    
    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Convert to DataFrame
        df = pd.DataFrame(detections)
        
        # Add metadata if requested
        if include_metadata:
            df['timestamp'] = datetime.now().isoformat()
            df['total_detections'] = len(detections)
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(detections)} detections to {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to save detections to CSV: {e}")
        return False


def save_tracking_to_csv(tracking_data: List[Dict], output_path: str,
                        include_metadata: bool = True) -> bool:
    """
    Save tracking results to CSV file.
    
    Args:
        tracking_data: List of tracking dictionaries
        output_path: Output CSV path
        include_metadata: Whether to include metadata columns
        
    Returns:
        True if save successful
    """
    if not tracking_data:
        logger.warning("No tracking data to save")
        return False
    
    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Convert to DataFrame
        df = pd.DataFrame(tracking_data)
        
        # Ensure required columns exist
        required_columns = ['frame', 'id', 'cls_name', 'conf', 'x1', 'y1', 'x2', 'y2']
        for col in required_columns:
            if col not in df.columns:
                df[col] = None
        
        # Add metadata if requested
        if include_metadata:
            df['timestamp'] = datetime.now().isoformat()
            df['total_tracks'] = len(tracking_data)
            df['unique_tracks'] = df['id'].nunique()
        
        # Save to CSV
        df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(tracking_data)} tracking records to {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to save tracking data to CSV: {e}")
        return False


def save_homography_matrix(homography_data: Dict, output_path: str) -> bool:
    """
    Save homography calibration data to JSON file.
    
    Args:
        homography_data: Homography calibration data
        output_path: Output JSON path
        
    Returns:
        True if save successful
    """
    try:
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Add metadata
        homography_data['calibration_timestamp'] = datetime.now().isoformat()
        homography_data['version'] = '1.0'
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(homography_data, f, indent=2)
        
        logger.info(f"Saved homography calibration to {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to save homography calibration: {e}")
        return False


def load_homography_matrix(input_path: str) -> Optional[Dict]:
    """
    Load homography calibration data from JSON file.
    
    Args:
        input_path: Input JSON path
        
    Returns:
        Homography calibration data or None if failed
    """
    try:
        with open(input_path, 'r') as f:
            data = json.load(f)
        
        logger.info(f"Loaded homography calibration from {input_path}")
        return data
        
    except Exception as e:
        logger.error(f"Failed to load homography calibration: {e}")
        return None


def get_video_info(video_path: str) -> Dict:
    """
    Get comprehensive video information.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Dictionary with video properties
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {}
        
        info = {
            'path': video_path,
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'duration_seconds': 0,
            'codec': None,
            'file_size_mb': 0
        }
        
        # Calculate duration
        if info['fps'] > 0 and info['frame_count'] > 0:
            info['duration_seconds'] = info['frame_count'] / info['fps']
        
        # Get file size
        if os.path.exists(video_path):
            info['file_size_mb'] = os.path.getsize(video_path) / (1024 * 1024)
        
        cap.release()
        return info
        
    except Exception as e:
        logger.error(f"Failed to get video info: {e}")
        return {}


def validate_video_file(video_path: str) -> Tuple[bool, str]:
    """
    Validate video file for processing.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not os.path.exists(video_path):
        return False, f"Video file not found: {video_path}"
    
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False, f"Cannot open video file: {video_path}"
        
        # Check basic properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        
        cap.release()
        
        if fps <= 0 or width <= 0 or height <= 0 or frame_count <= 0:
            return False, f"Invalid video properties: FPS={fps}, Size={width}x{height}, Frames={frame_count}"
        
        return True, "Video file is valid"
        
    except Exception as e:
        return False, f"Error validating video: {e}"
