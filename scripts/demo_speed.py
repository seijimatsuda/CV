#!/usr/bin/env python3
"""Demo script for speed and distance analysis with motion compensation."""

import argparse
import os
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import Optional, Dict

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tracker import Tracker
from homography import Homography
from speed_distance import SpeedDistanceAnalyzer
from io_utils import VideoReader, VideoWriter, save_tracking_to_csv, get_video_info

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_homography(homography_path: str) -> np.ndarray:
    """
    Load homography matrix from JSON file.
    
    Args:
        homography_path: Path to homography JSON file
        
    Returns:
        Homography matrix as numpy array
    """
    try:
        import json
        with open(homography_path, 'r') as f:
            data = json.load(f)
        
        # Extract source and destination points
        src_points = np.array(data['src_points'], dtype=np.float32)
        dst_points = np.array(data['dst_points'], dtype=np.float32)
        
        # Compute homography matrix
        H = cv2.getPerspectiveTransform(src_points, dst_points)
        
        logger.info(f"Loaded homography from {homography_path}")
        return H
        
    except Exception as e:
        logger.error(f"Failed to load homography: {e}")
        return None


def process_video_speed_analysis(input_path: str, output_dir: str = "outputs",
                                homography_path: Optional[str] = None,
                                model_name: str = "yolov8n.pt",
                                confidence_threshold: float = 0.3,
                                motion_compensation: bool = True,
                                max_frames: Optional[int] = None,
                                team_analysis: bool = True) -> Dict:
    """
    Process video for speed and distance analysis.
    
    Args:
        input_path: Path to input video
        output_dir: Output directory
        homography_path: Path to homography calibration file
        model_name: YOLO model to use
        confidence_threshold: Detection confidence threshold
        motion_compensation: Whether to enable motion compensation
        max_frames: Maximum number of frames to process
        team_analysis: Whether to enable team analysis
        
    Returns:
        Dictionary with processing statistics
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Get video information
    video_info = get_video_info(input_path)
    if not video_info:
        raise RuntimeError(f"Could not get video info for {input_path}")
    
    fps = video_info.get('fps', 30.0)
    width = video_info.get('width', 1920)
    height = video_info.get('height', 1080)
    
    logger.info(f"Video info: {width}x{height}, {fps:.2f} FPS")
    
    # Generate output paths
    video_name = Path(input_path).stem
    out_video = os.path.join(output_dir, f"{video_name}_speed.mp4")
    out_csv = os.path.join(output_dir, f"{video_name}_speed.csv")
    
    # Load homography if provided
    homography_matrix = None
    if homography_path and os.path.exists(homography_path):
        homography_matrix = load_homography(homography_path)
        if homography_matrix is None:
            logger.warning("Failed to load homography, proceeding without field coordinate conversion")
    
    # Initialize components
    tracker = Tracker(
        model_name=model_name,
        target_classes=("person", "sports ball"),
        confidence_threshold=confidence_threshold
    )
    
    speed_analyzer = SpeedDistanceAnalyzer(
        fps=fps,
        motion_compensation=motion_compensation
    )
    
    # Initialize video reader and writer
    try:
        reader = VideoReader(input_path)
        writer = VideoWriter(out_video, reader.fps, (reader.width, reader.height))
    except Exception as e:
        logger.error(f"Failed to initialize video I/O: {e}")
        raise
    
    # Process frames
    frame_idx = 0
    all_speed_metrics = []
    processing_stats = {
        'total_frames': 0,
        'processed_frames': 0,
        'total_tracks': 0,
        'processing_time': 0,
        'fps': fps,
        'resolution': (width, height),
        'motion_compensation': motion_compensation,
        'homography_available': homography_matrix is not None
    }
    
    import time
    start_time = time.time()
    
    try:
        while True:
            # Check max frames condition
            if max_frames is not None and frame_idx >= max_frames:
                break
            
            # Read frame
            frame = reader.read_frame()
            if frame is None:
                break
            
            # Run tracking
            annotated_frame, tracking_data = tracker.process_frame(frame)
            
            # Process speed and distance analysis
            speed_annotated_frame, speed_metrics = speed_analyzer.process_frame(
                frame, frame_idx, tracking_data, homography_matrix
            )
            
            # Add frame information to speed metrics
            for metric in speed_metrics:
                metric_dict = {
                    'frame': metric.frame,
                    'id': metric.track_id,
                    'team_id': metric.team_id,
                    'X_m': metric.x_m,
                    'Y_m': metric.y_m,
                    'speed_mps': metric.speed_mps,
                    'distance_m': metric.distance_m,
                    'delta_m': metric.delta_m,
                    'acceleration_mps2': metric.acceleration_mps2
                }
                all_speed_metrics.append(metric_dict)
            
            # Write annotated frame
            writer.write_frame(speed_annotated_frame)
            
            # Track statistics
            processing_stats['total_frames'] += 1
            processing_stats['total_tracks'] += len(tracking_data)
            
            # Progress reporting
            if frame_idx % 30 == 0:
                progress = reader.get_progress()
                logger.info(f"Processed {frame_idx} frames ({progress:.1f}%) - "
                          f"Tracks: {len(tracking_data)}, Speed metrics: {len(speed_metrics)}")
            
            frame_idx += 1
            
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
    except Exception as e:
        logger.error(f"Error during video processing: {e}")
        raise
    finally:
        # Cleanup
        reader.close()
        writer.close()
    
    # Calculate final statistics
    processing_stats['processing_time'] = time.time() - start_time
    processing_stats['processed_frames'] = frame_idx
    
    # Get analysis statistics
    analysis_stats = speed_analyzer.get_analysis_statistics()
    processing_stats.update(analysis_stats)
    
    # Save speed metrics to CSV
    if all_speed_metrics:
        df = pd.DataFrame(all_speed_metrics)
        df.to_csv(out_csv, index=False)
        logger.info(f"Saved {len(all_speed_metrics)} speed metrics to {out_csv}")
    
    # Log completion
    logger.info(f"Speed analysis complete:")
    logger.info(f"  Total frames: {processing_stats['processed_frames']}")
    logger.info(f"  Total tracks: {processing_stats['total_tracks']}")
    logger.info(f"  Total speed metrics: {len(all_speed_metrics)}")
    logger.info(f"  Processing time: {processing_stats['processing_time']:.2f}s")
    logger.info(f"  Motion compensation: {motion_compensation}")
    logger.info(f"  Homography available: {homography_matrix is not None}")
    
    if 'avg_speed' in analysis_stats:
        logger.info(f"  Average speed: {analysis_stats['avg_speed']:.2f} m/s")
        logger.info(f"  Max speed: {analysis_stats['max_speed']:.2f} m/s")
        logger.info(f"  Total distance: {analysis_stats['total_distance']:.2f} m")
    
    return processing_stats


def main():
    """Main function for speed and distance analysis demo."""
    parser = argparse.ArgumentParser(
        description="Speed and distance analysis for football videos",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--video", "-v",
        required=True,
        help="Path to input video file"
    )
    
    parser.add_argument(
        "--out-dir", "-o",
        default="outputs",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--homography", "-H",
        help="Path to homography calibration JSON file"
    )
    
    parser.add_argument(
        "--model", "-m",
        default="yolov8n.pt",
        help="YOLO model to use for detection"
    )
    
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.3,
        help="Detection confidence threshold"
    )
    
    parser.add_argument(
        "--no-motion-compensation",
        action="store_true",
        help="Disable motion compensation"
    )
    
    parser.add_argument(
        "--max-frames", "-f",
        type=int,
        help="Maximum number of frames to process"
    )
    
    parser.add_argument(
        "--no-team-analysis",
        action="store_true",
        help="Disable team analysis"
    )
    
    args = parser.parse_args()
    
    # Validate input video
    if not os.path.exists(args.video):
        logger.error(f"Input video not found: {args.video}")
        sys.exit(1)
    
    # Check homography file if provided
    if args.homography and not os.path.exists(args.homography):
        logger.error(f"Homography file not found: {args.homography}")
        sys.exit(1)
    
    try:
        # Process video
        stats = process_video_speed_analysis(
            input_path=args.video,
            output_dir=args.out_dir,
            homography_path=args.homography,
            model_name=args.model,
            confidence_threshold=args.confidence,
            motion_compensation=not args.no_motion_compensation,
            max_frames=args.max_frames,
            team_analysis=not args.no_team_analysis
        )
        
        logger.info("Speed analysis completed successfully!")
        logger.info(f"Output video: {os.path.join(args.out_dir, Path(args.video).stem + '_speed.mp4')}")
        logger.info(f"Output CSV: {os.path.join(args.out_dir, Path(args.video).stem + '_speed.csv')}")
        
    except Exception as e:
        logger.error(f"Speed analysis failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
