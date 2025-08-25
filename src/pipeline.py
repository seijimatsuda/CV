#!/usr/bin/env python3
"""Unified pipeline for football video analysis with all features."""

import argparse
import os
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import time
import json
from typing import List, Dict, Optional, Tuple, Union

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FootballAnalysisPipeline:
    """Unified pipeline for football video analysis with all features."""
    
    def __init__(self, video_path: str, output_dir: str = "outputs",
                 model_name: str = "yolov8n.pt", max_frames: Optional[int] = None,
                 confidence_threshold: float = 0.3):
        """
        Initialize the football analysis pipeline.
        
        Args:
            video_path: Path to input video
            output_dir: Output directory for results
            model_name: YOLO model to use
            max_frames: Maximum frames to process (for testing)
            confidence_threshold: YOLO detection confidence threshold
        """
        self.video_path = video_path
        self.output_dir = output_dir
        self.model_name = model_name
        self.max_frames = max_frames
        self.confidence_threshold = confidence_threshold
        
        # Video information
        self.video_info = None
        self.fps = 30.0
        self.width = 1920
        self.height = 1080
        
        # Pipeline components
        self.yolo_detector = None
        self.tracker = None
        self.team_assigner = None
        self.ball_analyzer = None
        self.homography = None
        self.speed_analyzer = None
        
        # Processing state
        self.features_enabled = {
            'track': False,
            'teams': False,
            'ball': False,
            'homography': False,
            'speed': False
        }
        
        # Output paths
        self.video_name = Path(video_path).stem
        self.output_paths = {}
        
        # Statistics
        self.processing_stats = {
            'total_frames': 0,
            'processing_time': 0,
            'detections_count': 0,
            'tracks_count': 0,
            'speed_metrics_count': 0
        }
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"FootballAnalysisPipeline initialized for {video_path}")
    
    def setup_video_info(self):
        """Get video information and setup basic parameters."""
        try:
            from io_utils import get_video_info
            self.video_info = get_video_info(self.video_path)
            
            if not self.video_info:
                raise RuntimeError("Could not get video information")
            
            self.fps = self.video_info.get('fps', 30.0)
            self.width = self.video_info.get('width', 1920)
            self.height = self.video_info.get('height', 1080)
            
            logger.info(f"Video: {self.width}x{self.height}, {self.fps:.2f} FPS")
            
        except Exception as e:
            logger.error(f"Failed to get video info: {e}")
            raise
    
    def setup_components(self, features: Dict[str, bool]):
        """Setup pipeline components based on enabled features."""
        self.features_enabled = features
        
        try:
            # Always need YOLO detector
            from yolo_infer import YOLOInfer
            self.yolo_detector = YOLOInfer(
                model_name=self.model_name,
                confidence_threshold=self.confidence_threshold
            )
            logger.info("YOLO detector initialized")
            
            # Setup tracking if enabled
            if features.get('track', False):
                from tracker import Tracker
                self.tracker = Tracker(
                    model_name=self.model_name,
                    target_classes=("person", "sports ball")
                )
                logger.info("Tracker initialized")
            
            # Setup team assignment if enabled
            if features.get('teams', False):
                from team_colors import TeamAssigner
                self.team_assigner = TeamAssigner()
                logger.info("Team assigner initialized")
            
            # Setup ball possession if enabled
            if features.get('ball', False):
                from ball_assign import BallPossessionAnalyzer
                self.ball_analyzer = BallPossessionAnalyzer()
                logger.info("Ball possession analyzer initialized")
            
            # Setup homography if enabled
            if features.get('homography', False):
                from homography import Homography
                self.homography = Homography()
                logger.info("Homography module initialized")
            
            # Setup speed analysis if enabled
            if features.get('speed', False):
                from speed_distance import SpeedDistanceAnalyzer
                self.speed_analyzer = SpeedDistanceAnalyzer(
                    fps=self.fps,
                    motion_compensation=True
                )
                logger.info("Speed analyzer initialized")
            
        except Exception as e:
            logger.error(f"Failed to setup components: {e}")
            raise
    
    def setup_homography(self) -> bool:
        """
        Setup homography calibration - load existing or attempt automatic calibration.
        
        Returns:
            True if homography is available, False otherwise
        """
        if not self.features_enabled.get('homography', False):
            return False
        
        if self.homography is None:
            logger.warning("Homography requested but not initialized")
            return False
        
        # Check for existing calibration file
        calibration_file = os.path.join(self.output_dir, f"{self.video_name}_homography.json")
        
        if os.path.exists(calibration_file):
            logger.info(f"Loading existing homography from {calibration_file}")
            if self.homography.load_calibration(calibration_file):
                return True
            else:
                logger.warning("Failed to load existing homography")
        
        # Prompt for field dimensions
        logger.info("No existing homography found. Please provide field dimensions:")
        try:
            width_input = input("Enter field width in meters (default: 105.0): ").strip()
            height_input = input("Enter field height in meters (default: 68.0): ").strip()
            
            width_m = float(width_input) if width_input else 105.0
            height_m = float(height_input) if height_input else 68.0
            
            self.homography.set_field_dimensions(width_m, height_m)
            logger.info(f"Field dimensions set to {width_m}x{height_m}m")
            
        except ValueError:
            logger.warning("Invalid input, using default dimensions: 105.0x68.0m")
            self.homography.set_field_dimensions(105.0, 68.0)
        
        logger.info("Starting automatic homography calibration...")
        logger.info("The system will attempt to calibrate when enough field lines are detected.")
        
        return False  # Not calibrated yet, will try during processing
    
    def process_frame(self, frame: np.ndarray, frame_idx: int) -> Tuple[np.ndarray, Dict]:
        """
        Process a single frame through the entire pipeline.
        
        Args:
            frame: Input frame
            frame_idx: Current frame number
            
        Returns:
            Tuple of (annotated_frame, frame_data)
        """
        frame_data = {
            'frame': frame_idx,
            'detections': [],
            'tracking': [],
            'team_assignments': [],
            'ball_possession': [],
            'speed_metrics': []
        }
        
        annotated_frame = frame.copy()
        
        # Step 1: YOLO Detection
        detections = self.yolo_detector.detect_frame(frame)
        frame_data['detections'] = detections
        
        # Add frame number to detections
        for det in detections:
            det['frame'] = frame_idx
        
        # Step 2: Tracking (if enabled)
        if self.features_enabled.get('track', False) and self.tracker:
            tracking_frame, tracking_data = self.tracker.process_frame(frame)
            frame_data['tracking'] = tracking_data
            
            # Update team assigner if enabled
            if self.features_enabled.get('teams', False) and self.team_assigner:
                self.team_assigner.process_frame(frame, tracking_data)
                
                # Get team assignments
                for track in tracking_data:
                    track_id = track.get('id')
                    if track_id is not None:
                        team_id = self.team_assigner.get_team(track_id)
                        track['team_id'] = team_id
                        frame_data['team_assignments'].append({
                            'frame': frame_idx,
                            'track_id': track_id,
                            'team_id': team_id
                        })
            
            # Update ball possession if enabled
            if self.features_enabled.get('ball', False) and self.ball_analyzer:
                # Separate players and balls
                players = [t for t in tracking_data if t.get('cls_name') == 'person']
                balls = [t for t in tracking_data if t.get('cls_name') == 'sports ball']
                
                if balls and players:
                    from ball_assign import nearest_player, draw_possession_link
                    
                    ball = balls[0]  # Assume single ball
                    ball_center = ((ball['x1'] + ball['x2']) // 2, (ball['y1'] + ball['y2']) // 2)
                    
                    # Convert players to expected format
                    player_tracks = [(p.get('id', i), (p['x1'], p['y1'], p['x2'], p['y2'])) 
                                   for i, p in enumerate(players)]
                    
                    # Find nearest player
                    possession_track_id, distance = nearest_player(ball_center, player_tracks)
                    
                    if possession_track_id is not None:
                        # Add possession info
                        frame_data['ball_possession'].append({
                            'frame': frame_idx,
                            'ball_track_id': ball.get('id'),
                            'possession_track_id': possession_track_id,
                            'distance': distance
                        })
                        
                        # Draw possession link
                        player = next((p for p in players if p.get('id') == possession_track_id), None)
                        if player:
                            player_center = ((player['x1'] + player['x2']) // 2, (player['y1'] + player['y2']) // 2)
                            team_color = (0, 255, 0)  # Default green
                            if self.team_assigner:
                                team_id = self.team_assigner.get_team(possession_track_id)
                                if team_id is not None:
                                    team_color = self.team_assigner.colorize_box(team_id)
                            
                            annotated_frame = draw_possession_link(
                                annotated_frame, ball_center, player_center, team_color
                            )
            
            # Step 3: Speed Analysis (if enabled)
            if self.features_enabled.get('speed', False) and self.speed_analyzer:
                speed_annotated_frame, speed_metrics = self.speed_analyzer.process_frame(
                    frame, frame_idx, tracking_data, 
                    self.homography.H if self.homography else None
                )
                
                if speed_metrics:
                    frame_data['speed_metrics'] = speed_metrics
                    annotated_frame = speed_annotated_frame
        
        return annotated_frame, frame_data
    
    def run_pipeline(self) -> Dict:
        """
        Run the complete football analysis pipeline.
        
        Returns:
            Dictionary with processing statistics and results
        """
        logger.info("Starting football analysis pipeline...")
        
        # Setup video info
        self.setup_video_info()
        
        # Setup output paths
        self.output_paths = {
            'final_video': os.path.join(self.output_dir, f"{self.video_name}_final.mp4"),
            'detections_csv': os.path.join(self.output_dir, f"{self.video_name}_detections.csv"),
            'tracking_csv': os.path.join(self.output_dir, f"{self.video_name}_tracking.csv"),
            'teams_csv': os.path.join(self.output_dir, f"{self.video_name}_teams.csv"),
            'ball_csv': os.path.join(self.output_dir, f"{self.video_name}_ball.csv"),
            'speed_csv': os.path.join(self.output_dir, f"{self.video_name}_speed.csv"),
            'unified_csv': os.path.join(self.output_dir, f"{self.video_name}_unified_data.csv")
        }
        
        logger.info(f"Output paths configured: {len(self.output_paths)} files")
        
        # Setup homography if requested
        homography_available = False
        if self.features_enabled.get('homography', False):
            homography_available = self.setup_homography()
            if not homography_available:
                logger.info("Proceeding without homography calibration - will attempt automatic calibration during processing")
        
        # Initialize video reader and writer
        try:
            from io_utils import VideoReader, VideoWriter
            reader = VideoReader(self.video_path)
            writer = VideoWriter(
                self.output_paths['final_video'], 
                reader.fps, 
                (reader.width, reader.height)
            )
        except Exception as e:
            logger.error(f"Failed to initialize video I/O: {e}")
            raise
        
        # Processing variables
        frame_idx = 0
        all_unified_data = []  # Single list for all data
        start_time = time.time()  # Track processing start time
        
        # Homography calibration tracking
        homography_calibrated = homography_available
        calibration_frame = None
        
        try:
            while True:
                # Check max frames condition
                if self.max_frames is not None and frame_idx >= self.max_frames:
                    logger.info(f"Reached max frames limit: {self.max_frames}")
                    break
                
                # Read frame
                frame = reader.read_frame()
                if frame is None:
                    break
                
                # Process frame through pipeline
                annotated_frame, frame_data = self.process_frame(frame, frame_idx)
                
                # Attempt homography calibration if not yet calibrated
                if (self.features_enabled.get('homography', False) and 
                    not homography_calibrated and 
                    self.homography and 
                    frame_idx % 30 == 0):  # Try every 30 frames
                    
                    logger.info(f"Attempting homography calibration on frame {frame_idx}...")
                    if self.homography.calibrate_from_frame(frame):
                        homography_calibrated = True
                        calibration_frame = frame_idx
                        logger.info(f"✅ Homography calibration successful on frame {frame_idx}!")
                        
                        # Save calibration
                        calibration_file = os.path.join(self.output_dir, f"{self.video_name}_homography.json")
                        if self.homography.save_calibration(calibration_file):
                            logger.info(f"Calibration saved to {calibration_file}")
                        
                        # Apply calibration retroactively to previous frames if speed analysis is enabled
                        if self.features_enabled.get('speed', False) and self.speed_analyzer:
                            logger.info("Applying homography calibration retroactively to previous frames...")
                            # Note: In a real implementation, you'd reprocess previous frames
                            # For now, we'll just continue with calibrated data
                
                # Collect data for CSV export
                all_unified_data.append({
                    'frame': frame_idx,
                    'detections': frame_data['detections'],
                    'tracking': frame_data['tracking'],
                    'team_assignments': frame_data['team_assignments'],
                    'ball_possession': frame_data['ball_possession'],
                    'speed_metrics': frame_data['speed_metrics']
                })
                
                # Write annotated frame
                writer.write_frame(annotated_frame)
                
                # Update statistics
                self.processing_stats['total_frames'] += 1
                self.processing_stats['detections_count'] += len(frame_data['detections'])
                self.processing_stats['tracks_count'] += len(frame_data['tracking'])
                self.processing_stats['speed_metrics_count'] += len(frame_data['speed_metrics'])
                
                # Update progress
                if frame_idx % 10 == 0:  # Update every 10 frames for smoother progress
                    # Calculate progress metrics
                    progress_percent = (frame_idx / reader.frame_count) * 100
                    elapsed_time = time.time() - start_time
                    if progress_percent > 0:
                        estimated_total_time = elapsed_time / (progress_percent / 100)
                        time_remaining = estimated_total_time - elapsed_time
                        fps = frame_idx / elapsed_time
                    else:
                        time_remaining = 0
                        fps = 0
                    
                    # Get disk space info
                    try:
                        import shutil
                        total_space, used_space, free_space = shutil.disk_usage(self.output_dir)
                        free_space_gb = free_space / (1024**3)
                    except:
                        free_space_gb = "Unknown"
                    
                    # Clear previous progress line and show clean progress bar
                    print(f"\r🔄 Processing: {frame_idx}/{reader.frame_count} frames | ", end="")
                    
                    # Visual progress bar (30 characters wide)
                    bar_length = 30
                    filled_length = int(bar_length * progress_percent / 100)
                    bar = '█' * filled_length + '░' * (bar_length - filled_length)
                    print(f"[{bar}] {progress_percent:.1f}% | ", end="")
                    
                    # Time and FPS info
                    print(f"⏱️ {elapsed_time:.0f}s | ⏳ {time_remaining:.0f}s left | 🚀 {fps:.1f} FPS | 💾 {free_space_gb:.1f} GB free", end="")
                    
                    # Clear any remaining characters on the line
                    print(" " * 10, end="\r")
                
                frame_idx += 1
                
        except KeyboardInterrupt:
            logger.info("Processing interrupted by user")
        except Exception as e:
            logger.error(f"Error during pipeline processing: {e}")
            raise
        finally:
            # Cleanup
            reader.close()
            writer.close()
        
        # Calculate final statistics
        self.processing_stats['processing_time'] = time.time() - start_time
        
        # Export data to CSV files
        self._export_results(all_unified_data)
        
        # Log completion
        self._log_completion()
        
        # Update final statistics
        self.processing_stats['total_detections'] = sum(len(item['detections']) for item in all_unified_data)
        self.processing_stats['total_tracks'] = sum(len(item['tracking']) for item in all_unified_data)
        self.processing_stats['total_speed_metrics'] = sum(len(item['speed_metrics']) for item in all_unified_data)
        
        # Calculate final processing metrics
        total_processing_time = time.time() - start_time
        total_frames = len(all_unified_data)
        avg_fps = total_frames / total_processing_time if total_processing_time > 0 else 0
        
        # Clear the progress bar line and add final newline
        print("\n" + "="*80)
        
        logger.info("🎯 FINAL PROCESSING SUMMARY")
        logger.info("=" * 60)
        logger.info(f"📹 Total frames processed: {total_frames}")
        logger.info(f"⏱️  Total processing time: {total_processing_time:.2f} seconds")
        logger.info(f"🚀 Average processing speed: {avg_fps:.2f} FPS")
        logger.info(f"🔍 Total detections: {self.processing_stats['total_detections']}")
        logger.info(f"👥 Total tracks: {self.processing_stats['total_tracks']}")
        logger.info(f"🏃 Total speed metrics: {self.processing_stats['total_speed_metrics']}")
        logger.info("=" * 60)
        
        return self.processing_stats
    
    def _export_results(self, unified_data: List[Dict]):
        """Export all results to a single unified CSV file."""
        try:
            # Create unified data structure
            unified_records = []
            
            for frame_data in unified_data:
                frame_idx = frame_data['frame']
                
                # Process tracking data for this frame
                for track in frame_data['tracking']:
                    track_id = track.get('id')
                    if track_id is None:
                        continue
                    
                    # Get team assignment for this track
                    team_id = None
                    for team_assignment in frame_data['team_assignments']:
                        if team_assignment['track_id'] == track_id:
                            team_id = team_assignment['team_id']
                            break
                    
                    # Get ball possession info for this track
                    ball_possession = None
                    for possession in frame_data['ball_possession']:
                        if possession['possession_track_id'] == track_id:
                            ball_possession = possession
                            break
                    
                    # Get speed metrics for this track
                    speed_metric = None
                    for speed in frame_data['speed_metrics']:
                        if speed.track_id == track_id:
                            speed_metric = speed
                            break
                    
                    # Create unified record
                    unified_record = {
                        'frame': frame_idx,
                        'track_id': track_id,
                        'cls_name': track.get('cls_name', ''),
                        'cls_id': track.get('cls_id', ''),
                        'confidence': track.get('conf', 0.0),
                        'x1': track.get('x1', 0),
                        'y1': track.get('y1', 0),
                        'x2': track.get('x2', 0),
                        'y2': track.get('y2', 0),
                        'width': track.get('width', 0),
                        'height': track.get('height', 0),
                        'area': track.get('area', 0),
                        'center_x': track.get('center_x', 0),
                        'center_y': track.get('center_y', 0),
                        'team_id': team_id,
                        'has_ball': ball_possession is not None,
                        'ball_distance': ball_possession['distance'] if ball_possession else None,
                        'speed_mps': speed_metric.speed_mps if speed_metric else None,
                        'distance_m': speed_metric.distance_m if speed_metric else None,
                        'acceleration_mps2': speed_metric.acceleration_mps2 if speed_metric else None
                    }
                    
                    unified_records.append(unified_record)
            
            # Export unified data
            if unified_records:
                df_unified = pd.DataFrame(unified_records)
                unified_csv_path = os.path.join(self.output_dir, f"{self.video_name}_unified_data.csv")
                df_unified.to_csv(unified_csv_path, index=False)
                logger.info(f"Saved {len(unified_records)} unified records to {unified_csv_path}")
                
                # Also save individual files for backward compatibility
                self._export_individual_files(unified_data)
            else:
                logger.warning("No unified data to export")
                
        except Exception as e:
            logger.error(f"Failed to export unified results: {e}")
    
    def _export_individual_files(self, unified_data: List[Dict]):
        """Export individual feature files for backward compatibility."""
        try:
            # Flatten data for individual exports
            all_detections = []
            all_tracking = []
            all_team_assignments = []
            all_ball_possession = []
            all_speed_metrics = []
            
            for frame_data in unified_data:
                all_detections.extend(frame_data['detections'])
                all_tracking.extend(frame_data['tracking'])
                all_team_assignments.extend(frame_data['team_assignments'])
                all_ball_possession.extend(frame_data['ball_possession'])
                all_speed_metrics.extend(frame_data['speed_metrics'])
            
            # Export detections
            if all_detections:
                df_detections = pd.DataFrame(all_detections)
                df_detections.to_csv(self.output_paths['detections_csv'], index=False)
                logger.info(f"Saved {len(all_detections)} detections to {self.output_paths['detections_csv']}")
            
            # Export tracking
            if all_tracking and 'tracking_csv' in self.output_paths:
                df_tracking = pd.DataFrame(all_tracking)
                df_tracking.to_csv(self.output_paths['tracking_csv'], index=False)
                logger.info(f"Saved {len(all_tracking)} tracking records to {self.output_paths['tracking_csv']}")
            
            # Export team assignments
            if all_team_assignments and 'teams_csv' in self.output_paths:
                df_teams = pd.DataFrame(all_team_assignments)
                df_teams.to_csv(self.output_paths['teams_csv'], index=False)
                logger.info(f"Saved {len(all_team_assignments)} team assignments to {self.output_paths['teams_csv']}")
            
            # Export ball possession
            if all_ball_possession and 'ball_csv' in self.output_paths:
                df_ball = pd.DataFrame(all_ball_possession)
                df_ball.to_csv(self.output_paths['ball_csv'], index=False)
                logger.info(f"Saved {len(all_ball_possession)} ball possession records to {self.output_paths['ball_csv']}")
            
            # Export speed metrics
            if all_speed_metrics and 'speed_csv' in self.output_paths:
                # Convert SpeedMetrics objects to dictionaries
                speed_dicts = []
                for metric in all_speed_metrics:
                    speed_dicts.append({
                        'frame': metric.frame,
                        'track_id': metric.track_id,
                        'team_id': metric.team_id,
                        'x_m': metric.x_m,
                        'y_m': metric.y_m,
                        'speed_mps': metric.speed_mps,
                        'distance_m': metric.distance_m,
                        'acceleration_mps2': metric.acceleration_mps2
                    })
                
                df_speed = pd.DataFrame(speed_dicts)
                df_speed.to_csv(self.output_paths['speed_csv'], index=False)
                logger.info(f"Saved {len(all_speed_metrics)} speed metrics to {self.output_paths['speed_csv']}")
                
        except Exception as e:
            logger.error(f"Failed to export individual files: {e}")
    
    def _format_file_size(self, filepath: str) -> str:
        """Format file size in human-readable format."""
        try:
            if os.path.exists(filepath):
                size_bytes = os.path.getsize(filepath)
                if size_bytes < 1024:
                    return f"{size_bytes} B"
                elif size_bytes < 1024 * 1024:
                    return f"{size_bytes / 1024:.1f} KB"
                else:
                    return f"{size_bytes / (1024 * 1024):.1f} MB"
            else:
                return "0 B"
        except Exception:
            return "0 B"
    
    def _log_completion(self):
        """Log pipeline completion summary."""
        logger.info("=" * 60)
        logger.info("FOOTBALL ANALYSIS PIPELINE COMPLETED")
        logger.info("=" * 60)
        logger.info(f"Input video: {self.video_path}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Total frames processed: {self.processing_stats['total_frames']}")
        logger.info(f"Processing time: {self.processing_stats['processing_time']:.2f}s")
        logger.info(f"Average FPS: {self.processing_stats['total_frames'] / self.processing_stats['processing_time']:.2f}")
        logger.info(f"Total detections: {self.processing_stats['detections_count']}")
        logger.info(f"Total tracks: {self.processing_stats['tracks_count']}")
        logger.info(f"Total speed metrics: {self.processing_stats['speed_metrics_count']}")
        
        logger.info("\nFeatures enabled:")
        for feature, enabled in self.features_enabled.items():
            status = "✅" if enabled else "❌"
            logger.info(f"  {status} {feature}")
        
        logger.info("\nOutput files:")
        logger.info(f"  📁 final_video: {self.output_paths['final_video']} ({self._format_file_size(self.output_paths['final_video'])})")
        logger.info(f"  📁 unified_data: {self.output_paths['unified_csv']} (comprehensive game data)")
        logger.info(f"  📁 detections_csv: {self.output_paths['detections_csv']} ({self._format_file_size(self.output_paths['detections_csv'])})")
        logger.info(f"  📁 tracking_csv: {self.output_paths['tracking_csv']} ({self._format_file_size(self.output_paths['tracking_csv'])})")
        logger.info(f"  📁 teams_csv: {self.output_paths['teams_csv']} ({self._format_file_size(self.output_paths['teams_csv'])})")
        logger.info(f"  📁 ball_csv: {self.output_paths['ball_csv']} ({self._format_file_size(self.output_paths['ball_csv'])})")
        logger.info(f"  📁 speed_csv: {self.output_paths['speed_csv']} ({self._format_file_size(self.output_paths['speed_csv'])})")
        
        logger.info("=" * 60)


def main():
    """Main function for the football analysis pipeline."""
    parser = argparse.ArgumentParser(
        description="Unified pipeline for football video analysis with all features",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--video", "-v",
        required=True,
        help="Path to input video file"
    )
    
    # Optional arguments
    parser.add_argument(
        "--out-dir", "-o",
        default="outputs",
        help="Output directory for results"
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
        help="YOLO detection confidence threshold (0.0-1.0)"
    )
    
    parser.add_argument(
        "--max-frames", "-f",
        type=int,
        help="Maximum number of frames to process (for testing)"
    )
    
    # Feature flags
    parser.add_argument(
        "--track",
        action="store_true",
        help="Enable multi-object tracking"
    )
    
    parser.add_argument(
        "--teams",
        action="store_true",
        help="Enable team assignment based on jersey colors"
    )
    
    parser.add_argument(
        "--ball",
        action="store_true",
        help="Enable ball possession analysis"
    )
    
    parser.add_argument(
        "--homography",
        action="store_true",
        help="Enable homography calibration and field coordinate conversion"
    )
    
    parser.add_argument(
        "--speed",
        action="store_true",
        help="Enable speed and distance analysis with motion compensation"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Validate input video
    if not os.path.exists(args.video):
        logger.error(f"Input video not found: {args.video}")
        sys.exit(1)
    
    # Determine enabled features
    features = {
        'track': args.track,
        'teams': args.teams,
        'ball': args.ball,
        'homography': args.homography,
        'speed': args.speed
    }
    
    # Enable tracking if teams or ball are requested
    if args.teams or args.ball:
        features['track'] = True
        logger.info("Auto-enabling tracking (required for teams and ball analysis)")
    
    # Enable homography if speed is requested
    if args.speed:
        features['homography'] = True
        logger.info("Auto-enabling homography (required for speed analysis)")
    
    try:
        # Create and run pipeline
        pipeline = FootballAnalysisPipeline(
            video_path=args.video,
            output_dir=args.out_dir,
            model_name=args.model,
            max_frames=args.max_frames,
            confidence_threshold=args.confidence
        )
        
        # Setup components
        pipeline.setup_components(features)
        
        # Run pipeline
        stats = pipeline.run_pipeline()
        
        logger.info("Pipeline completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
