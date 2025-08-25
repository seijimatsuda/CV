#!/usr/bin/env python3
"""
Demo script for multi-object tracking on football videos.

This script demonstrates persistent object tracking capabilities using
ByteTrack algorithm for players and balls in football video files.
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tracker import Tracker


def main():
    """Main function for the demo script."""
    parser = argparse.ArgumentParser(
        description="Run multi-object tracking on football video",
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
        "--model", "-m",
        default="yolov8n.pt",
        help="YOLO model to use (default: yolov8n.pt)"
    )
    
    args = parser.parse_args()
    
    # Validate input video
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Generate output paths
    video_name = Path(args.video).stem
    out_video = os.path.join(args.out_dir, f"{video_name}_track.mp4")
    out_csv = os.path.join(args.out_dir, f"{video_name}_track.csv")
    
    print(f"Processing video: {args.video}")
    print(f"Output directory: {args.out_dir}")
    print(f"Model: {args.model}")
    print(f"Output video: {out_video}")
    print(f"Output CSV: {out_csv}")
    print("-" * 50)
    
    try:
        # Initialize tracker
        tracker = Tracker(model_name=args.model)
        
        # Process video
        tracker.run_video(args.video, out_video, out_csv)
        
        print("-" * 50)
        print("Demo completed successfully!")
        
    except Exception as e:
        print(f"Error during processing: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
