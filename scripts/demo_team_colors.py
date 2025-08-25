#!/usr/bin/env python3
"""
Demo script for team color analysis on football videos.

This script demonstrates team assignment based on jersey colors
using K-means clustering on BGR color features.
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tracker import Tracker
from team_colors import TeamAssigner


def main():
    """Main function for the demo script."""
    parser = argparse.ArgumentParser(
        description="Run team color analysis on football video",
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
    
    parser.add_argument(
        "--update-interval", "-u",
        type=int,
        default=60,
        help="Frames between team assignment updates (default: 60)"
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
    out_video = os.path.join(args.out_dir, f"{video_name}_teams.mp4")
    out_csv = os.path.join(args.out_dir, f"{video_name}_teams.csv")
    
    print(f"Processing video: {args.video}")
    print(f"Output directory: {args.out_dir}")
    print(f"Model: {args.model}")
    print(f"Team update interval: {args.update_interval} frames")
    print(f"Output video: {out_video}")
    print(f"Output CSV: {out_csv}")
    print("-" * 50)
    
    try:
        # Initialize team assigner
        team_assigner = TeamAssigner(update_interval=args.update_interval)
        
        # Initialize tracker with team assigner
        tracker = Tracker(model_name=args.model, team_assigner=team_assigner)
        
        # Process video
        tracker.run_video(args.video, out_video, out_csv)
        
        print("-" * 50)
        print("Team color analysis completed successfully!")
        
        # Print final team statistics
        stats = team_assigner.get_team_stats()
        print(f"\nFinal Team Statistics:")
        print(f"  Total players: {stats['total_players']}")
        print(f"  Team counts: {stats['team_counts']}")
        if stats['team_colors']:
            print(f"  Team color centers: {stats['team_colors']}")
        
    except Exception as e:
        print(f"Error during processing: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
