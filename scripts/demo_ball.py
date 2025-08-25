#!/usr/bin/env python3
"""
Demo script for ball possession analysis.

This script demonstrates ball possession tracking by analyzing the distance
between the ball and players to determine who has possession.
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tracker import Tracker
from team_colors import TeamAssigner


def main():
    """Run ball possession analysis demo."""
    parser = argparse.ArgumentParser(description="Run ball possession analysis on football video")
    parser.add_argument("--video", "-v", required=True, help="Path to input video file")
    parser.add_argument("--out-dir", "-o", default="outputs", help="Output directory for results")
    parser.add_argument("--model", "-m", default="yolov8n.pt", help="YOLO model to use")
    parser.add_argument("--max-distance", "-d", type=int, default=120, 
                       help="Maximum distance in pixels for possession assignment")
    parser.add_argument("--enable-teams", "-t", action="store_true", 
                       help="Enable team color analysis")
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Generate output paths
    video_name = os.path.splitext(os.path.basename(args.video))[0]
    out_video = os.path.join(args.out_dir, f"{video_name}_ball.mp4")
    out_csv = os.path.join(args.out_dir, f"{video_name}_ball.csv")
    
    print(f"Starting ball possession analysis...")
    print(f"Input video: {args.video}")
    print(f"Output video: {out_video}")
    print(f"Output CSV: {out_csv}")
    print(f"Max possession distance: {args.max_distance} pixels")
    print(f"Team analysis: {'Enabled' if args.enable_teams else 'Disabled'}")
    
    # Initialize components
    team_assigner = TeamAssigner() if args.enable_teams else None
    tracker = Tracker(
        model_name=args.model,
        team_assigner=team_assigner,
        max_possession_distance=args.max_distance
    )
    
    # Process video
    try:
        tracker.run_video(args.video, out_video, out_csv)
        print(f"\n✅ Ball possession analysis complete!")
        print(f"Results saved to:")
        print(f"  Video: {out_video}")
        print(f"  CSV: {out_csv}")
        
        if args.enable_teams:
            stats = team_assigner.get_team_stats()
            print(f"Team assignments: {stats['team_counts']}")
        
    except Exception as e:
        print(f"❌ Error during processing: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
