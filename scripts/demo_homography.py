#!/usr/bin/env python3
"""
Demo script for homography calibration.

This script demonstrates interactive homography calibration by asking the user
to click 4 points on the first frame, then runs tracking with minimap overlay.
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import cv2
import numpy as np
from homography import Homography
from tracker import Tracker
from team_colors import TeamAssigner


def main():
    """Run homography calibration demo."""
    parser = argparse.ArgumentParser(description="Run homography calibration and tracking with minimap")
    parser.add_argument("--video", "-v", required=True, help="Path to input video file")
    parser.add_argument("--out-dir", "-o", default="outputs", help="Output directory for results")
    parser.add_argument("--model", "-m", default="yolov8n.pt", help="YOLO model to use")
    parser.add_argument("--frames", "-f", type=int, default=300, help="Number of frames to process after calibration")
    parser.add_argument("--enable-teams", "-t", action="store_true", help="Enable team color analysis")
    parser.add_argument("--field-width", type=float, default=105.0, help="Field width in meters")
    parser.add_argument("--field-height", type=float, default=68.0, help="Field height in meters")
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Generate output paths
    video_name = os.path.splitext(os.path.basename(args.video))[0]
    out_video = os.path.join(args.out_dir, f"{video_name}_homography.mp4")
    out_csv = os.path.join(args.out_dir, f"{video_name}_homography.csv")
    calibration_file = os.path.join(args.out_dir, f"{video_name}_homography.json")
    
    print(f"Starting homography calibration demo...")
    print(f"Input video: {args.video}")
    print(f"Output video: {out_video}")
    print(f"Output CSV: {out_csv}")
    print(f"Calibration file: {calibration_file}")
    print(f"Field dimensions: {args.field_width}m x {args.field_height}m")
    print(f"Frames to process: {args.frames}")
    print(f"Team analysis: {'Enabled' if args.enable_teams else 'Disabled'}")
    
    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file {args.video}")
        sys.exit(1)
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {width}x{height}, {fps:.2f} FPS, {total_frames} frames")
    
    # Read first frame for calibration
    ret, first_frame = cap.read()
    if not ret:
        print(f"❌ Error: Could not read first frame")
        cap.release()
        sys.exit(1)
    
    # Initialize homography
    homography = Homography(
        field_width_m=args.field_width,
        field_height_m=args.field_height
    )
    
    print(f"\n🔧 Homography Calibration")
    print(f"Click 4 points in this order:")
    print(f"1. Top-Left (TL) - Top-left corner of the field")
    print(f"2. Top-Right (TR) - Top-right corner of the field")
    print(f"3. Bottom-Right (BR) - Bottom-right corner of the field")
    print(f"4. Bottom-Left (BL) - Bottom-left corner of the field")
    print(f"\nPress ESC to cancel, ENTER to accept when all points are set")
    
    # Run calibration
    if not homography.set_reference(first_frame):
        print(f"❌ Calibration cancelled or failed")
        cap.release()
        sys.exit(1)
    
    print(f"✅ Calibration successful!")
    print(f"Source points: {homography.src_points}")
    
    # Save calibration
    if homography.save_calibration(calibration_file):
        print(f"✅ Calibration saved to {calibration_file}")
    else:
        print(f"❌ Failed to save calibration")
    
    # Initialize tracker
    team_assigner = TeamAssigner() if args.enable_teams else None
    tracker = Tracker(
        model_name=args.model,
        team_assigner=team_assigner,
        max_possession_distance=120
    )
    
    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_video, fourcc, fps, (width, height))
    
    if not writer.isOpened():
        print(f"❌ Error: Could not open video writer")
        cap.release()
        sys.exit(1)
    
    # Process frames
    print(f"\n🎬 Processing video with minimap overlay...")
    
    frame_count = 0
    all_tracking_data = []
    
    try:
        while frame_count < args.frames:
            ret, frame = cap.read()
            if not ret:
                print(f"Reached end of video at frame {frame_count}")
                break
            
            # Process frame for tracking
            annotated_frame, tracked_dets = tracker.process_frame(frame)
            
            # Convert player positions to field coordinates for minimap
            player_points_field = []
            for det in tracked_dets:
                if det['cls_name'] == "person":
                    # Get center point of bounding box
                    center_x = (det['x1'] + det['x2']) // 2
                    center_y = (det['y1'] + det['y2']) // 2
                    
                    # Convert to field coordinates
                    field_x, field_y = homography.to_field((center_x, center_y))
                    player_points_field.append((field_x, field_y))
                    
                    # Add field coordinates to tracking data
                    det['field_x_m'] = field_x
                    det['field_y_m'] = field_y
            
            # Add frame number and collect tracking data
            for det in tracked_dets:
                det['frame'] = frame_count
                if 'field_x_m' not in det:
                    det['field_x_m'] = 0.0
                    det['field_y_m'] = 0.0
                all_tracking_data.append(det)
            
            # Draw minimap overlay
            annotated_frame = homography.draw_minimap(
                annotated_frame, 
                player_points_field,
                minimap_size=(250, 180),
                position=(20, 20)
            )
            
            # Add frame counter and field coordinates info
            cv2.putText(annotated_frame, f"Frame: {frame_count}", (20, 220), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f"Players: {len(player_points_field)}", (20, 250), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Write frame
            writer.write(annotated_frame)
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{args.frames} frames")
    
    except KeyboardInterrupt:
        print(f"\n⏹️ Processing interrupted by user")
    except Exception as e:
        print(f"❌ Error during processing: {e}")
    
    finally:
        cap.release()
        writer.release()
    
    # Save tracking data to CSV
    if all_tracking_data:
        try:
            import pandas as pd
            df = pd.DataFrame(all_tracking_data)
            df.to_csv(out_csv, index=False)
            print(f"✅ Tracking data saved to {out_csv}")
        except Exception as e:
            print(f"❌ Failed to save CSV: {e}")
    
    # Display results
    print(f"\n✅ Homography calibration demo complete!")
    print(f"Results saved to:")
    print(f"  Video: {out_video}")
    print(f"  CSV: {out_csv}")
    print(f"  Calibration: {calibration_file}")
    print(f"  Total frames processed: {frame_count}")
    print(f"  Total tracking records: {len(all_tracking_data)}")
    
    if args.enable_teams and team_assigner:
        stats = team_assigner.get_team_stats()
        print(f"Team assignments: {stats['team_counts']}")


if __name__ == "__main__":
    main()
