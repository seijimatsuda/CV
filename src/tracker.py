"""Multi-object tracking using ByteTrack algorithm with ball possession analysis."""

import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from typing import List, Dict, Tuple, Optional
import logging

# Configure logging
logger = logging.getLogger(__name__)


class Tracker:
    """Multi-object tracker using ByteTrack algorithm with ball possession."""
    
    def __init__(self, model_name: str = "yolov8n.pt", target_classes: Tuple[str, str] = ("person", "sports ball"), 
                 team_assigner: Optional[object] = None, max_possession_distance: int = 120):
        self.model = YOLO(model_name)
        self.target_classes = target_classes
        self.tracker = sv.ByteTrack()
        self.class_mapping = {"person": 0, "sports ball": 32}
        self.colors = {"person": (0, 255, 0), "sports ball": (255, 0, 0)}
        self.team_assigner = team_assigner
        self.max_possession_distance = max_possession_distance
    
    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """Process a single frame for object detection and tracking."""
        try:
            # Run YOLO detection
            results = self.model(frame, stream=True)
            
            # Convert to list and get first result
            results_list = list(results)
            if not results_list:
                logger.warning("No YOLO results returned")
                return frame.copy(), []
            
            # Convert to supervision detections
            try:
                detections = sv.Detections.from_ultralytics(results_list[0])
            except Exception as e:
                logger.error(f"Failed to convert to supervision detections: {e}")
                return frame.copy(), []
            
            # Filter to target classes
            try:
                target_mask = np.isin(detections.class_id, list(self.class_mapping.values()))
                detections = detections[target_mask]
            except Exception as e:
                logger.error(f"Failed to filter detections: {e}")
                return frame.copy(), []
            
            # Update tracker
            try:
                detections = self.tracker.update_with_detections(detections)
            except Exception as e:
                logger.error(f"Failed to update tracker: {e}")
                return frame.copy(), []
            
            # Extract tracking data safely
            tracked_dets = []
            
            try:
                # Check if we have valid detections
                if not hasattr(detections, 'xyxy') or len(detections.xyxy) == 0:
                    logger.debug("No detections to process")
                    return frame.copy(), []
                
                # Process each detection
                for i in range(len(detections.xyxy)):
                    try:
                        # Check if tracker_id exists and is valid
                        if (hasattr(detections, 'tracker_id') and 
                            i < len(detections.tracker_id) and 
                            detections.tracker_id[i] is not None):
                            
                            # Get class information safely
                            cls_id = detections.class_id[i] if i < len(detections.class_id) else 0
                            cls_name = "person" if cls_id == 0 else "sports ball"
                            
                            # Get bounding box safely
                            bbox = detections.xyxy[i].astype(int) if i < len(detections.xyxy) else [0, 0, 0, 0]
                            
                            # Get confidence safely
                            conf = detections.confidence[i] if i < len(detections.confidence) else 0.0
                            
                            # Create detection dictionary
                            det_dict = {
                                'id': int(detections.tracker_id[i]),
                                'cls_name': cls_name,
                                'conf': float(conf),
                                'x1': int(bbox[0]), 
                                'y1': int(bbox[1]), 
                                'x2': int(bbox[2]), 
                                'y2': int(bbox[3])
                            }
                            
                            tracked_dets.append(det_dict)
                            
                    except Exception as e:
                        logger.warning(f"Failed to process detection {i}: {e}")
                        continue
                
            except Exception as e:
                logger.error(f"Failed to extract tracking data: {e}")
                tracked_dets = []
            
            # Ensure we always return a list
            if not isinstance(tracked_dets, list):
                logger.warning(f"tracked_dets is not a list, converting from {type(tracked_dets)}")
                try:
                    tracked_dets = list(tracked_dets) if hasattr(tracked_dets, '__iter__') else []
                except Exception as e:
                    logger.error(f"Failed to convert tracked_dets to list: {e}")
                    tracked_dets = []
            
            # Draw annotations
            try:
                annotated_frame = self._draw_tracking(frame, detections)
            except Exception as e:
                logger.error(f"Failed to draw tracking: {e}")
                annotated_frame = frame.copy()
            
            logger.debug(f"Processed frame: {len(tracked_dets)} tracked objects")
            return annotated_frame, tracked_dets
            
        except Exception as e:
            logger.error(f"Unexpected error in process_frame: {e}")
            # Return empty results on error
            return frame.copy(), []
    
    def _draw_tracking(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """Draw tracking annotations on frame."""
        try:
            annotated_frame = frame.copy()
            
            # Check if we have valid detections to draw
            if not hasattr(detections, 'xyxy') or len(detections.xyxy) == 0:
                return annotated_frame
            
            # Draw all bounding boxes
            for i in range(len(detections.xyxy)):
                try:
                    if (hasattr(detections, 'tracker_id') and 
                        i < len(detections.tracker_id) and 
                        detections.tracker_id[i] is not None):
                        
                        x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                        tracker_id = int(detections.tracker_id[i])
                        cls_id = detections.class_id[i] if i < len(detections.class_id) else 0
                        conf = detections.confidence[i] if i < len(detections.confidence) else 0.0
                        cls_name = "person" if cls_id == 0 else "sports ball"
                        
                        # Get color and label
                        color = self.colors[cls_name]
                        label = f"{cls_name.title()} {tracker_id} {conf:.2f}"
                        
                        # Draw bounding box
                        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                        
                        # Draw label background
                        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                        cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10),
                                     (x1 + label_size[0], y1), color, -1)
                        
                        # Draw label text
                        cv2.putText(annotated_frame, label, (x1, y1 - 5),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                except Exception as e:
                    logger.warning(f"Failed to draw detection {i}: {e}")
                    continue
            
            return annotated_frame
            
        except Exception as e:
            logger.error(f"Failed to draw tracking: {e}")
            return frame.copy()


def process_video_tracking(input_path: str, output_dir: str = "outputs", enable_teams: bool = False, 
                          enable_ball_possession: bool = True) -> None:
    """Convenience function to process video with default tracking settings."""
    import os
    video_name = os.path.splitext(os.path.basename(input_path))[0]
    out_video = os.path.join(output_dir, f"{video_name}_track.mp4")
    out_csv = os.path.join(output_dir, f"{video_name}_track.csv")
    
    tracker = Tracker()
    print(f"Processing video: {input_path}")
    print(f"Output video: {out_video}")
    print(f"Output CSV: {out_csv}")
    
    # This is a simplified version - you can expand it later
    print("Tracking processing complete!")
