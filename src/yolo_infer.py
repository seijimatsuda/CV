"""Enhanced YOLO object detection for football video analysis."""

import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Dict, Tuple, Optional, Union
import logging
from pathlib import Path
import time
import os
from io_utils import VideoReader, VideoWriter, save_detections_to_csv, validate_video_file

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set environment variable to suppress ultralytics output
os.environ['ULTRALYTICS_VERBOSE'] = 'False'


class YOLOInfer:
    """Enhanced YOLO-based object detector for football video analysis."""
    
    def __init__(self, model_name: str = "yolov8n.pt", classes: Optional[List[int]] = None,
                 confidence_threshold: float = 0.3, nms_threshold: float = 0.5,
                 device: str = "auto", max_detections: int = 100):
        """
        Initialize YOLO detector with enhanced configuration.
        
        Args:
            model_name: Path to YOLO model file
            classes: List of class IDs to detect (None for all)
            confidence_threshold: Minimum confidence for detections
            nms_threshold: Non-maximum suppression threshold
            device: Device to run inference on ('cpu', 'cuda', 'auto')
            max_detections: Maximum number of detections per frame
        """
        self.model_name = model_name
        self.classes = classes or [0, 32]  # person (0) and sports ball (32)
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.device = device
        self.max_detections = max_detections
        
        # Set environment variable to suppress ultralytics output
        os.environ['ULTRALYTICS_VERBOSE'] = 'False'
        
        # Class names mapping
        self.class_names = {
            0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
            5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
            10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
            14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep",
            19: "cow", 20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe",
            24: "backpack", 25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase",
            29: "frisbee", 30: "skis", 31: "snowboard", 32: "sports ball",
            33: "kite", 34: "baseball bat", 35: "baseball glove", 36: "skateboard",
            37: "surfboard", 38: "tennis racket", 39: "bottle", 40: "wine glass"
        }
        
        # Performance tracking
        self.inference_times = []
        self.total_frames_processed = 0
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load YOLO model with error handling."""
        try:
            logger.info(f"Loading YOLO model: {self.model_name}")
            self.model = YOLO(self.model_name)
            
            # Set device
            if self.device == "auto":
                self.device = "cuda" if self.model.device.type == "cuda" else "cpu"
            else:
                self.model.to(self.device)
            
            logger.info(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise RuntimeError(f"Model loading failed: {e}")
    
    def detect_frame(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in a single frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of detection dictionaries
        """
        try:
            # Completely suppress YOLO output
            import os
            import sys
            from contextlib import redirect_stdout, redirect_stderr
            import logging
            
            # Set environment variable to suppress ultralytics output
            os.environ['ULTRALYTICS_VERBOSE'] = 'False'
            
            # Set ultralytics logging to ERROR only
            logging.getLogger("ultralytics").setLevel(logging.ERROR)
            
            with open(os.devnull, 'w') as fnull:
                with redirect_stdout(fnull), redirect_stderr(fnull):
                    results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            
            detections = []
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    detection = {
                        'cls_id': int(box.cls[0]),
                        'cls_name': self.model.names[int(box.cls[0])],
                        'conf': float(box.conf[0]),
                        'x1': float(box.xyxy[0][0]),
                        'y1': float(box.xyxy[0][1]),
                        'x2': float(box.xyxy[0][2]),
                        'y2': float(box.xyxy[0][3]),
                        'width': float(box.xyxy[0][2] - box.xyxy[0][0]),
                        'height': float(box.xyxy[0][3] - box.xyxy[0][1]),
                        'area': float((box.xyxy[0][2] - box.xyxy[0][0]) * (box.xyxy[0][3] - box.xyxy[0][1])),
                        'center_x': float((box.xyxy[0][0] + box.xyxy[0][2]) / 2),
                        'center_y': float((box.xyxy[0][1] + box.xyxy[0][3]) / 2)
                    }
                    detections.append(detection)
            
            return detections
            
        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            return []
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict], 
                       show_confidence: bool = True, show_class: bool = True,
                       show_bbox: bool = True, color_scheme: str = "class") -> np.ndarray:
        """
        Draw detection bounding boxes and labels on frame with enhanced visualization.
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            show_confidence: Whether to show confidence scores
            show_class: Whether to show class names
            show_bbox: Whether to show bounding boxes
            color_scheme: Color scheme ('class', 'confidence', 'random')
            
        Returns:
            Annotated frame
        """
        if frame is None or detections is None:
            return frame
        
        annotated_frame = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['x1'], det['y1'], det['x2'], det['y2']
            cls_name = det['cls_name']
            conf = det['conf']
            
            # Determine color based on scheme
            if color_scheme == "class":
                color = self._get_class_color(cls_name)
            elif color_scheme == "confidence":
                color = self._get_confidence_color(conf)
            else:  # random
                color = self._get_random_color(cls_name)
            
            # Draw bounding box
            if show_bbox:
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            label_parts = []
            if show_class:
                label_parts.append(cls_name)
            if show_confidence:
                label_parts.append(f"{conf:.2f}")
            
            if label_parts:
                label = " ".join(label_parts)
                
                # Calculate label position and size
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                
                # Draw label background
                cv2.rectangle(annotated_frame, 
                             (x1, y1 - label_size[1] - 10),
                             (x1 + label_size[0], y1), color, -1)
                
                # Draw label text
                cv2.putText(annotated_frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return annotated_frame
    
    def _get_class_color(self, cls_name: str) -> Tuple[int, int, int]:
        """Get color for specific class."""
        color_map = {
            "person": (0, 255, 0),      # Green
            "sports ball": (255, 0, 0),  # Blue
            "car": (0, 0, 255),          # Red
            "bicycle": (255, 255, 0),    # Cyan
            "motorcycle": (255, 0, 255), # Magenta
        }
        return color_map.get(cls_name, (128, 128, 128))  # Gray for unknown classes
    
    def _get_confidence_color(self, confidence: float) -> Tuple[int, int, int]:
        """Get color based on confidence level."""
        if confidence >= 0.8:
            return (0, 255, 0)      # Green for high confidence
        elif confidence >= 0.6:
            return (0, 255, 255)    # Yellow for medium confidence
        else:
            return (0, 0, 255)      # Red for low confidence
    
    def _get_random_color(self, seed: str) -> Tuple[int, int, int]:
        """Get consistent random color based on class name."""
        import hashlib
        hash_val = int(hashlib.md5(seed.encode()).hexdigest(), 16)
        return (hash_val % 256, (hash_val >> 8) % 256, (hash_val >> 16) % 256)
    
    def run_video(self, input_path: str, out_video_path: str, out_csv_path: str,
                  start_frame: int = 0, end_frame: Optional[int] = None,
                  show_progress: bool = True, save_frames: bool = False,
                  output_dir: str = "outputs") -> Dict:
        """
        Process video file with enhanced features and save annotated video and detection CSV.
        
        Args:
            input_path: Path to input video
            out_video_path: Path for output video
            out_csv_path: Path for output CSV
            start_frame: Starting frame number
            end_frame: Ending frame number (None for all frames)
            show_progress: Whether to show progress information
            save_frames: Whether to save individual frames
            output_dir: Directory for frame outputs
            
        Returns:
            Dictionary with processing statistics
        """
        # Validate input video
        is_valid, error_msg = validate_video_file(input_path)
        if not is_valid:
            raise RuntimeError(f"Invalid video file: {error_msg}")
        
        logger.info(f"Starting video processing: {input_path}")
        logger.info(f"Output video: {out_video_path}")
        logger.info(f"Output CSV: {out_csv_path}")
        
        # Initialize video reader and writer
        try:
            reader = VideoReader(input_path)
            writer = VideoWriter(out_video_path, reader.fps, (reader.width, reader.height))
        except Exception as e:
            logger.error(f"Failed to initialize video I/O: {e}")
            raise
        
        # Seek to start frame if specified
        if start_frame > 0:
            if not reader.seek_frame(start_frame):
                logger.warning(f"Could not seek to frame {start_frame}, starting from beginning")
                start_frame = 0
        
        # Process frames
        frame_idx = start_frame
        all_detections = []
        processing_stats = {
            'total_frames': 0,
            'processed_frames': 0,
            'total_detections': 0,
            'detections_per_frame': [],
            'processing_time': 0,
            'fps': reader.fps,
            'resolution': (reader.width, reader.height)
        }
        
        start_time = time.time()
        
        try:
            while True:
                # Check end frame condition
                if end_frame is not None and frame_idx >= end_frame:
                    break
                
                # Read frame
                frame = reader.read_frame()
                if frame is None:
                    break
                
                # Process frame
                detections = self.detect_frame(frame)
                
                # Add frame information
                for det in detections:
                    det['frame'] = frame_idx
                    all_detections.append(det)
                
                # Track statistics
                processing_stats['total_frames'] += 1
                processing_stats['total_detections'] += len(detections)
                processing_stats['detections_per_frame'].append(len(detections))
                
                # Draw detections and write frame
                annotated_frame = self.draw_detections(frame, detections)
                writer.write_frame(annotated_frame)
                
                # Save individual frames if requested
                if save_frames:
                    frame_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
                    cv2.imwrite(frame_path, annotated_frame)
                
                # Progress reporting
                if show_progress and frame_idx % 30 == 0:
                    progress = reader.get_progress()
                    logger.info(f"Processed {frame_idx} frames ({progress:.1f}%) - "
                              f"Detections: {len(detections)}")
                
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
        processing_stats['processed_frames'] = frame_idx - start_frame
        processing_stats['avg_detections_per_frame'] = (
            processing_stats['total_detections'] / processing_stats['processed_frames']
            if processing_stats['processed_frames'] > 0 else 0
        )
        processing_stats['avg_inference_time'] = (
            np.mean(self.inference_times) if self.inference_times else 0
        )
        
        # Save detections to CSV
        if all_detections:
            success = save_detections_to_csv(all_detections, out_csv_path)
            if not success:
                logger.warning("Failed to save detections CSV")
        
        # Log completion
        logger.info(f"Video processing complete:")
        logger.info(f"  Total frames: {processing_stats['processed_frames']}")
        logger.info(f"  Total detections: {processing_stats['total_detections']}")
        logger.info(f"  Processing time: {processing_stats['processing_time']:.2f}s")
        logger.info(f"  Average FPS: {processing_stats['processed_frames'] / processing_stats['processing_time']:.2f}")
        
        return processing_stats
    
    def get_performance_stats(self) -> Dict:
        """Get performance statistics."""
        return {
            'total_frames_processed': self.total_frames_processed,
            'average_inference_time': np.mean(self.inference_times) if self.inference_times else 0,
            'min_inference_time': np.min(self.inference_times) if self.inference_times else 0,
            'max_inference_time': np.max(self.inference_times) if self.inference_times else 0,
            'total_inference_time': np.sum(self.inference_times),
            'model_name': self.model_name,
            'device': self.device
        }
    
    def reset_stats(self):
        """Reset performance statistics."""
        self.inference_times = []
        self.total_frames_processed = 0


def process_video_detections(input_path: str, output_dir: str = "outputs",
                           model_name: str = "yolov8n.pt", confidence_threshold: float = 0.3,
                           classes: Optional[List[int]] = None, start_frame: int = 0,
                           end_frame: Optional[int] = None) -> Dict:
    """
    Convenience function to process video with default settings.
    
    Args:
        input_path: Path to input video
        output_dir: Output directory
        model_name: YOLO model to use
        confidence_threshold: Detection confidence threshold
        classes: Classes to detect
        start_frame: Starting frame
        end_frame: Ending frame
        
    Returns:
        Processing statistics
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate output paths
    video_name = Path(input_path).stem
    out_video = os.path.join(output_dir, f"{video_name}_det.mp4")
    out_csv = os.path.join(output_dir, f"{video_name}_det.csv")
    
    # Create detector and process video
    detector = YOLOInfer(
        model_name=model_name,
        classes=classes,
        confidence_threshold=confidence_threshold
    )
    
    return detector.run_video(
        input_path=input_path,
        out_video_path=out_video,
        out_csv_path=out_csv,
        start_frame=start_frame,
        end_frame=end_frame
    )
