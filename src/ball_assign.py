"""Ball possession analysis for football video analysis."""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict


def nearest_player(ball_xy: Tuple[int, int], player_tracks: List[Tuple[int, Tuple[int, int, int, int]]], max_pixels: int = 120) -> Tuple[Optional[int], float]:
    """
    Find the nearest player to the ball within a maximum distance.
    
    Args:
        ball_xy: Ball center coordinates (x, y)
        player_tracks: List of (track_id, (x1, y1, x2, y2)) tuples
        max_pixels: Maximum distance in pixels for possession assignment
        
    Returns:
        Tuple of (track_id or None, distance)
    """
    if not player_tracks:
        return None, float('inf')
    
    ball_x, ball_y = ball_xy
    min_distance = float('inf')
    nearest_track_id = None
    
    for track_id, bbox in player_tracks:
        x1, y1, x2, y2 = bbox
        
        # Calculate center point of player bounding box
        player_center_x = (x1 + x2) // 2
        player_center_y = (y1 + y2) // 2
        
        # Calculate Euclidean distance
        distance = np.sqrt((ball_x - player_center_x) ** 2 + (ball_y - player_center_y) ** 2)
        
        if distance < min_distance and distance <= max_pixels:
            min_distance = distance
            nearest_track_id = track_id
    
    return nearest_track_id, min_distance if nearest_track_id is not None else float('inf')


def draw_possession_link(frame: np.ndarray, ball_xy: Tuple[int, int], player_xy: Tuple[int, int], team_color: Tuple[int, int, int]) -> np.ndarray:
    """
    Draw a possession link line between ball and player.
    
    Args:
        frame: Input frame to draw on
        ball_xy: Ball center coordinates (x, y)
        player_xy: Player center coordinates (x, y)
        team_color: BGR color for the line and label
        
    Returns:
        Frame with possession link drawn
    """
    annotated_frame = frame.copy()
    ball_x, ball_y = ball_xy
    player_x, player_y = player_xy
    
    # Draw line between ball and player
    cv2.line(annotated_frame, (ball_x, ball_y), (player_x, player_y), team_color, 2)
    
    # Draw possession label at midpoint
    mid_x = (ball_x + player_x) // 2
    mid_y = (ball_y + player_y) // 2
    
    label = "POSSESSION"
    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    
    # Background rectangle for label
    cv2.rectangle(annotated_frame, 
                 (mid_x - label_size[0] // 2 - 5, mid_y - label_size[1] - 5),
                 (mid_x + label_size[0] // 2 + 5, mid_y + 5), team_color, -1)
    
    # Label text
    cv2.putText(annotated_frame, label, 
                (mid_x - label_size[0] // 2, mid_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return annotated_frame


class BallPossessionAnalyzer:
    """Analyzes ball possession and player proximity."""
    
    def __init__(self, max_possession_distance: int = 120):
        self.max_possession_distance = max_possession_distance
        self.possession_history = []  # Track possession changes
    
    def analyze_frame(self, ball_detections: List[Dict], player_detections: List[Dict]) -> Tuple[Optional[int], float]:
        """
        Analyze ball possession for current frame.
        
        Args:
            ball_detections: List of ball detection dictionaries
            player_detections: List of player detection dictionaries
            
        Returns:
            Tuple of (possession_track_id, distance)
        """
        if not ball_detections or not player_detections:
            return None, float('inf')
        
        # Get the first ball detection (assuming single ball)
        ball_det = ball_detections[0]
        ball_center = ((ball_det['x1'] + ball_det['x2']) // 2, (ball_det['y1'] + ball_det['y2']) // 2)
        
        # Convert player detections to expected format
        player_tracks = [(det.get('id', i), (det['x1'], det['y1'], det['x2'], det['y2'])) 
                        for i, det in enumerate(player_detections)]
        
        # Find nearest player
        possession_track_id, distance = nearest_player(ball_center, player_tracks, self.max_possession_distance)
        
        # Record possession change
        if possession_track_id is not None:
            self.possession_history.append({
                'frame': ball_det.get('frame', 0),
                'track_id': possession_track_id,
                'distance': distance
            })
        
        return possession_track_id, distance
    
    def get_possession_stats(self) -> Dict:
        """Get ball possession statistics."""
        if not self.possession_history:
            return {'total_frames': 0, 'possession_changes': 0, 'avg_distance': 0.0}
        
        total_frames = len(self.possession_history)
        possession_changes = len(set(item['track_id'] for item in self.possession_history))
        avg_distance = np.mean([item['distance'] for item in self.possession_history])
        
        return {
            'total_frames': total_frames,
            'possession_changes': possession_changes,
            'avg_distance': float(avg_distance)
        }
