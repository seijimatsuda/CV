"""Team color analysis and assignment for football analysis."""

import cv2
import numpy as np
from sklearn.cluster import KMeans
from typing import Dict, Tuple, List, Optional
from collections import defaultdict


def compute_player_color(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int]:
    """Compute average color from top 40% of bounding box."""
    x1, y1, x2, y2 = bbox
    height = y2 - y1
    top_height = int(height * 0.4)
    top_region = frame[y1:y1 + top_height, x1:x2]
    if top_region.size == 0:
        return (128, 128, 128)
    avg_color = np.mean(top_region, axis=(0, 1))
    return tuple(map(int, avg_color))


class TeamAssigner:
    """Team assignment based on jersey color clustering."""
    
    def __init__(self, update_interval: int = 30, n_clusters: int = 2):
        self.update_interval = update_interval
        self.n_clusters = n_clusters
        self.track_features = defaultdict(list)
        self.team_assignments = {}
        self.team_colors_cache = None
        self.frame_count = 0
        self.team_visual_colors = {0: (0, 255, 0), 1: (255, 0, 0)}
    
    def update_player_color(self, track_id: int, avg_color: Tuple[int, int, int]) -> None:
        """Update color feature for a tracked player."""
        self.track_features[track_id].append(avg_color)
        if len(self.track_features[track_id]) > 10:
            self.track_features[track_id] = self.track_features[track_id][-10:]
    
    def _compute_feature_vectors(self) -> Tuple[List[List[float]], List[int]]:
        """Compute feature vectors for clustering."""
        feature_vectors, active_tracks = [], []
        for track_id, colors in self.track_features.items():
            if len(colors) >= 3:
                avg_bgr = np.mean(colors, axis=0)
                feature_vectors.append(avg_bgr.tolist())
                active_tracks.append(track_id)
        return feature_vectors, active_tracks
    
    def _update_team_assignments(self) -> None:
        """Update team assignments using K-means clustering."""
        feature_vectors, active_tracks = self._compute_feature_vectors()
        if len(feature_vectors) < self.n_clusters:
            return
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(feature_vectors)
        self.team_colors_cache = kmeans.cluster_centers_
        for i, track_id in enumerate(active_tracks):
            self.team_assignments[track_id] = int(cluster_labels[i])
    
    def process_frame(self, frame: np.ndarray, tracking_data: List[Dict]) -> None:
        """Process current frame for team assignment updates."""
        self.frame_count += 1
        
        # Extract colors from current frame for each tracked player
        for track_data in tracking_data:
            if track_data.get('cls_name') == 'person':
                track_id = track_data.get('id')
                if track_id is not None:
                    # Extract bounding box coordinates
                    x1, y1, x2, y2 = track_data['x1'], track_data['y1'], track_data['x2'], track_data['y2']
                    
                    # Compute player color from jersey area
                    try:
                        avg_color = compute_player_color(frame, (x1, y1, x2, y2))
                        self.update_player_color(track_id, avg_color)
                    except Exception as e:
                        # Skip if color extraction fails
                        continue
        
        # Update team assignments periodically
        if self.frame_count % self.update_interval == 0:
            self._update_team_assignments()
    
    def get_team(self, track_id: int) -> Optional[int]:
        """Get team assignment for a track."""
        return self.team_assignments.get(track_id)
    
    def team_colors(self) -> Optional[np.ndarray]:
        """Get current team color cluster centers."""
        return self.team_colors_cache
    
    def colorize_box(self, team_id: int) -> Tuple[int, int, int]:
        """Get visualization color for a team."""
        return self.team_visual_colors.get(team_id, (128, 128, 128))
    
    def get_team_stats(self) -> Dict:
        """Get current team assignment statistics."""
        team_counts = defaultdict(int)
        for team_id in self.team_assignments.values():
            team_counts[team_id] += 1
        return {
            'total_players': len(self.team_assignments),
            'team_counts': dict(team_counts),
            'team_colors': self.team_colors_cache.tolist() if self.team_colors_cache is not None else None
        }
