#!/usr/bin/env python3
"""Test script to debug homography transformation."""

import numpy as np
import cv2
import json

def test_homography():
    """Test homography transformation with the saved calibration."""
    
    # Load the homography calibration
    with open('outputs/Full Match Tactical Cam UCL UEFA Champions League  24⧸25  2nd Leg - Liverpool vs PSG (11 Mar 2025)_00:00:50-00:05:50_homography.json', 'r') as f:
        calibration = json.load(f)
    
    # Extract homography matrix
    H = np.array(calibration['homography_matrix'])
    print(f"Homography matrix shape: {H.shape}")
    print(f"Homography matrix:\n{H}")
    
    # Test point transformation
    test_point = np.array([[320, 180]], dtype=np.float32)  # Center of 640x360 frame
    print(f"Test point: {test_point}")
    
    # Reshape for perspectiveTransform
    point_reshaped = test_point.reshape(-1, 1, 2)
    print(f"Reshaped point shape: {point_reshaped.shape}")
    print(f"Reshaped point:\n{point_reshaped}")
    
    # Apply transformation
    try:
        transformed = cv2.perspectiveTransform(point_reshaped, H)
        print(f"Transformation successful!")
        print(f"Transformed shape: {transformed.shape}")
        print(f"Transformed content:\n{transformed}")
        
        # Extract coordinates
        if transformed.shape[0] > 0 and transformed.shape[1] > 0:
            x_px = transformed[0][0]
            y_px = transformed[0][1]
            print(f"Extracted coordinates: ({x_px}, {y_px})")
        else:
            print("Transformed array has insufficient dimensions")
            
    except Exception as e:
        print(f"Transformation failed: {e}")

if __name__ == "__main__":
    test_homography()
