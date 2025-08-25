# Football Analysis Project

A comprehensive computer vision pipeline for analyzing football (soccer) videos using YOLO object detection, multi-object tracking, and advanced analytics.

## Features

- **Object Detection**: YOLO-based detection of players and balls
- **Multi-Object Tracking**: ByteTrack algorithm for persistent object IDs
- **Team Assignment**: K-means clustering on jersey colors for team identification
- **Ball Possession**: Track ball ownership and possession changes with visual links
- **Perspective Transform**: Homography calibration for field measurements
- **Performance Metrics**: Speed and distance calculations for players
- **Unified Pipeline**: CLI with feature flags for different analysis modes

## Quickstart

**macOS/Linux:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Windows:**
```bash
py -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage Examples

### Basic Object Detection
```bash
python -m scripts.demo_infer --video "/path/to/video.mp4" --out-dir outputs
```

### Multi-Object Tracking
```bash
python -m scripts.demo_track --video "/path/to/video.mp4" --out-dir outputs
```

### Team Color Analysis
```bash
python -m scripts.demo_team_colors --video "/path/to/video.mp4" --out-dir outputs --update-interval 60
```

### Ball Possession Analysis
```bash
python -m scripts.demo_ball --video "/path/to/video.mp4" --out-dir outputs --max-distance 120 --enable-teams
```

## Output Files

The system generates annotated videos and CSV data files in the `/outputs` directory:

- **Detection**: `{stem}_det.mp4` and `{stem}_det.csv`
- **Tracking**: `{stem}_track.mp4` and `{stem}_track.csv`  
- **Teams**: `{stem}_teams.mp4` and `{stem}_teams.csv`
- **Ball**: `{stem}_ball.mp4` and `{stem}_ball.csv`

## Project Structure

```
football_analysis/
├── src/                    # Core analysis modules
│   ├── io_utils.py        # Video I/O and data export
│   ├── yolo_infer.py      # YOLO object detection
│   ├── tracker.py         # Multi-object tracking (ByteTrack)
│   ├── team_colors.py     # Team assignment by jersey colors
│   ├── ball_assign.py     # Ball detection and possession analysis
│   ├── homography.py      # Perspective transform calibration
│   ├── speed_distance.py  # Speed and distance calculations
│   └── pipeline.py        # Unified CLI pipeline
├── scripts/                # Demo and utility scripts
├── tests/                  # Test suite
├── outputs/                # Generated output files
└── requirements.txt        # Python dependencies
```

## Implementation Status

- ✅ **YOLO Inference** (`src/yolo_infer.py`) - **EXPANDED** Enhanced detection with performance tracking, multiple color schemes, and advanced features
- ✅ **Multi-Object Tracking** (`src/tracker.py`) - ByteTrack integration
- ✅ **Team Assignment** (`src/team_colors.py`) - Jersey color clustering
- ✅ **Ball Detection & Possession** (`src/ball_assign.py`) - Player-ball proximity
- ✅ **Homography Calibration** (`src/homography.py`) - Perspective transform
- ✅ **Speed & Distance** (`src/speed_distance.py`) - **NEW** Player movement metrics with motion compensation
- ❌ **Camera Motion** (`src/camera_motion.py`) - Motion compensation (integrated into speed_distance.py)
- ❌ **Unified Pipeline** (`src/pipeline.py`) - CLI with feature flags
- ❌ **Testing Suite** (`tests/`) - Comprehensive testing

**Expansion Progress: 3/10 modules expanded (30%)**

## Dependencies

- **ultralytics==8.3.55** - YOLO models and inference
- **opencv-python==4.10.0.84** - Computer vision operations
- **numpy==1.26.4** - Numerical computing
- **pandas==2.2.2** - Data manipulation
- **matplotlib==3.9.0** - Plotting and visualization
- **scikit-learn==1.4.2** - Machine learning algorithms
- **supervision==0.23.0** - Computer vision utilities (ByteTrack)

## Implementation Status

- ✅ **Completed (6/10 modules)**: 60%
  - Video I/O utilities
  - YOLO object detection
  - Multi-object tracking with ByteTrack
  - Team assignment by jersey colors
  - Ball detection and possession analysis
  - Demo scripts for core functionality

- ⏳ **Pending (4/10 modules)**: 40%
  - Perspective transform calibration
  - Speed and distance calculations
  - Unified pipeline CLI

## Development

### Code Quality
```bash
black src/          # Code formatting
isort src/          # Import sorting
pytest              # Run tests
```

### Testing
```bash
# Run all tests
pytest

# Test specific module
python -c "import sys; sys.path.insert(0, 'src'); from yolo_infer import YOLOInfer; print('✅ YOLO module working')"
```

## Notes

- **Supervision ByteTrack**: Provides persistent object IDs across frames. See [Supervision documentation](https://supervision.roboflow.com/trackers/) for more details.
- **Team Assignment**: Uses K-means clustering on rolling average BGR colors from jersey regions every N frames.
- **Ball Possession**: Analyzes distance between ball and players to determine possession with configurable threshold (default: 120 pixels).
- **Output Directory**: All generated files are saved to the `/outputs` directory by default.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Enhanced Modules

Several core modules have been expanded with advanced features and comprehensive functionality:

### 🔧 **Enhanced `io_utils.py` (333 lines)**
- **`VideoReader` class**: Progress tracking, frame seeking, error handling
- **`VideoWriter` class**: Multiple codec support, fallback handling, quality control
- **Enhanced error handling**: Comprehensive validation and logging
- **Progress tracking**: Frame counting and percentage calculations
- **Multiple codec support**: Automatic fallback to mp4v if preferred codec fails
- **Video validation**: Comprehensive file validation before processing
- **Metadata support**: Timestamps and statistics in CSV exports
- **Context managers**: Proper resource cleanup with `with` statements

### 🚀 **Enhanced `yolo_infer.py` (228 lines)**
- **Performance tracking**: Inference time monitoring and statistics
- **Enhanced configuration**: NMS thresholds, device selection, max detections
- **Multiple color schemes**: Class-based, confidence-based, and random colors
- **Advanced visualization**: Configurable bounding box and label display
- **Frame range processing**: Start/end frame selection
- **Individual frame saving**: Option to save annotated frames
- **Progress reporting**: Real-time processing status
- **Comprehensive statistics**: Processing time, FPS, detection counts
- **Error handling**: Robust error handling and recovery

### 🏃 **Enhanced `speed_distance.py` (470 lines)**
- **Motion compensation**: Camera motion estimation using optical flow
- **Speed estimation**: Real-time player speed calculation in m/s
- **Distance tracking**: Accumulated distance covered by each player
- **Field coordinates**: Homography-based conversion to real-world meters
- **Acceleration analysis**: Player acceleration and deceleration metrics
- **Robust tracking**: Feature detection and optical flow analysis
- **Performance metrics**: Comprehensive speed and distance statistics
- **Visualization**: Speed and distance overlay on video frames

## License

This project is licensed under the MIT License - see the LICENSE file for details.

