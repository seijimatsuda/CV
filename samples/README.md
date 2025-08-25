# Sample Videos for Testing

This directory is for storing sample soccer video clips that you can use to test the football analysis pipeline.

## Usage

1. **Move your soccer clips here**: Copy your 2-minute soccer match clips into this directory
2. **Test the pipeline**: Use the clips to verify that all features are working correctly
3. **Keep file sizes manageable**: For testing, clips of 1-3 minutes are ideal

## Recommended File Structure

```
samples/
├── README.md
├── clip1.mp4          # Your first soccer clip
├── clip2.mp4          # Your second soccer clip
└── ...
```

## Testing Commands

Once you have clips in this directory, you can test the pipeline with:

```bash
# Basic detection only
python -m src.pipeline --video samples/clip1.mp4 --out-dir outputs

# With tracking
python -m src.pipeline --video samples/clip1.mp4 --track --out-dir outputs

# Full analysis (all features)
python -m src.pipeline --video samples/clip1.mp4 --track --teams --ball --homography --speed --out-dir outputs

# Quick test with limited frames
python -m src.pipeline --video samples/clip1.mp4 --track --teams --max-frames 300 --out-dir outputs
```

## Notes

- Video files in this directory are ignored by git (see `.gitignore`)
- Output files will be written to the `outputs/` directory
- For homography calibration, you'll need to click on field corners when prompted
- Start with simple features and gradually enable more complex ones
