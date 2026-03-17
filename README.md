# Footboard Detector Bot

A Python bot that detects footboard violations in buses using YOLOv8.

## Features

- Detects footboard violations in bus videos
- Processes video files to identify violations
- Saves processed videos with violation annotations

## Requirements

- Python 3.8+
- OpenCV
- Ultralytics YOLOv8
- NumPy

## Installation

1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Download YOLOv8 model (yolov8n.pt)

## Usage

```bash
python bot.py
python detect_video.py
python detect_violators.py
python process_and_save.py
python video_processor.py
```

## Files

- `bot.py` - Main bot functionality
- `detect_video.py` - Video detection module
- `detect_violators.py` - Violator detection
- `process_and_save.py` - Video processing and saving
- `video_processor.py` - Video processing utilities
- `test_bus.mp4` - Sample video for testing

## Model

The project uses YOLOv8n model for object detection. The model file should be placed in the root directory.
