# Simple Violence Detection Scripts

## Files Created:
1. `video_detection.py` - For processing video files
2. `camera_detection.py` - For real-time camera detection

## Usage:

### Video File Detection:
```bash
python video_detection.py --video path/to/your/video.mp4
```

Example:
```bash
python video_detection.py --video test_video.mp4
```

### Real-time Camera Detection:
```bash
python camera_detection.py
```

Or specify camera index:
```bash
python camera_detection.py --camera 0
```

## Controls:
- Press 'q' to quit
- Press 's' to show statistics (camera detection only)

## Requirements:
Make sure you have installed:
```bash
pip install tensorflow opencv-python numpy
```

## Model:
Both scripts expect the model file at `model/violence_model.h5`. If your model is elsewhere, use:
```bash
python video_detection.py --video your_video.mp4 --model path/to/your/model.h5
python camera_detection.py --model path/to/your/model.h5
```

## Output:
- Green text = Normal behavior
- Red text = Violence detected
- Red border around frame = Violence warning (camera only)
- Statistics shown in console