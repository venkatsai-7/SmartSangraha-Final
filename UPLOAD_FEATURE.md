# Video Upload Feature - Model Integration

## Overview
The upload button is now fully integrated with the YOLOv8 model. When you upload a video, it automatically runs through the same crowd detection and tracking pipeline as the demo video.

## How It Works

### 1. Upload Process
When you click the **"📁 Upload Video"** button and select a video file:

1. **File Validation**: The system checks if the file is a valid video format (mp4, avi, mov, mkv, flv, wmv)
2. **File Storage**: The video is saved to the `uploads/` directory
3. **Video Capture**: OpenCV `cv2.VideoCapture` opens the uploaded video
4. **Model Initialization**: The same YOLOv8 model (`yolov8s.pt`) is used for detection

### 2. Model Processing
The uploaded video goes through the exact same processing pipeline as the demo video:

```python
# Detection with YOLOv8
results = model.predict(frame_resized, classes=[0], conf=CONF_THRESHOLD, verbose=False)

# Tracking with CentroidTracker
objects = uploaded_tracker.update(centroids)

# Prediction with CrowdPredictor
uploaded_predictor.add_data_point(uploaded_unique_count)
```

### 3. Features Applied to Uploaded Video

#### ✅ Person Detection
- YOLOv8 model detects all people in each frame
- Confidence threshold: 0.35 (same as demo)
- Class filter: only "person" class (class=0)

#### ✅ Object Tracking
- Each person gets a unique ID
- Tracks movement across frames
- Handles disappeared objects (max 40 frames)

#### ✅ Zone-based Counting
- Polygon zone defined automatically based on frame size
- Counts people inside the zone
- Tracks unique people who entered

#### ✅ Crowd Prediction
- Uses last 30 seconds of data
- Predicts crowd in next 10 minutes
- Shows trend (increasing/decreasing/stable)

#### ✅ Density Calculation
- Calculates area occupancy
- Shows density percentage
- Triggers alerts on thresholds

#### ✅ Real-time Stats
- Current people count in zone
- Unique people count (total)
- Processing FPS
- Predicted count with trend

### 4. Dual Video Processing

Both videos run simultaneously:

| Feature | Demo Video (Left) | Uploaded Video (Right) |
|---------|-------------------|------------------------|
| Video Source | `data/gate.mp4` | User uploaded file |
| Model | YOLOv8s | YOLOv8s (same model) |
| Detection | ✅ | ✅ |
| Tracking | ✅ | ✅ |
| Prediction | ✅ | ✅ |
| Alerts | ✅ | ✅ |
| Stats Display | Separate | Separate |

### 5. Technical Details

#### Backend (`main.py`)
- **Function**: `process_uploaded_video(resize_dim, polygon)`
  - Runs in separate daemon thread
  - Loops video automatically
  - Emits stats via Socket.IO event: `uploaded_count_update`

#### Model Configuration
```python
MODEL_PATH = "yolov8s.pt"
CONF_THRESHOLD = 0.35  # 35% confidence
SKIP_FRAMES = 2        # Process every 3rd frame
RESIZE_WIDTH = 640     # Resize to 640px width
```

#### Detection Pipeline
```
1. Read frame → 2. Resize → 3. YOLOv8 detection → 
4. Filter by confidence → 5. Track centroids → 
6. Check zone → 7. Count unique IDs → 
8. Calculate prediction → 9. Display results
```

## Usage

### Upload a Video
1. Click **"📁 Upload Video"** button
2. Select a video file (mp4, avi, mov, mkv, flv, wmv)
3. Wait for upload (few seconds)
4. Video automatically starts processing with the model
5. Stats update in real-time on the right column

### Clear Video
1. Click **"🗑️ Clear"** button
2. Uploaded video stops processing
3. Stats reset to zero
4. Upload a new video anytime

## File Locations

- **Uploaded videos**: `uploads/` directory
- **Model weights**: `yolov8s.pt` (root directory)
- **Demo video**: `data/gate.mp4`

## Performance

- Both videos process independently
- Each video processes ~20-30 FPS (depends on CPU/GPU)
- Model is shared between both videos (no duplication)
- Memory efficient (frames processed in real-time, not stored)

## Troubleshooting

### Video not processing?
- Check terminal for errors
- Ensure video format is supported
- Try a different video file

### Low FPS?
- Model is processing both videos simultaneously
- Reduce SKIP_FRAMES for faster processing
- Use GPU for better performance

### Stats not updating?
- Check browser console for WebSocket errors
- Refresh the page
- Ensure Flask-SocketIO is running

## Code References

### Upload Endpoint
```python
@app.route('/upload', methods=['POST'])
def upload_file():
    # Handles file upload
    # Initializes video capture
    # Starts processing thread
```

### Processing Function
```python
def process_uploaded_video(resize_dim, polygon):
    # Main processing loop
    # YOLOv8 detection
    # Tracking & prediction
    # Emits real-time stats
```

### Video Feed Endpoint
```python
@app.route('/uploaded_video_feed')
def uploaded_video_feed():
    # Streams processed frames
    # Shows bounding boxes
    # Shows person IDs
```

## Summary

✅ **Upload button redirects video to model processing**
✅ **Same YOLOv8 model used for both videos**
✅ **All features work on uploaded video**
✅ **Real-time processing and stats**
✅ **Clear button to reset and upload new video**

The upload feature is fully integrated with the crowd detection model!
