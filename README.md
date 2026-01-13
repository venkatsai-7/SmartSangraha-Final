# Real-Time Crowd Monitoring System

## Features
- Detects people in video streams using YOLOv8
- Tracks people IDs and estimates population density in polygon zones
- Configurable density thresholds per zone
- Emits real-time alerts via Socket.IO when density exceeds threshold
- Responsive dashboard UI with live video, counts, density, and alert banners/sounds

## Customization
- **Thresholds:** Edit `alerts.py` or pass config to set per-zone density thresholds
- **Polygon zones:** Edit zone coordinates in `main.py` or config
- **Alert sounds:** Change audio file in `templates/index.html` and `templates/alerts.html`
python -m pip install opencv-python
## How to Run
1. Install requirements:
   ```powershell
   python -m pip install -r requirements.txt
   ```
2. Start the server:
   ```powershell
   python main.py
   ```
3. Open dashboard: [http://localhost:3000](http://localhost:3000)
4. Open alerts page: [http://localhost:3000/alerts](http://localhost:3000)

## Code Structure
- `main.py`: App entry, video loop, websocket, REST endpoints
- `detection.py`: YOLOv8 detection logic
- `tracking.py`: Centroid tracking logic
- `alerts.py`: Zone density threshold and alert logic
- `templates/`: Frontend HTML/CSS/JS

## Comments
Major code blocks are commented for clarity. See each module for details.
"# Smart-Sangraha" 
