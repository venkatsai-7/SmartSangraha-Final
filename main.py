import time
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from collections import OrderedDict
from scipy.spatial import distance as dist
from flask import Flask, render_template, Response, jsonify, request
from flask_socketio import SocketIO
import threading
import os
from werkzeug.utils import secure_filename
from prediction import CrowdPredictor

# -------------------------
# Simple Centroid Tracker
# -------------------------
class CentroidTracker:
    def __init__(self, max_disappeared=30, max_distance=50):
        self.next_object_id = 0
        self.objects = OrderedDict()  # object_id -> centroid (x, y)
        self.disappeared = OrderedDict()  # object_id -> disappeared_count
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, centroids):
        if len(centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        if len(self.objects) == 0:
            for c in centroids:
                self.register(c)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        D = dist.cdist(np.array(object_centroids), np.array(centroids))
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        assigned_rows = set()
        assigned_cols = set()

        for r, c in zip(rows, cols):
            if r in assigned_rows or c in assigned_cols:
                continue
            if D[r, c] > self.max_distance:
                continue
            object_id = object_ids[r]
            self.objects[object_id] = centroids[c]
            self.disappeared[object_id] = 0
            assigned_rows.add(r)
            assigned_cols.add(c)

        for row_idx in range(D.shape[0]):
            if row_idx not in assigned_rows:
                object_id = object_ids[row_idx]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

        for col_idx in range(len(centroids)):
            if col_idx not in assigned_cols:
                self.register(centroids[col_idx])

        return self.objects


# -------------------------
# Flask Web Application
# -------------------------
app = Flask(__name__)
app.config['SECRET_KEY'] = 'people_counting_secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# Global variables for video processing (demo video)
current_frame = None
current_count = 0
current_unique_count = 0
current_fps = 0.0
stop_processing = False

# Global variables for uploaded video processing
uploaded_video_path = None
uploaded_frame = None
uploaded_count = 0
uploaded_unique_count = 0
uploaded_fps = 0.0
uploaded_density = 0.0
uploaded_predicted_count = 0
uploaded_prediction_trend = 'stable'
uploaded_cap = None
uploaded_zone = None
uploaded_zone_area = 1.0
uploaded_tracker = None
uploaded_unique_entered_ids = None
uploaded_predictor = None

# Alert variables
ALERT_THRESHOLD = 30  # Example threshold for count-based alert
alert_triggered = False

# Density-based alert (area occupancy inside the polygon)
DENSITY_THRESHOLD = 0.15  # fraction of zone area occupied by bounding boxes (e.g., 0.15 = 15%)
density_alert_triggered = False

# Prediction system for demo video
# Use last 30 seconds of data to predict next 10 minutes (600 seconds)
predictor = CrowdPredictor(history_window=30, prediction_horizon=600)
prediction_critical_threshold = 70  # Critical threshold for predicted count
prediction_alert_triggered = False

# -------------------------
# Config / Model Setup
# -------------------------
MODEL_PATH = "yolov8s.pt"
VIDEO_PATH = "data/gate.mp4"
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
RESIZE_WIDTH = 640
SKIP_FRAMES = 2
CONF_THRESHOLD = 0.35

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load YOLOv8 model
model = YOLO(MODEL_PATH)
model.overrides = {"conf": CONF_THRESHOLD, "iou": 0.45}

# Open video capture
cap = cv2.VideoCapture(VIDEO_PATH)
ret, frame = cap.read()
if not ret:
    print("Error: could not open video file:", VIDEO_PATH)
    cap.release()
    raise SystemExit

h0, w0 = frame.shape[:2]
if RESIZE_WIDTH and RESIZE_WIDTH != w0:
    scale = RESIZE_WIDTH / float(w0)
    RESIZE_DIM = (RESIZE_WIDTH, int(h0 * scale))
else:
    RESIZE_DIM = (w0, h0)

height, width = RESIZE_DIM[1], RESIZE_DIM[0]
# Define polygon zone with configurable margins to make the zone larger
# Use a percentage margin so the polygon scales with frame size
margin_x = int(width * 0.10)   # 10% margin on left/right
margin_y = int(height * 0.10)  # 10% margin on top/bottom
polygon = np.array([
    [margin_x, margin_y],
    [width - margin_x, margin_y],
    [width - margin_x, height - margin_y],
    [margin_x, height - margin_y]
])

zone = sv.PolygonZone(polygon=polygon)
# precompute polygon (zone) area for density calculations
zone_area = float(abs(cv2.contourArea(polygon))) if polygon is not None else 1.0
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator()
tracker = CentroidTracker(max_disappeared=40, max_distance=60)
unique_entered_ids = set()

def process_video():
    global current_frame, current_count, current_unique_count, current_fps
    global alert_triggered, stop_processing, density_alert_triggered, prediction_alert_triggered

    frame_count = 0
    t0 = time.time()

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while not stop_processing:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
            continue

        frame_count += 1
        if SKIP_FRAMES and (frame_count % (SKIP_FRAMES + 1)) != 0:
            continue

        frame_resized = cv2.resize(frame, RESIZE_DIM)
        results = model.predict(frame_resized, classes=[0], conf=CONF_THRESHOLD, verbose=False)
        r = results[0]

        detections = sv.Detections.from_ultralytics(r)

        valid_mask = detections.confidence >= CONF_THRESHOLD
        detections = detections[valid_mask]

        bboxes = detections.xyxy
        centroids = []
        for bb in bboxes:
            x1, y1, x2, y2 = map(int, bb)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            centroids.append((cx, cy))

        objects = tracker.update(centroids)

        detections_inside_mask = zone.trigger(detections=detections)
        detections_in_zone = detections[detections_inside_mask]

        centroids_in_zone = []
        for bb in detections_in_zone.xyxy:
            x1, y1, x2, y2 = map(int, bb)
            centroids_in_zone.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))

        current_ids_in_zone = set()
        for cen in centroids_in_zone:
            min_dist = float("inf")
            matched_id = None
            for obj_id, obj_cent in objects.items():
                d = (obj_cent[0] - cen[0]) ** 2 + (obj_cent[1] - cen[1]) ** 2
                if d < min_dist:
                    min_dist = d
                    matched_id = obj_id
            if matched_id is not None:
                current_ids_in_zone.add(matched_id)
                unique_entered_ids.add(matched_id)

        current_count = len(current_ids_in_zone)
        current_unique_count = len(unique_entered_ids)
        
        # Add data point to predictor
        predictor.add_data_point(current_unique_count)

        # --- Density calculation: total area of bounding boxes inside zone divided by zone area ---
        total_box_area = 0
        for bb in detections_in_zone.xyxy:
            x1, y1, x2, y2 = map(int, bb)
            box_w = max(0, x2 - x1)
            box_h = max(0, y2 - y1)
            total_box_area += box_w * box_h

        density = total_box_area / zone_area if zone_area > 0 else 0.0

        annotated_frame = frame_resized.copy()
        if len(detections_in_zone) > 0:
            boxes = detections_in_zone.xyxy.astype(int)
            confs = detections_in_zone.confidence
            labels = []
            for i, bb in enumerate(boxes):
                cx = int((bb[0] + bb[2]) / 2)
                cy = int((bb[1] + bb[3]) / 2)
                matched_id = None
                min_d = float("inf")
                for oid, cent in objects.items():
                    d = (cent[0] - cx) ** 2 + (cent[1] - cy) ** 2
                    if d < min_d:
                        min_d = d
                        matched_id = oid
                lbl = f"ID:{matched_id} {confs[i]:.2f}" if matched_id is not None else f"P:{i+1}"
                labels.append(lbl)

            annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections_in_zone)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections_in_zone, labels=labels)

        for oid, cent in objects.items():
            cv2.circle(annotated_frame, (int(cent[0]), int(cent[1])), 4, (255, 0, 0), -1)
            cv2.putText(annotated_frame, f"ID:{oid}", (int(cent[0]) - 10, int(cent[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

        cv2.polylines(annotated_frame, [polygon], True, (0, 255, 0), 2)

        elapsed = time.time() - t0
        fps = frame_count / elapsed if elapsed > 0 else 0.0
        current_fps = fps

        cv2.putText(annotated_frame, f"People in zone: {current_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Unique so far: {current_unique_count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        current_frame = annotated_frame

        # Real-time count-based alert check (keeps existing behavior)
        if current_count >= ALERT_THRESHOLD and not alert_triggered:
            alert_triggered = True
            socketio.emit('alert', {
                'level': 'danger',
                'message': f'Crowd threshold breached: {current_count} people detected!'
            })
        elif current_count < ALERT_THRESHOLD:
            alert_triggered = False

        # Density-based alert: emit when occupancy exceeds threshold
        if density >= DENSITY_THRESHOLD and not density_alert_triggered:
            density_alert_triggered = True
            socketio.emit('density_alert', {
                'level': 'danger',
                'message': f'Density threshold breached: occupancy {density:.2%} in zone!',
                'density': round(density, 3)
            })
        elif density < DENSITY_THRESHOLD:
            density_alert_triggered = False

        # Get prediction
        prediction_info = predictor.get_prediction_info()
        predicted_count = prediction_info['predicted_count']
        
        # Check if predicted count exceeds critical threshold
        if predicted_count >= prediction_critical_threshold and not prediction_alert_triggered:
            prediction_alert_triggered = True
            socketio.emit('prediction_alert', {
                'level': 'danger',
                'message': f'⚠️ Critical Prediction: Expected {predicted_count} people in next {int(prediction_info["prediction_horizon_minutes"])} minutes!',
                'predicted_count': predicted_count,
                'prediction_horizon_minutes': int(prediction_info['prediction_horizon_minutes'])
            })
        elif predicted_count < prediction_critical_threshold:
            prediction_alert_triggered = False

        socketio.emit('count_update', {
            'current_count': current_count,
            'unique_count': current_unique_count,
            'fps': round(fps, 2),
            'density': round(density, 3),
            'predicted_count': predicted_count,
            'prediction_trend': prediction_info['trend'],
            'prediction_horizon_minutes': int(prediction_info['prediction_horizon_minutes'])
        })

        time.sleep(0.03)

def process_uploaded_video(resize_dim, polygon):
    global uploaded_frame, uploaded_count, uploaded_unique_count, uploaded_fps, uploaded_density
    global uploaded_predicted_count, uploaded_prediction_trend, uploaded_cap, uploaded_zone, uploaded_zone_area
    global uploaded_tracker, uploaded_unique_entered_ids, uploaded_predictor
    
    if uploaded_cap is None or not uploaded_cap.isOpened():
        return
    
    frame_count = 0
    t0 = time.time()
    uploaded_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    while uploaded_cap is not None and uploaded_cap.isOpened():
        ret, frame = uploaded_cap.read()
        if not ret:
            uploaded_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        frame_count += 1
        if SKIP_FRAMES and (frame_count % (SKIP_FRAMES + 1)) != 0:
            continue
        
        frame_resized = cv2.resize(frame, resize_dim)
        results = model.predict(frame_resized, classes=[0], conf=CONF_THRESHOLD, verbose=False)
        r = results[0]
        
        detections = sv.Detections.from_ultralytics(r)
        valid_mask = detections.confidence >= CONF_THRESHOLD
        detections = detections[valid_mask]
        
        bboxes = detections.xyxy
        centroids = []
        for bb in bboxes:
            x1, y1, x2, y2 = map(int, bb)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            centroids.append((cx, cy))
        
        objects = uploaded_tracker.update(centroids)
        detections_inside_mask = uploaded_zone.trigger(detections=detections)
        detections_in_zone = detections[detections_inside_mask]
        
        centroids_in_zone = []
        for bb in detections_in_zone.xyxy:
            x1, y1, x2, y2 = map(int, bb)
            centroids_in_zone.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
        
        current_ids_in_zone = set()
        for cen in centroids_in_zone:
            min_dist = float("inf")
            matched_id = None
            for obj_id, obj_cent in objects.items():
                d = (obj_cent[0] - cen[0]) ** 2 + (obj_cent[1] - cen[1]) ** 2
                if d < min_dist:
                    min_dist = d
                    matched_id = obj_id
            if matched_id is not None:
                current_ids_in_zone.add(matched_id)
                uploaded_unique_entered_ids.add(matched_id)
        
        uploaded_count = len(current_ids_in_zone)
        uploaded_unique_count = len(uploaded_unique_entered_ids)
        uploaded_predictor.add_data_point(uploaded_unique_count)
        
        total_box_area = 0
        for bb in detections_in_zone.xyxy:
            x1, y1, x2, y2 = map(int, bb)
            box_w = max(0, x2 - x1)
            box_h = max(0, y2 - y1)
            total_box_area += box_w * box_h
        
        uploaded_density = total_box_area / uploaded_zone_area if uploaded_zone_area > 0 else 0.0
        
        annotated_frame = frame_resized.copy()
        if len(detections_in_zone) > 0:
            boxes = detections_in_zone.xyxy.astype(int)
            confs = detections_in_zone.confidence
            labels = []
            for i, bb in enumerate(boxes):
                cx = int((bb[0] + bb[2]) / 2)
                cy = int((bb[1] + bb[3]) / 2)
                matched_id = None
                min_d = float("inf")
                for oid, cent in objects.items():
                    d = (cent[0] - cx) ** 2 + (cent[1] - cy) ** 2
                    if d < min_d:
                        min_d = d
                        matched_id = oid
                lbl = f"ID:{matched_id} {confs[i]:.2f}" if matched_id is not None else f"P:{i+1}"
                labels.append(lbl)
            
            annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections_in_zone)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections_in_zone, labels=labels)
        
        for oid, cent in objects.items():
            cv2.circle(annotated_frame, (int(cent[0]), int(cent[1])), 4, (255, 0, 0), -1)
            cv2.putText(annotated_frame, f"ID:{oid}", (int(cent[0]) - 10, int(cent[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        cv2.polylines(annotated_frame, [polygon], True, (0, 255, 0), 2)
        
        elapsed = time.time() - t0
        fps = frame_count / elapsed if elapsed > 0 else 0.0
        uploaded_fps = fps
        
        cv2.putText(annotated_frame, f"People in zone: {uploaded_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Unique so far: {uploaded_unique_count}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        uploaded_frame = annotated_frame
        
        prediction_info = uploaded_predictor.get_prediction_info()
        uploaded_predicted_count = prediction_info['predicted_count']
        uploaded_prediction_trend = prediction_info['trend']
        
        socketio.emit('uploaded_count_update', {
            'current_count': uploaded_count,
            'unique_count': uploaded_unique_count,
            'fps': round(fps, 2),
            'density': round(uploaded_density, 3),
            'predicted_count': uploaded_predicted_count,
            'prediction_trend': uploaded_prediction_trend,
            'prediction_horizon_minutes': int(prediction_info['prediction_horizon_minutes'])
        })
        
        time.sleep(0.03)

def generate_frames():
    while True:
        if current_frame is not None:
            ret, buffer = cv2.imencode('.jpg', current_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)

def generate_uploaded_frames():
    while True:
        if uploaded_frame is not None:
            ret, buffer = cv2.imencode('.jpg', uploaded_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/uploaded_video_feed')
def uploaded_video_feed():
    return Response(generate_uploaded_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/alerts')
def alerts_page():
    return render_template('alerts.html')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/upload', methods=['POST'])
def upload_file():
    global uploaded_cap, uploaded_video_path, uploaded_tracker, uploaded_unique_entered_ids, uploaded_predictor, uploaded_zone, uploaded_zone_area
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        # Release old video if exists
        if uploaded_cap is not None:
            uploaded_cap.release()
        
        # Initialize uploaded video
        uploaded_cap = cv2.VideoCapture(filepath)
        ret, frame = uploaded_cap.read()
        if not ret:
            return jsonify({'error': 'Could not read uploaded video'}), 400
        
        # Setup uploaded video processing
        h, w = frame.shape[:2]
        if RESIZE_WIDTH and RESIZE_WIDTH != w:
            scale = RESIZE_WIDTH / float(w)
            uploaded_resize_dim = (RESIZE_WIDTH, int(h * scale))
        else:
            uploaded_resize_dim = (w, h)
        
        u_height, u_width = uploaded_resize_dim[1], uploaded_resize_dim[0]
        u_margin_x = int(u_width * 0.10)
        u_margin_y = int(u_height * 0.10)
        u_polygon = np.array([
            [u_margin_x, u_margin_y],
            [u_width - u_margin_x, u_margin_y],
            [u_width - u_margin_x, u_height - u_margin_y],
            [u_margin_x, u_height - u_margin_y]
        ])
        
        uploaded_zone = sv.PolygonZone(polygon=u_polygon)
        uploaded_zone_area = float(abs(cv2.contourArea(u_polygon))) if u_polygon is not None else 1.0
        uploaded_tracker = CentroidTracker(max_disappeared=40, max_distance=60)
        uploaded_unique_entered_ids = set()
        uploaded_predictor = CrowdPredictor(history_window=30, prediction_horizon=600)
        uploaded_video_path = filepath
        
        # Start processing uploaded video in separate thread
        uploaded_processing_thread = threading.Thread(target=process_uploaded_video, args=(uploaded_resize_dim, u_polygon))
        uploaded_processing_thread.daemon = True
        uploaded_processing_thread.start()
        
        return jsonify({'message': 'File uploaded successfully', 'filename': filename}), 200
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/clear_upload', methods=['POST'])
def clear_upload():
    global uploaded_cap, uploaded_frame, uploaded_video_path, uploaded_count, uploaded_unique_count
    global uploaded_tracker, uploaded_unique_entered_ids, uploaded_predictor
    
    if uploaded_cap is not None:
        uploaded_cap.release()
        uploaded_cap = None
    
    uploaded_frame = None
    uploaded_video_path = None
    uploaded_count = 0
    uploaded_unique_count = 0
    uploaded_tracker = None
    uploaded_unique_entered_ids = None
    uploaded_predictor = None
    
    return jsonify({'message': 'Uploaded video cleared'}), 200

@app.route('/api/counts')
def get_counts():
    return jsonify({
        'current_count': current_count,
        'unique_count': current_unique_count,
        'fps': round(current_fps, 2),
        'uploaded_count': uploaded_count,
        'uploaded_unique_count': uploaded_unique_count,
        'uploaded_fps': round(uploaded_fps, 2)
    })

@socketio.on('connect')
def handle_connect():
    print('Client connected')
    socketio.emit('count_update', {
        'current_count': current_count,
        'unique_count': current_unique_count,
        'fps': round(current_fps, 2)
    })

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

if __name__ == '__main__':
    processing_thread = threading.Thread(target=process_video)
    processing_thread.daemon = True
    processing_thread.start()
    print("Starting server on http://localhost:3000")
    socketio.run(app, host='0.0.0.0', port=3000, debug=False)
