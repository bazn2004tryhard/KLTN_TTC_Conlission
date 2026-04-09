import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import tempfile

# --- CẤU HÌNH GIAO DIỆN ---
st.set_page_config(page_title="ADAS Safety System", layout="wide")
st.title("🚗 Hệ thống Cảnh báo Va chạm chuẩn ADAS (KLTN)")

# --- KHỞI TẠO MODEL & TRACKER ---
@st.cache_resource
def load_models():
    # Thay bằng đường dẫn file .pt của bạn
    model = YOLO("weights/best.pt") 
    tracker = DeepSort(max_age=20, n_init=3, nms_max_overlap=0.5)
    return model, tracker

model, tracker = load_models()

# --- THÔNG SỐ LOGIC (GIỮ NGUYÊN TỪ CODE CỦA BẠN) ---
FOCAL_LENGTH_PX = 850 
REAL_WIDTHS = {0: 2.5, 1: 1.8, 2: 0.7, 3: 2.6} # Bus, Car, Motor, Truck
CLASS_NAMES = {0: "Bus", 1: "Car", 2: "Motor", 3: "Truck"}
TTC_DANGER = 2.5   
TTC_WARNING = 4.0  
DIST_DANGER = 5.0  

# --- SIDEBAR ---
uploaded_file = st.sidebar.file_uploader("Tải video kiểm tra", type=["mp4", "mov", "avi"])
conf_threshold = st.sidebar.slider("Ngưỡng tin cậy (Confidence)", 0.1, 1.0, 0.4)

if uploaded_file:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    
    cap = cv2.VideoCapture(tfile.name)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    
    # Khung hiển thị video để không bị lag
    st_frame = st.empty()
    history = {} 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # 1. Nhận diện YOLO (Logic lọc 60% vùng trung tâm của bạn)
        results = model(frame, conf=conf_threshold, verbose=False)[0]
        detections = []
        
        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id in REAL_WIDTHS:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                center_x = (x1 + x2) / 2
                # CHỈ QUAN TÂM XE Ở 60% DIỆN TÍCH GIỮA (Giảm tải xử lý)
                if width * 0.2 < center_x < width * 0.8:
                    detections.append(([int(x1), int(y1), int(x2-x1), int(y2-y1)], float(box.conf[0]), cls_id))

        # 2. Cập nhật Tracker
        tracks = tracker.update_tracks(detections, frame=frame)
        active_vehicles = []

        for track in tracks:
            if not track.is_confirmed(): continue
            
            tid = track.track_id
            cls = track.get_det_class()
            l, t, r, b = map(int, track.to_ltrb())
            w_px = r - l
            if w_px <= 0: continue

            # 3. Tính khoảng cách
            w_real = REAL_WIDTHS.get(cls, 1.5)
            dist = (FOCAL_LENGTH_PX * w_real) / w_px

            # 4. Tính vận tốc & TTC (Low-pass filter alpha = 0.15 của bạn)
            dt = 1 / fps
            rel_speed = 0
            if tid in history:
                raw_v = (history[tid]['dist'] - dist) / dt
                rel_speed = 0.15 * raw_v + 0.85 * history[tid].get('speed', 0)
            
            history[tid] = {'dist': dist, 'speed': rel_speed}
            ttc = dist / rel_speed if rel_speed > 0.5 else 99
            
            active_vehicles.append({
                'tid': tid, 'cls': cls, 'dist': dist, 'ttc': ttc, 
                'box': (l, t, r, b)
            })

        # 5. Xác định xe "Nguy hiểm nhất" (Gần nhất)
        closest_id = None
        if active_vehicles:
            closest_id = min(active_vehicles, key=lambda x: x['dist'])['tid']

        # 6. Vẽ UI chuẩn theo style của bạn
        for v in active_vehicles:
            l, t, r, b = v['box']
            dist, ttc = v['dist'], v['ttc']
            color = (0, 255, 0) # Xanh (Safe)
            label = f"{CLASS_NAMES.get(v['cls'])} {dist:.1f}m"
            thickness = 1

            # Logic Cảnh báo chuẩn của bạn
            if v['tid'] == closest_id:
                if dist < DIST_DANGER or ttc < TTC_DANGER:
                    color = (0, 0, 255) # Đỏ (Danger)
                    label += " | DANGER!"
                    thickness = 3
                elif ttc < TTC_WARNING:
                    color = (0, 165, 255) # Cam (Warning)
                    label += " | WARNING"
                    thickness = 2

            # Vẽ Bounding Box
            cv2.rectangle(frame, (l, t), (r, b), color, thickness)
            
            # Vẽ Label nền màu
            tf = max(thickness - 1, 1)
            t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, tf)[0]
            cv2.rectangle(frame, (l, t - 20), (l + t_size[0], t), color, -1)
            cv2.putText(frame, label, (l, t - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, (255, 255, 255), tf, cv2.LINE_AA)

            # Hiển thị TTC
            if ttc < 10:
                cv2.putText(frame, f"TTC: {ttc:.1f}s", (l, b + 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, tf)

        # CHUYỂN ĐỔI RGB ĐỂ STREAMLIT KHÔNG LAG
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        st_frame.image(frame_rgb)

    cap.release()
    st.success("✅ Đã xử lý xong video!")