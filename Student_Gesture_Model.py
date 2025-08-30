import cv2
import mediapipe as mp
import time
import math
import datetime
import os

# Mediapipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, 
                                 max_num_faces=1,
                                 min_detection_confidence=0.5,
                                 min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# EAR calculation
def euclidean_distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def calculate_EAR(landmarks, indices):
    # Vertical eye landmarks distance
    A = euclidean_distance(landmarks[indices[1]], landmarks[indices[5]])
    B = euclidean_distance(landmarks[indices[2]], landmarks[indices[4]])
    # Horizontal eye landmark distance
    C = euclidean_distance(landmarks[indices[0]], landmarks[indices[3]])
    return (A + B) / (2.0 * C)

# Improved MAR calculation for better snoring detection
def calculate_MAR(landmarks, mouth_indices):
    # Vertical mouth distances
    A = euclidean_distance(landmarks[mouth_indices[0]], landmarks[mouth_indices[4]])
    B = euclidean_distance(landmarks[mouth_indices[1]], landmarks[mouth_indices[5]])
    C = euclidean_distance(landmarks[mouth_indices[2]], landmarks[mouth_indices[6]])
    D = euclidean_distance(landmarks[mouth_indices[3]], landmarks[mouth_indices[7]])
    # Horizontal mouth distance
    E = euclidean_distance(landmarks[mouth_indices[8]], landmarks[mouth_indices[9]])
    
    # Calculate average vertical to horizontal ratio
    return (A + B + C + D) / (4 * E)

# Head pose detection
def check_head_pose(landmarks):
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    nose = landmarks[1]
    eye_center_x = (left_eye.x + right_eye.x) / 2
    return abs(nose.x - eye_center_x) > 0.03

# Logging functionality
def create_log_file():
    """Create a log file with current date and time"""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"attention_log_{timestamp}.txt"
    
    # Create logs directory if it doesn't exist
    if not os.path.exists("logs"):
        os.makedirs("logs")
    
    filepath = os.path.join("logs", filename)
    
    with open(filepath, 'w') as f:
        f.write("Student Attention Monitoring Log\n")
        f.write("=" * 50 + "\n")
        f.write(f"Session started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("Format: [TIMESTAMP] STATUS - Duration\n")
        f.write("-" * 50 + "\n")
    
    return filepath

def log_attention_event(filepath, event_type, start_time, end_time, duration):
    """Log attention events to file"""
    start_str = datetime.datetime.fromtimestamp(start_time).strftime('%H:%M:%S')
    end_str = datetime.datetime.fromtimestamp(end_time).strftime('%H:%M:%S')
    
    with open(filepath, 'a') as f:
        f.write(f"[{start_str} - {end_str}] {event_type} - Duration: {duration:.1f}s\n")

def write_session_summary(filepath, session_data):
    """Write session summary to log file"""
    with open(filepath, 'a') as f:
        f.write("\n" + "=" * 50 + "\n")
        f.write("SESSION SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"Total session time: {session_data['total_time']:.1f} seconds\n")
        f.write(f"Attentive time: {session_data['attentive']:.1f}s ({session_data['attentive_percent']:.1f}%)\n")
        f.write(f"Distracted time: {session_data['distracted']:.1f}s ({session_data['distracted_percent']:.1f}%)\n")
        f.write(f"Snoring time: {session_data['snoring']:.1f}s ({session_data['snoring_percent']:.1f}%)\n")
        f.write(f"No face detected time: {session_data['no_face']:.1f}s ({session_data['no_face_percent']:.1f}%)\n")
        f.write(f"Final attention score: {session_data['attention_score']:.1f}%\n")
        f.write(f"Session ended: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# Adjustable Constants - IMPROVED VALUES
EAR_THRESHOLD = 0.25    # Slightly higher for better eye closure detection
MAR_THRESHOLD = 0.12    # Much lower threshold for snoring detection
SNORING_MIN_DURATION = 0.8  # Reduced minimum duration
UPDATE_INTERVAL = 0.1
DEBUG_MODE = True
LOG_THRESHOLD = 5.0  # Minimum duration (seconds) before logging an event

# State variables
status = "Attentive"
previous_status = "Attentive"
start_time = time.time()
last_update_time = start_time
snoring_start_time = None
distracted_total = 0
snoring_total = 0
attentive_total = 0
no_face_total = 0
attention_score = 100.0

# Logging variables
log_file_path = create_log_file()
current_event_start = start_time
status_durations = {
    "Attentive": 0,
    "Distracted": 0,
    "Snoring": 0,
    "No Face Detected": 0
}

# Better mouth landmark indices for snoring detection
MOUTH_INNER_INDICES = [13, 14, 15, 16, 17, 18, 19, 20, 78, 308]

cap = cv2.VideoCapture(0)

print("Enhanced Student Attention Monitor with Logging")
print("Controls: 'q' to quit, '+/-' to adjust MAR threshold, 'd' for debug")
print(f"Log file created: {log_file_path}")
print(f"Events longer than {LOG_THRESHOLD}s will be logged")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    current_time = time.time()
    elapsed_time = current_time - start_time
    time_since_last_update = current_time - last_update_time

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        
        # Eye landmarks
        left_eye_indices = [362, 385, 387, 263, 373, 380]
        right_eye_indices = [33, 160, 158, 133, 153, 144]

        # Calculate ratios
        left_ear = calculate_EAR(landmarks, left_eye_indices)
        right_ear = calculate_EAR(landmarks, right_eye_indices)
        avg_ear = (left_ear + right_ear) / 2

        mar = calculate_MAR(landmarks, MOUTH_INNER_INDICES)
        is_distracted = check_head_pose(landmarks)

        # IMPROVED SNORING DETECTION LOGIC
        # Check for mouth opening (primary indicator for snoring)
        mouth_open = mar > MAR_THRESHOLD
        
        # More flexible snoring detection - don't require eyes to be completely closed
        if mouth_open and avg_ear < 0.3:  # Relaxed eye condition
            if snoring_start_time is None:
                snoring_start_time = current_time
            elif current_time - snoring_start_time >= SNORING_MIN_DURATION:
                status = "Snoring"
                if time_since_last_update >= UPDATE_INTERVAL:
                    snoring_total += time_since_last_update
        elif is_distracted:
            status = "Distracted"
            if time_since_last_update >= UPDATE_INTERVAL:
                distracted_total += time_since_last_update
            snoring_start_time = None
        else:
            status = "Attentive"
            if time_since_last_update >= UPDATE_INTERVAL:
                attentive_total += time_since_last_update
            snoring_start_time = None
    else:
        status = "No Face Detected"
        if time_since_last_update >= UPDATE_INTERVAL:
            distracted_total += time_since_last_update
            no_face_total += time_since_last_update
        snoring_start_time = None

    # Log status changes
    if status != previous_status:
        # Log the previous status if it lasted long enough
        event_duration = current_time - current_event_start
        if event_duration >= LOG_THRESHOLD and previous_status in ["Distracted", "No Face Detected", "Snoring"]:
            log_attention_event(log_file_path, previous_status, current_event_start, current_time, event_duration)
            print(f"Logged: {previous_status} for {event_duration:.1f}s")
        
        # Start tracking new status
        current_event_start = current_time
        previous_status = status

    # Update attention score
    if time_since_last_update >= UPDATE_INTERVAL:
        last_update_time = current_time
        total_tracked_time = attentive_total + distracted_total + snoring_total
        if total_tracked_time > 0:
            attention_score = (attentive_total / total_tracked_time) * 100
            attention_score = round(max(0, min(100, attention_score)), 1)

    # Display with colors
    status_colors = {
        "Attentive": (0, 255, 0),
        "Distracted": (0, 100, 255),
        "Snoring": (0, 0, 255),
        "No Face Detected": (255, 0, 0)
    }
    
    cv2.putText(frame, f"Status: {status}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_colors[status], 2)
    cv2.putText(frame, f"Attention Score: {attention_score}%", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
    
    # Show current event duration
    current_event_duration = current_time - current_event_start
    cv2.putText(frame, f"Current: {current_event_duration:.1f}s", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Enhanced debug information
    if DEBUG_MODE and 'avg_ear' in locals():
        cv2.putText(frame, f"EAR: {avg_ear:.3f} (Thresh: {EAR_THRESHOLD})", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"MAR: {mar:.3f} (Thresh: {MAR_THRESHOLD})", (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show mouth open status
        mouth_status = "OPEN" if mar > MAR_THRESHOLD else "CLOSED"
        cv2.putText(frame, f"Mouth: {mouth_status}", (10, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    cv2.imshow("Student Attention Monitor", frame)

    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break
    elif key == ord('+') or key == ord('='):
        MAR_THRESHOLD += 0.01
        print(f"MAR Threshold increased to: {MAR_THRESHOLD:.3f}")
    elif key == ord('-'):
        MAR_THRESHOLD = max(0.05, MAR_THRESHOLD - 0.01)
        print(f"MAR Threshold decreased to: {MAR_THRESHOLD:.3f}")
    elif key == ord('d'):
        DEBUG_MODE = not DEBUG_MODE
        print(f"Debug mode: {'ON' if DEBUG_MODE else 'OFF'}")

# Log final event if it meets threshold
final_event_duration = time.time() - current_event_start
if final_event_duration >= LOG_THRESHOLD and status in ["Distracted", "No Face Detected", "Snoring"]:
    log_attention_event(log_file_path, status, current_event_start, time.time(), final_event_duration)

cap.release()
cv2.destroyAllWindows()

# Final statistics
total_elapsed = time.time() - start_time
print(f"\nSession Summary:")
print(f"Total time: {total_elapsed:.1f} seconds")
print(f"Attentive: {attentive_total:.1f}s ({(attentive_total/total_elapsed)*100:.1f}%)")
print(f"Distracted: {distracted_total:.1f}s ({(distracted_total/total_elapsed)*100:.1f}%)")
print(f"Snoring: {snoring_total:.1f}s ({(snoring_total/total_elapsed)*100:.1f}%)")
print(f"No face detected: {no_face_total:.1f}s ({(no_face_total/total_elapsed)*100:.1f}%)")
print(f"Final Attention Score: {attention_score}%")

# Write session summary to log file
session_summary = {
    'total_time': total_elapsed,
    'attentive': attentive_total,
    'distracted': distracted_total,
    'snoring': snoring_total,
    'no_face': no_face_total,
    'attentive_percent': (attentive_total/total_elapsed)*100,
    'distracted_percent': (distracted_total/total_elapsed)*100,
    'snoring_percent': (snoring_total/total_elapsed)*100,
    'no_face_percent': (no_face_total/total_elapsed)*100,
    'attention_score': attention_score
}

write_session_summary(log_file_path, session_summary)
print(f"\nDetailed log saved to: {log_file_path}")