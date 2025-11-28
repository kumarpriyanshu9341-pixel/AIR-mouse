import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Disable PyAutoGUI failsafe for smoother movement
pyautogui.FAILSAFE = False

# Get screen dimensions
screen_w, screen_h = pyautogui.size()

# Initialize MediaPipe Hand solution
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Camera settings
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # Width
cam.set(4, 480)  # Height

# Smoothing parameters
smooth_factor = 5
prev_x, prev_y = 0, 0

# Click detection parameters
pinch_threshold = 40  # Distance threshold for pinch gesture
left_click_cooldown = 0
right_click_cooldown = 0
double_click_cooldown = 0
cooldown_frames = 10

# Drag state
is_dragging = False
drag_threshold = 35  # Slightly tighter pinch for drag

# Double click detection
last_click_time = 0
double_click_window = 0.5  # seconds

# Scroll parameters
scroll_cooldown = 0
scroll_cooldown_frames = 3
prev_hand_y = 0
scroll_threshold = 30

def calculate_distance(x1, y1, x2, y2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)

def count_extended_fingers(landmarks, frame_w, frame_h):
    """Count how many fingers are extended"""
    finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky
    finger_pips = [6, 10, 14, 18]  # PIP joints
    extended = 0
    
    for tip, pip in zip(finger_tips, finger_pips):
        tip_y = landmarks[tip].y * frame_h
        pip_y = landmarks[pip].y * frame_h
        if tip_y < pip_y - 20:  # Finger is extended if tip is above PIP
            extended += 1
    
    # Check thumb separately (different orientation)
    thumb_tip_x = landmarks[4].x * frame_w
    thumb_ip_x = landmarks[3].x * frame_w
    if abs(thumb_tip_x - thumb_ip_x) > 30:
        extended += 1
    
    return extended

with mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
) as hands:
    
    while True:
        success, frame = cam.read()
        if not success:
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        frame_h, frame_w, _ = frame.shape
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame
        results = hands.process(rgb_frame)
        
        action_text = ""
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS
                )
                
                # Get landmark coordinates
                landmarks = hand_landmarks.landmark
                
                # Get key finger positions
                index_x = int(landmarks[8].x * frame_w)
                index_y = int(landmarks[8].y * frame_h)
                thumb_x = int(landmarks[4].x * frame_w)
                thumb_y = int(landmarks[4].y * frame_h)
                middle_x = int(landmarks[12].x * frame_w)
                middle_y = int(landmarks[12].y * frame_h)
                
                # Get palm/wrist position for scroll detection
                wrist_y = int(landmarks[0].y * frame_h)
                
                # Draw circles on fingertips
                cv2.circle(frame, (index_x, index_y), 10, (0, 255, 0), -1)
                cv2.circle(frame, (thumb_x, thumb_y), 10, (255, 0, 0), -1)
                cv2.circle(frame, (middle_x, middle_y), 10, (0, 255, 255), -1)
                
                # Map camera coordinates to screen coordinates
                screen_x = np.interp(index_x, [0, frame_w], [0, screen_w])
                screen_y = np.interp(index_y, [0, frame_h], [0, screen_h])
                
                # Smooth mouse movement
                curr_x = prev_x + (screen_x - prev_x) / smooth_factor
                curr_y = prev_y + (screen_y - prev_y) / smooth_factor
                
                # Move mouse
                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y
                
                # Calculate distances for gesture detection
                thumb_index_dist = calculate_distance(thumb_x, thumb_y, index_x, index_y)
                thumb_middle_dist = calculate_distance(thumb_x, thumb_y, middle_x, middle_y)
                
                # Count extended fingers for scroll detection
                extended_fingers = count_extended_fingers(landmarks, frame_w, frame_h)
                
                # Draw lines between fingers
                cv2.line(frame, (thumb_x, thumb_y), (index_x, index_y), (255, 0, 255), 2)
                cv2.line(frame, (thumb_x, thumb_y), (middle_x, middle_y), (255, 255, 0), 2)
                
                # ===== DRAG FUNCTIONALITY =====
                if thumb_index_dist < drag_threshold:
                    if not is_dragging:
                        pyautogui.mouseDown()
                        is_dragging = True
                        action_text = "DRAGGING"
                else:
                    if is_dragging:
                        pyautogui.mouseUp()
                        is_dragging = False
                
                # ===== LEFT CLICK (Thumb + Index pinch) =====
                if thumb_index_dist < pinch_threshold and left_click_cooldown == 0 and not is_dragging:
                    current_time = time.time()
                    
                    # Check for double click
                    if current_time - last_click_time < double_click_window:
                        pyautogui.doubleClick()
                        action_text = "DOUBLE CLICK!"
                        double_click_cooldown = cooldown_frames * 2
                        last_click_time = 0  # Reset to prevent triple click
                    else:
                        pyautogui.click()
                        action_text = "LEFT CLICK!"
                        last_click_time = current_time
                    
                    left_click_cooldown = cooldown_frames
                
                # ===== RIGHT CLICK (Thumb + Middle finger pinch) =====
                if thumb_middle_dist < pinch_threshold and right_click_cooldown == 0 and thumb_index_dist > pinch_threshold:
                    pyautogui.rightClick()
                    action_text = "RIGHT CLICK!"
                    right_click_cooldown = cooldown_frames
                
                # ===== SCROLL (All fingers extended + hand movement) =====
                if extended_fingers >= 4 and scroll_cooldown == 0:
                    if prev_hand_y != 0:
                        y_diff = prev_hand_y - wrist_y
                        if abs(y_diff) > scroll_threshold:
                            scroll_amount = int(y_diff / 10)
                            pyautogui.scroll(scroll_amount)
                            action_text = f"SCROLL {'UP' if scroll_amount > 0 else 'DOWN'}"
                            scroll_cooldown = scroll_cooldown_frames
                    prev_hand_y = wrist_y
                else:
                    prev_hand_y = wrist_y
                
                # Display distances and finger count
                cv2.putText(frame, f"T-I: {int(thumb_index_dist)} T-M: {int(thumb_middle_dist)}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, f"Fingers: {extended_fingers}", 
                          (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display action text
        if action_text:
            cv2.putText(frame, action_text, (50, 120), 
                      cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        
        # Dragging indicator
        if is_dragging:
            cv2.putText(frame, "DRAG MODE", (50, 160), 
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
        
        # Decrement cooldowns
        if left_click_cooldown > 0:
            left_click_cooldown -= 1
        if right_click_cooldown > 0:
            right_click_cooldown -= 1
        if double_click_cooldown > 0:
            double_click_cooldown -= 1
        if scroll_cooldown > 0:
            scroll_cooldown -= 1
        
        # Display instructions
        cv2.putText(frame, "CONTROLS:", (10, frame_h - 140), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "Index finger = Move cursor", (10, frame_h - 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Thumb + Index pinch = Left Click", (10, frame_h - 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Thumb + Middle pinch = Right Click", (10, frame_h - 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Hold pinch + move = Drag", (10, frame_h - 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "All fingers up + move = Scroll", (10, frame_h - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show the frame
        cv2.imshow("Air Mouse", frame)
        
        # Break on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
cam.release()
cv2.destroyAllWindows()