"""
================================================================================
HAND GESTURE GAME CONTROLLER
Control PC games (Subway Surfers, etc.) using real-time hand gesture detection
from webcam feed. Maps hand gestures to keyboard arrow keys.

Author: AI Assistant
Date: December 2024
Suitable for: Diploma-level AIML students
================================================================================

INSTALLATION INSTRUCTIONS:
--------------------------
Run these commands in your terminal/cmd:

    pip install opencv-python
    pip install mediapipe
    pip install pyautogui
    
Optional (for advanced hand tracking):
    pip install cvzone

QUICK START:
-----------
1. Run this script: python hand_gesture_game_control.py
2. Allow camera access when prompted
3. Position your hand in front of the webcam
4. Open Subway Surfers in browser or any arrow-key-based game
5. Perform gestures to control the game
6. Press 'q' to quit

GESTURE MAPPING:
----------------
Default Gestures (Finger-based):
  - 0 fingers (Fist) → DOWN arrow (Roll/Duck)
  - 1 finger up → LEFT arrow (Change left lane)
  - 2 fingers up → RIGHT arrow (Change right lane)
  - 3+ fingers up → UP arrow (Jump)

Alternative: Swipe gestures (comment/uncomment to switch)
  - Swipe LEFT → RIGHT arrow key
  - Swipe RIGHT → LEFT arrow key
  - Hand UP (above threshold) → UP arrow key
  - Hand DOWN (below threshold) → DOWN arrow key

================================================================================
"""

import cv2
import mediapipe as mp
import pyautogui
import time
import math
from collections import deque
from datetime import datetime
from mediapipe import solutions as mp_solutions


# ============================================================================
# CONFIGURATION SECTION - MODIFY THESE VALUES
# ============================================================================

CONFIG = {
    'CAMERA_INDEX': 0,                  # 0 = default webcam, 1 = external, etc.
    'FRAME_WIDTH': 1280,                # Webcam frame width (pixels)
    'FRAME_HEIGHT': 720,                # Webcam frame height (pixels)
    'FPS_TARGET': 30,                   # Target FPS for processing
    'FLIP_FRAME': True,                 # Mirror the frame (like selfie camera)
    
    # Gesture Detection Thresholds
    'FINGER_THRESHOLD': 0.05,           # Distance threshold for finger detection
    'SWIPE_DISTANCE_THRESHOLD': 50,     # Min pixels for swipe detection
    'HAND_POSITION_THRESHOLD': 0.3,     # Relative position for up/down detection
    
    # Key Press Timing (milliseconds)
    'KEY_COOLDOWN': 250,                # Minimum ms between same key presses
    'GESTURE_HOLD_TIME': 100,           # Min ms to hold gesture before triggering
    
    # Gesture Type (change to 'swipe' for alternative)
    'GESTURE_TYPE': 'finger',           # Options: 'finger' or 'swipe'
    
    # Key Mapping (customize here)
    'KEY_MAP': {
        'left': 'left',
        'right': 'right',
        'up': 'up',
        'down': 'down',
    }
}

# ============================================================================
# COLOR DEFINITIONS (BGR format for OpenCV)
# ============================================================================

COLORS = {
    'WHITE': (255, 255, 255),
    'BLACK': (0, 0, 0),
    'GREEN': (0, 255, 0),
    'RED': (0, 0, 255),
    'BLUE': (255, 0, 0),
    'YELLOW': (0, 255, 255),
    'CYAN': (255, 255, 0),
    'MAGENTA': (255, 0, 255),
}

# ============================================================================
# HAND GESTURE CONTROLLER CLASS
# ============================================================================

class HandGestureGameController:
    """
    Main controller class for hand gesture detection and game key simulation.
    
    Workflow:
    1. Initialize MediaPipe hand detection model
    2. Capture frame from webcam
    3. Detect hand landmarks
    4. Classify gesture from landmarks
    5. Map gesture to keyboard key
    6. Simulate key press with debouncing
    7. Display visual feedback
    """
    
    def __init__(self, config):
        """
        Initialize the hand gesture controller.
        
        Args:
            config (dict): Configuration dictionary with camera, gesture, and key settings
        """
        self.config = config
        
        # MediaPipe Hand Detection Setup
        self.mp_hands = mp_solutions.hands
        self.mp_drawing = mp_solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,                    # Detect only 1 hand
            min_detection_confidence=0.7,       # 70% confidence threshold
            min_tracking_confidence=0.5         # 50% tracking confidence
        )
        
        # Webcam setup
        self.cap = cv2.VideoCapture(config['CAMERA_INDEX'])
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open webcam at index {config['CAMERA_INDEX']}")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config['FRAME_WIDTH'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config['FRAME_HEIGHT'])
        self.cap.set(cv2.CAP_PROP_FPS, config['FPS_TARGET'])
        
        # Gesture and key tracking
        self.last_key_time = {}              # Timestamp of last key press per key
        self.gesture_history = deque(maxlen=5)  # Track last 5 gestures
        self.hand_position_history = deque(maxlen=10)  # Track hand position
        self.current_gesture = None
        self.frame_count = 0
        self.start_time = time.time()
        
        # Pyautogui configuration (add small delay to prevent system lag)
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.01
        
        print("[INFO] Hand Gesture Controller initialized successfully")
        print(f"[INFO] Using gesture type: {config['GESTURE_TYPE']}")
        print("[INFO] Press 'q' to quit, 's' to toggle gesture detection\n")
    
    def get_finger_count(self, landmarks, handedness):
        """
        Count raised fingers from hand landmarks.
        
        Finger Detection Logic:
        - Uses landmark positions relative to hand base (wrist)
        - Compares fingertip position with knuckle position
        - If fingertip is higher than knuckle → finger is raised
        
        Args:
            landmarks (list): 21 hand landmarks from MediaPipe (x, y, z coordinates)
            handedness (str): 'Right' or 'Left' hand
        
        Returns:
            int: Number of raised fingers (0-5)
        """
        # Hand landmark indices in MediaPipe:
        # 4: Thumb tip     | 3: Thumb IP     | 2: Thumb MCP
        # 8: Index tip     | 7: Index PIP    | 6: Index MCP
        # 12: Middle tip   | 11: Middle PIP  | 10: Middle MCP
        # 16: Ring tip     | 15: Ring PIP    | 14: Ring MCP
        # 20: Pinky tip    | 19: Pinky PIP   | 18: Pinky MCP
        # 0: Wrist base
        
        fingers_up = []
        
        # Thumb (special case - check horizontal position)
        if handedness == "Right":
            fingers_up.append(landmarks[4].x < landmarks[3].x)
        else:
            fingers_up.append(landmarks[4].x > landmarks[3].x)
        
        # Other four fingers (check vertical position)
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        
        for tip, pip in zip(finger_tips, finger_pips):
            fingers_up.append(landmarks[tip].y < landmarks[pip].y)
        
        return fingers_up.count(True)
    
    def get_hand_center(self, landmarks):
        """
        Calculate center point of hand from landmarks.
        Used for position-based gesture detection.
        
        Args:
            landmarks (list): 21 hand landmarks
        
        Returns:
            tuple: (center_x, center_y) coordinates
        """
        xs = [lm.x for lm in landmarks]
        ys = [lm.y for lm in landmarks]
        center_x = (max(xs) + min(xs)) / 2
        center_y = (max(ys) + min(ys)) / 2
        return center_x, center_y
    
    def detect_gesture_finger_based(self, landmarks, handedness):
        """
        Classify gesture based on finger count.
        
        Gesture Rules:
        - 0 fingers: Fist (DOWN)
        - 1 finger: Single finger (LEFT)
        - 2 fingers: Peace sign (RIGHT)
        - 3+ fingers: Open hand (UP)
        
        Args:
            landmarks (list): Hand landmarks
            handedness (str): Hand type
        
        Returns:
            str: Gesture name ('left', 'right', 'up', 'down')
        """
        finger_count = self.get_finger_count(landmarks, handedness)
        
        if finger_count == 0:
            return 'down'
        elif finger_count == 1:
            return 'left'
        elif finger_count == 2:
            return 'right'
        else:  # 3 or more
            return 'up'
    
    def detect_gesture_swipe_based(self, landmarks, frame_height):
        """
        Classify gesture based on hand position and motion (swipe detection).
        
        Alternative gesture system using hand position instead of finger count.
        
        Gesture Rules:
        - Left side of frame: LEFT gesture
        - Right side of frame: RIGHT gesture
        - Top of frame: UP gesture
        - Bottom of frame: DOWN gesture
        
        Args:
            landmarks (list): Hand landmarks
            frame_height (int): Frame height in pixels
        
        Returns:
            str: Gesture name
        """
        center_x, center_y = self.get_hand_center(landmarks)
        
        # Store position for motion tracking
        self.hand_position_history.append((center_x, center_y))
        
        # Classify by vertical position relative to frame
        vertical_ratio = center_y
        
        if vertical_ratio < self.config['HAND_POSITION_THRESHOLD']:
            return 'up'
        elif vertical_ratio > (1 - self.config['HAND_POSITION_THRESHOLD']):
            return 'down'
        elif center_x < 0.5:
            return 'left'
        else:
            return 'right'
    
    def detect_gesture(self, landmarks, handedness, frame_height):
        """
        Main gesture detection dispatcher.
        Calls appropriate gesture detection method based on config.
        
        Args:
            landmarks (list): Hand landmarks
            handedness (str): 'Right' or 'Left'
            frame_height (int): Frame height
        
        Returns:
            str: Gesture name
        """
        if self.config['GESTURE_TYPE'] == 'finger':
            return self.detect_gesture_finger_based(landmarks, handedness)
        elif self.config['GESTURE_TYPE'] == 'swipe':
            return self.detect_gesture_swipe_based(landmarks, frame_height)
        else:
            return None
    
    def trigger_key(self, gesture):
        """
        Convert gesture to keyboard key press with debouncing.
        
        Debouncing Logic:
        - Check if enough time has passed since last press of this key
        - If yes, send the key press and record timestamp
        - If no, skip the key press
        
        This prevents rapid repeated key presses from overwhelming the game.
        
        Args:
            gesture (str): Gesture name to trigger
        
        Returns:
            bool: True if key was pressed, False if blocked by cooldown
        """
        key_name = self.config['KEY_MAP'].get(gesture)
        if not key_name:
            return False
        
        current_time = time.time() * 1000  # Convert to milliseconds
        last_press_time = self.last_key_time.get(key_name, 0)
        time_since_last = current_time - last_press_time
        
        # Check cooldown
        if time_since_last < self.config['KEY_COOLDOWN']:
            return False
        
        # Send key press
        try:
            pyautogui.press(key_name)
            self.last_key_time[key_name] = current_time
            return True
        except Exception as e:
            print(f"[ERROR] Failed to press key '{key_name}': {e}")
            return False
    
    def draw_landmarks(self, frame, hand_landmarks):
        """
        Draw hand skeleton and landmarks on the frame.
        
        Visualization:
        - Green circles for hand landmarks (joints)
        - Connected lines for bone structure
        
        Args:
            frame (numpy array): Video frame
            hand_landmarks: MediaPipe hand landmarks object
        
        Returns:
            numpy array: Frame with drawn landmarks
        """
        self.mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self.mp_drawing.DrawingSpec(color=COLORS['GREEN'], thickness=2),
            self.mp_drawing.DrawingSpec(color=COLORS['BLUE'], thickness=2)
        )
        return frame
    
    def draw_ui_overlay(self, frame, gesture, key_pressed, fps, frame_width, frame_height):
        """
        Draw visual feedback overlay on the frame.
        
        Information displayed:
        - Current gesture detected
        - Key being pressed
        - FPS counter
        - Gesture threshold indicators
        
        Args:
            frame (numpy array): Video frame
            gesture (str): Current gesture name
            key_pressed (bool): Whether key was just pressed
            fps (float): Current FPS
            frame_width (int): Frame width
            frame_height (int): Frame height
        
        Returns:
            numpy array: Frame with UI overlay
        """
        # Top-left info panel
        cv2.rectangle(frame, (10, 10), (400, 150), COLORS['BLACK'], -1)
        cv2.rectangle(frame, (10, 10), (400, 150), COLORS['YELLOW'], 2)
        
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['WHITE'], 2)
        cv2.putText(frame, f"Gesture: {gesture.upper() if gesture else 'None'}", (20, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['CYAN'], 2)
        
        if key_pressed:
            key_text = f"Key: {self.config['KEY_MAP'].get(gesture, '?').upper()}"
            cv2.putText(frame, key_text, (20, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['GREEN'], 2)
        else:
            cv2.putText(frame, "Key: (cooldown)", (20, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['RED'], 2)
        
        cv2.putText(frame, "Press 'q' to quit", (20, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS['WHITE'], 1)
        
        # Gesture history panel (bottom-left)
        cv2.rectangle(frame, (10, frame_height - 60), (300, frame_height - 10),
                     COLORS['BLACK'], -1)
        cv2.rectangle(frame, (10, frame_height - 60), (300, frame_height - 10),
                     COLORS['MAGENTA'], 2)
        
        history_text = " → ".join([g[:1].upper() for g in list(self.gesture_history)[-5:]])
        cv2.putText(frame, f"History: {history_text}", (20, frame_height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['CYAN'], 1)
        
        return frame
    
    def run(self):
        """
        Main application loop.
        
        Workflow per frame:
        1. Capture frame from webcam
        2. Flip frame if configured
        3. Convert BGR to RGB for MediaPipe
        4. Detect hand landmarks
        5. Calculate gesture from landmarks
        6. Trigger key if gesture changed
        7. Draw visualization
        8. Display frame
        9. Check for quit command
        """
        print("[INFO] Starting main loop... Press 'q' to quit\n")
        
        prev_frame_time = time.time()
        gesture_detection_enabled = True
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("[ERROR] Failed to read frame from webcam")
                break
            
            # Mirror the frame for intuitive control (like selfie camera)
            if self.config['FLIP_FRAME']:
                frame = cv2.flip(frame, 1)
            
            frame_height, frame_width = frame.shape[:2]
            self.frame_count += 1
            
            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            current_gesture = None
            key_pressed = False
            
            # Process detected hand landmarks
            if results.multi_hand_landmarks and results.multi_handedness:
                hand_landmarks = results.multi_hand_landmarks[0]
                handedness = results.multi_handedness[0].classification[0].label
                
                # Draw hand skeleton
                frame = self.draw_landmarks(frame, hand_landmarks)
                
                # Detect gesture from landmarks
                if gesture_detection_enabled:
                    current_gesture = self.detect_gesture(
                        hand_landmarks.landmark, handedness, frame_height
                    )
                    self.gesture_history.append(current_gesture)
                    
                    # Trigger key press if gesture is valid
                    if current_gesture:
                        key_pressed = self.trigger_key(current_gesture)
            
            # Calculate FPS
            current_frame_time = time.time()
            fps = 1 / (current_frame_time - prev_frame_time) if (current_frame_time - prev_frame_time) > 0 else 0
            prev_frame_time = current_frame_time
            
            # Draw UI overlay
            frame = self.draw_ui_overlay(
                frame, current_gesture, key_pressed, fps, frame_width, frame_height
            )
            
            # Display frame
            cv2.imshow("Hand Gesture Game Controller", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[INFO] Quitting application...")
                break
            elif key == ord('s'):
                gesture_detection_enabled = not gesture_detection_enabled
                status = "ENABLED" if gesture_detection_enabled else "DISABLED"
                print(f"[INFO] Gesture detection {status}")
            elif key == ord('c'):
                self.gesture_history.clear()
                self.last_key_time.clear()
                print("[INFO] History and cooldowns cleared")
        
        self.cleanup()
    
    def cleanup(self):
        """
        Clean up resources before exit.
        Release webcam and close windows.
        """
        print("[INFO] Cleaning up resources...")
        self.cap.release()
        cv2.destroyAllWindows()
        self.hands.close()
        print("[INFO] Cleanup complete. Goodbye!")

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """
    Main entry point for the application.
    Handles initialization and error management.
    """
    try:
        print("=" * 80)
        print("HAND GESTURE GAME CONTROLLER")
        print("=" * 80)
        print()
        print("Initializing...")
        print()
        
        # Create controller instance
        controller = HandGestureGameController(CONFIG)
        
        # Run main loop
        controller.run()
        
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        print("\nTroubleshooting:")
        print("- Make sure your webcam is connected")
        print("- Check if webcam is not in use by another application")
        print("- Try changing CAMERA_INDEX in CONFIG (0, 1, 2, etc.)")
    except ImportError as e:
        print(f"[ERROR] Missing required library: {e}")
        print("\nPlease install required packages:")
        print("  pip install opencv-python")
        print("  pip install mediapipe")
        print("  pip install pyautogui")
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
    except Exception as e:
        print(f"[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()