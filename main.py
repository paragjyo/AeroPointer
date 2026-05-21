import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
import time
import os
import collections
import threading
import queue

# PERFORMANCE CRITICAL: Disable PyAutoGUI default delays
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0, freq=30):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0

    def alpha(self, cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, x):
        if self.x_prev is None:
            self.x_prev = x
            return x
        
        # Frequency independent filtering
        dx = (x - self.x_prev) * self.freq
        edx = self.dx_prev + self.alpha(self.d_cutoff) * (dx - self.dx_prev)
        self.dx_prev = edx
        
        # Dynamic cutoff: High smoothing at low speed, Low smoothing at high speed
        cutoff = self.min_cutoff + self.beta * abs(edx)
        out = self.x_prev + self.alpha(cutoff) * (x - self.x_prev)
        self.x_prev = out
        return out

class AeroPointerVR:
    def __init__(self):
        # MediaPipe Tasks Initialization
        model_path = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')
        try:
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.7,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print("[SUCCESS] MediaPipe HandLandmarker initialized.")
        except Exception as e:
            print(f"[CRITICAL ERROR] MediaPipe initialization failed: {e}")
            self.detector = None
        
        # Screen Dimensions
        self.screen_w, self.screen_h = pyautogui.size()
        
        # Interaction Architecture
        self.cmd_queue = queue.Queue()
        self.exec_thread = threading.Thread(target=self._execution_worker, daemon=True)
        self.exec_thread.start()
        
        # Physics: Virtual Interaction Box (60% Centered)
        self.box_size = 0.6
        self.box_margin = (1.0 - self.box_size) / 2.0
        
        # Physics: One Euro Filter Tuning
        # min_cutoff: 0.01 (Heavy jitter kill) | beta: 0.5 (Responsive lag reduction)
        self.filter_x = OneEuroFilter(min_cutoff=0.01, beta=0.5)
        self.filter_y = OneEuroFilter(min_cutoff=0.01, beta=0.5)
        
        # Telemetry & State
        self.is_dragging = False
        self.gesture_state = "IDLE"
        self.active_macro = None
        self.macro_flash_time = 0
        self.fps_buffer = collections.deque(maxlen=30)
        self.last_time = time.time()
        
        # Macro Engine
        self.last_macro_time = 0.0
        self.MACRO_COOLDOWN_TIME = 1.0
        self.macro_cooldown = self.MACRO_COOLDOWN_TIME  # Retained for compatibility
        self.SWIPE_VELOCITY_THRESHOLD = 0.08
        self.VOL_DELTA_THRESHOLD = 0.03  # Volume control delta threshold
        self.pos_history = collections.deque(maxlen=5)
        self.last_shaka_y = None
        
        # Interaction VFX
        self.ripples = []
        
        # Gesture Constants
        self.PINCH_PERCENTAGE = 0.15 # 15% of hand size

    def _execution_worker(self):
        while True:
            try:
                cmd_type, args = self.cmd_queue.get(timeout=1)
                if cmd_type == "MOVE": pyautogui.moveTo(args[0], args[1])
                elif cmd_type == "CLICK": pyautogui.click()
                elif cmd_type == "RIGHT_CLICK": pyautogui.rightClick()
                elif cmd_type == "MOUSE_DOWN": pyautogui.mouseDown()
                elif cmd_type == "MOUSE_UP": pyautogui.mouseUp()
                elif cmd_type == "SCROLL": pyautogui.scroll(args[0])
                elif cmd_type == "HOTKEY": pyautogui.hotkey(*args)
                self.cmd_queue.task_done()
            except queue.Empty: continue
            except Exception as e: print(f"[THREAD ERROR] {e}")

    def calculate_distance(self, p1, p2):
        # Optimized with NumPy
        return np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y]))

    def process_coordinates(self, x, y):
        # 1. Map Interaction Box (0.2-0.8) to Full Screen (0-1)
        target_x = np.interp(x, [self.box_margin, 1.0 - self.box_margin], [0, self.screen_w])
        target_y = np.interp(y, [self.box_margin, 1.0 - self.box_margin], [0, self.screen_h])
        
        # 2. Apply One Euro Filter
        curr_x = self.filter_x.filter(target_x)
        curr_y = self.filter_y.filter(target_y)
        
        # 3. Secure Clamp
        return int(np.clip(curr_x, 0, self.screen_w)), int(np.clip(curr_y, 0, self.screen_h))

    def classify_gesture(self, landmarks):
        # Calculate Hand Size: Distance from Wrist [0] to Middle Finger Tip [12]
        hand_size = self.calculate_distance(landmarks[0], landmarks[12])
        pinch_threshold = hand_size * self.PINCH_PERCENTAGE
        
        thumb_tip, index_tip, middle_tip = landmarks[4], landmarks[8], landmarks[12]
        ring_tip, pinky_tip = landmarks[16], landmarks[20]
        index_mcp, middle_mcp, ring_mcp, pinky_mcp = landmarks[5], landmarks[9], landmarks[13], landmarks[17]
        
        # Dynamic Pinch Thresholding
        if self.calculate_distance(index_tip, thumb_tip) < pinch_threshold: return "CLICK"
        if self.calculate_distance(middle_tip, thumb_tip) < pinch_threshold: return "RIGHT_CLICK"
        
        # Macro Gestures
        thumb_ext = self.calculate_distance(thumb_tip, index_mcp) > hand_size * 0.6
        pinky_ext = pinky_tip.y < pinky_mcp.y
        others_curled = index_tip.y > index_mcp.y and middle_tip.y > middle_mcp.y and ring_tip.y > ring_mcp.y
        if thumb_ext and pinky_ext and others_curled: return "SHAKA"
            
        fingertips = [index_tip, middle_tip, ring_tip, pinky_tip]
        mcps = [index_mcp, middle_mcp, ring_mcp, pinky_mcp]
        if all(tip.y < mcp.y for tip, mcp in zip(fingertips, mcps)): return "OPEN_PALM"
        
        if index_tip.y < index_mcp.y and middle_tip.y < middle_mcp.y:
            if ring_tip.y > landmarks[14].y and pinky_tip.y > landmarks[18].y: return "SCROLL"
        
        if all(tip.y > mcp.y for tip, mcp in zip(fingertips, mcps)): return "DRAG"
        return "TRACKING"

    def queue_macro(self, macro_name, keys):
        curr_time = time.time()
        if curr_time - self.last_macro_time > self.macro_cooldown:
            self.cmd_queue.put(("HOTKEY", keys))
            self.last_macro_time = curr_time
            self.active_macro = macro_name
            self.macro_flash_time = curr_time + 1.5

    def process_macros(self, gesture, landmarks):
        curr_pos = landmarks[0]
        self.pos_history.append((curr_pos.x, curr_pos.y))
        
        if gesture == "OPEN_PALM" and len(self.pos_history) == self.pos_history.maxlen:
            dx = self.pos_history[-1][0] - self.pos_history[0][0]
            if abs(dx) > self.SWIPE_VELOCITY_THRESHOLD:
                if dx < 0: self.queue_macro("DESKTOP_RIGHT", ["ctrl", "win", "right"])
                else: self.queue_macro("DESKTOP_LEFT", ["ctrl", "win", "left"])
        elif gesture == "SHAKA":
            curr_y = curr_pos.y
            if self.last_shaka_y is not None:
                dy = self.last_shaka_y - curr_y
                if abs(dy) > 0.03:
                    if dy > 0: self.queue_macro("VOL_UP", ["volumeup"])
                    else: self.queue_macro("VOL_DOWN", ["volumedown"])
            self.last_shaka_y = curr_y
        else: self.last_shaka_y = None

    def update_telemetry(self):
        curr_time = time.time()
        dt = curr_time - self.last_time
        if dt > 0: self.fps_buffer.append(1.0 / dt)
        self.last_time = curr_time
        return int(sum(self.fps_buffer) / len(self.fps_buffer)) if self.fps_buffer else 0

    def draw_telemetry_hud(self, frame, fps, gesture, x, y):
        h, w, _ = frame.shape
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (320, 200), (10, 10, 10), -1)
        
        # Draw Interaction Box Outline (60% Central Area)
        bx1, by1 = int(w * self.box_margin), int(h * self.box_margin)
        bx2, by2 = int(w * (1.0 - self.box_margin)), int(h * (1.0 - self.box_margin))
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 0), 2)
        cv2.putText(frame, "INTERACTION BOX", (bx1, by1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.rectangle(frame, (10, 10), (320, 200), (0, 255, 0), 1)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, "AEROPOINTER VR // PHYS_STABLE", (20, 35), font, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"STATUS: {gesture}", (20, 65), font, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"FPS: {fps}", (20, 90), font, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, f"CURSOR: {x}, {y}", (20, 115), font, 0.5, (255, 0, 255), 1)
        
        if time.time() < self.macro_flash_time:
            cv2.putText(frame, f"MACRO: [{self.active_macro}]", (20, 145), font, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "MACRO: [THREAD_READY]", (20, 145), font, 0.4, (100, 100, 100), 1)
            
        cv2.putText(frame, f"Q_LOAD: {self.cmd_queue.qsize()}", (20, 170), font, 0.4, (150, 150, 150), 1)
        cv2.putText(frame, f"PHYSICS: ONE_EURO_DECOUPLED", (20, 190), font, 0.4, (0, 255, 0), 1)

    def draw_vfx(self, frame):
        new_ripples = []
        for ripple in self.ripples:
            x, y, radius, alpha = ripple
            cv2.circle(frame, (x, y), int(radius), (0, 255, 255), 2)
            ripple[2] += 5
            if ripple[2] < 50: new_ripples.append(ripple)
        self.ripples = new_ripples

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        print("AeroPointer VR Active. Stability Physics Layer Online.")
        
        while cap.isOpened():
            start_frame = time.time()
            success, frame = cap.read()
            if not success: continue
                
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            results = self.detector.detect_for_video(mp_image, int(time.time() * 1000))
            fps = self.update_telemetry()
            sx, sy = 0, 0
            
            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    it = hand_landmarks[8]
                    sx, sy = self.process_coordinates(it.x, it.y)
                    self.gesture_state = self.classify_gesture(hand_landmarks)
                    self.process_macros(self.gesture_state, hand_landmarks)
                    
                    if self.gesture_state == "TRACKING":
                        if self.is_dragging: self.cmd_queue.put(("MOUSE_UP", None)); self.is_dragging = False
                        self.cmd_queue.put(("MOVE", (sx, sy)))
                    elif self.gesture_state == "CLICK":
                        self.cmd_queue.put(("CLICK", None))
                        self.ripples.append([int(it.x * w), int(it.y * h), 5, 1.0])
                    elif self.gesture_state == "RIGHT_CLICK":
                        self.cmd_queue.put(("RIGHT_CLICK", None))
                    elif self.gesture_state == "DRAG":
                        if not self.is_dragging: self.cmd_queue.put(("MOUSE_DOWN", None)); self.is_dragging = True
                        self.cmd_queue.put(("MOVE", (sx, sy)))
                    elif self.gesture_state == "SCROLL":
                        self.cmd_queue.put(("SCROLL", (20 if sy < self.screen_h//2 else -20,)))

                    # Bones
                    connections = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(9,10),(10,11),(11,12),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]
                    for s, e in connections:
                        cv2.line(frame, (int(hand_landmarks[s].x*w), int(hand_landmarks[s].y*h)), (int(hand_landmarks[e].x*w), int(hand_landmarks[e].y*h)), (255, 0, 255), 2)
            else:
                self.gesture_state = "IDLE"

            self.draw_vfx(frame)
            self.draw_telemetry_hud(frame, fps, self.gesture_state, sx, sy)
            cv2.imshow('AeroPointer VR HUD', frame)
            
            if time.time() - start_frame > (1/60): cap.grab()
            if cv2.waitKey(1) & 0xFF == 27: break
                
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = AeroPointerVR()
    if app.detector: app.run()
