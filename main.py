import cv2
import numpy as np
import win32api
import win32con
import torch
from ultralytics import YOLO
from mss import mss
import time
import math
import os
import keyboard
import threading


class Vector:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z

    def length(self):
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other):
        return Vector(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, other):
        return Vector(self.x * other.x, self.y * other.y, self.z * other.z)

    def __rmul__(self, scalar):
        return Vector(self.x * scalar, self.y * scalar, self.z * scalar)

    def __eq__(self, other):
        return (self.x == other.x and self.y == other.y and self.z == other.z)


class PIDController:
    def __init__(self, kp=0.5, ki=0.0, kd=0.1):
        self.kp = kp  # Proportional gain
        self.ki = ki  # Integral gain
        self.kd = kd  # Derivative gain
        self.prev_error = 0
        self.integral = 0

    def compute(self, error, dt):
        # Prevent dt from being zero
        dt = max(dt, 0.001)

        # Calculate P, I, D terms
        p_term = self.kp * error
        self.integral += error * dt
        i_term = self.ki * self.integral
        d_term = self.kd * (error - self.prev_error) / dt

        # Save current error for next iteration
        self.prev_error = error

        # Return combined PID output
        return p_term + i_term + d_term

    def reset(self):
        self.prev_error = 0
        self.integral = 0


def draw_target_point(frame, x, y, w, h):
    size = int(min(w, h) * 0.1)
    cv2.circle(frame, (int(x), int(y)), size, (0, 255, 0), -1)


def export_model_to_tensorrt(model_path):
    engine_path = model_path.replace('.pt', '.engine')

    if os.path.exists(engine_path):
        print(f"TensorRT engine found at {engine_path}")
        return engine_path

    try:
        print("Exporting model to TensorRT...")
        model = YOLO(model_path)
        model.export(format="engine", device=0)

        if os.path.exists(engine_path):
            print(f"TensorRT engine created at {engine_path}")
            return engine_path
    except Exception as e:
        print(f"TensorRT export failed: {e}")
        print("Falling back to standard model")

    return model_path


# Global variables
TARGET_CLASS_IDS = [1, 3]  # Default target classes
last_key_press_time = 0


def check_keyboard_input():
    global TARGET_CLASS_IDS, last_key_press_time

    current_time = time.time()
    # Only process key presses if enough time has passed since last press
    if current_time - last_key_press_time > 0.3:
        if keyboard.is_pressed('t'):
            TARGET_CLASS_IDS = [1]
            print("Target class set to: 1")
            last_key_press_time = current_time
        elif keyboard.is_pressed('y'):
            TARGET_CLASS_IDS = [3]
            print("Target class set to: 3")
            last_key_press_time = current_time
        elif keyboard.is_pressed('u'):
            TARGET_CLASS_IDS = [1, 3]
            print("Target class set to: 1,3")
            last_key_press_time = current_time


def aggressive_aim():
    global TARGET_CLASS_IDS
    model_path = os.path.join(os.getcwd(), "best.pt")

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    model = YOLO(model_path)
    print(f"Using model: {model_path}")

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        print(f"CUDA is available. Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA is not available. Using CPU.")

    model.conf = 0.65
    model.iou = 0.45
    model.agnostic = False
    model.max_det = 100

    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:32'
    torch.cuda.empty_cache()

    screen_width, screen_height = 1280, 960
    region_width, region_height = 300, 180
    region = {
        "top": (screen_height - region_height) // 2,
        "left": (screen_width - region_width) // 2,
        "width": region_width,
        "height": region_height
    }

    sct = mss()
    screen_center_x = region_width // 2
    screen_center_y = region_height // 2

    deadzone = 1

    kp, ki, kd = 4, 0, 0
    pid_x = PIDController(kp=kp, ki=ki, kd=kd)
    pid_y = PIDController(kp=kp, ki=ki, kd=kd)

    last_target_time = time.time()
    last_target = None
    current_target_id = None
    target_switch_threshold = 0.3
    target_memory_time = 0.05

    fps_counter = 0
    fps_start_time = time.time()
    fps = 0

    try:
        while True:
            start_time = time.time()

            # Check keyboard input directly in main thread instead of using a separate thread
            check_keyboard_input()

            screenshot = np.array(sct.grab(region))
            frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

            # Updated to new syntax
            with torch.amp.autocast('cuda', enabled=True):
                results = model(frame, verbose=False)

            targets_found = []
            for r in results:
                boxes = r.boxes
                for i, box in enumerate(boxes):
                    class_id = int(box.cls[0].item())
                    if class_id not in TARGET_CLASS_IDS:
                        continue

                    x_center, y_center, w, h = box.xywhn[0].cpu().numpy()
                    x_center *= region_width
                    y_center *= region_height
                    w *= region_width
                    h *= region_height

                    dist = math.hypot(x_center - screen_center_x, y_center - screen_center_y)
                    targets_found.append((x_center, y_center, w, h, dist))

                    cv2.rectangle(
                        frame,
                        (int(x_center - w / 2), int(y_center - h / 2)),
                        (int(x_center + w / 2), int(y_center + h / 2)),
                        (0, 255, 0), 2
                    )

            current_time = time.time()
            dt = current_time - last_target_time

            if targets_found:
                if current_target_id is None or current_time - last_target_time > target_memory_time:
                    best_target = min(targets_found, key=lambda x: x[4])
                    current_target_id = id(best_target)
                else:
                    current_target = None
                    for target in targets_found:
                        if last_target and abs(target[0] - last_target[0]) < 20 and abs(
                                target[1] - last_target[1]) < 20:
                            current_target = target
                            break

                    if current_target:
                        best_target = current_target
                        for target in targets_found:
                            if target[4] < best_target[4] * (1 - target_switch_threshold):
                                best_target = target
                                current_target_id = id(target)
                                last_target_time = current_time - target_memory_time
                    else:
                        best_target = min(targets_found, key=lambda x: x[4])
                        current_target_id = id(best_target)

                tx = best_target[0]
                ty = best_target[1] - (best_target[3] * 0.1)
                draw_target_point(frame, tx, ty, best_target[2], best_target[3])

                error_x = tx - screen_center_x
                error_y = ty - screen_center_y

                if last_target is not None:
                    movement_x = pid_x.compute(error_x, dt)
                    movement_y = pid_y.compute(error_y, dt)

                    if abs(error_x) > deadzone or abs(error_y) > deadzone:
                        win32api.mouse_event(win32con.MOUSEEVENTF_MOVE, int(movement_x), int(movement_y), 0, 0)

                last_target = best_target
                last_target_time = current_time
            else:
                pid_x.reset()
                pid_y.reset()
                last_target = None
                current_target_id = None

            fps_counter += 1
            if current_time - fps_start_time > 1.0:
                fps = fps_counter
                fps_counter = 0
                fps_start_time = current_time

            process_time = time.time() - start_time
            cv2.putText(frame, f"FPS: {fps} | {process_time * 1000:.1f}ms", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            # Display current target class IDs
            target_class_text = f"Target Classes: {TARGET_CLASS_IDS}"
            cv2.putText(frame, target_class_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Detection Window", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    TARGET_CLASS_IDS = [1, 3]  # Default target classes
    aggressive_aim()