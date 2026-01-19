# Real-Time Object Detection & Tracking System

A high-performance computer vision application demonstrating real-time object detection and precision tracking using YOLOv8 and PID control algorithms. Designed for low-latency inference with GPU acceleration.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Technical Stack](#technical-stack)
- [Installation](#installation)
- [Model Setup](#model-setup)
- [Usage](#usage)
- [Configuration](#configuration)
- [How It Works](#how-it-works)
- [Performance](#performance)
- [Project Structure](#project-structure)
- [License](#license)

## Features

- **Real-time Object Detection**: YOLOv8 integration with CUDA acceleration for fast inference
- **PID Controller**: Smooth and precise tracking using Proportional-Integral-Derivative control
- **Screen Capture Pipeline**: Low-latency frame capture using MSS library
- **Dynamic Target Selection**: Distance-based prioritization with target memory
- **Multi-class Support**: Configurable target class filtering
- **Performance Optimized**: 60+ FPS with GPU acceleration and memory optimization

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Screen Capture │────>│  YOLOv8 Model    │────>│ Target Selection│
│     (MSS)       │     │  (CUDA/GPU)      │     │   Algorithm     │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
┌─────────────────┐     ┌──────────────────┐              │
│  Visualization  │<────│  PID Controller  │<─────────────┘
│   (OpenCV)      │     │   (Smoothing)    │
└─────────────────┘     └──────────────────┘
```

## Technical Stack

| Technology | Purpose |
|------------|---------|
| Python 3.10+ | Core language |
| PyTorch + CUDA | Deep learning framework with GPU support |
| Ultralytics YOLOv8 | Object detection model |
| OpenCV | Image processing and visualization |
| MSS | Fast screen capture |
| NumPy | Numerical computations |

## Installation

### Prerequisites

- Python 3.10 or higher
- NVIDIA GPU with CUDA support (recommended)
- CUDA Toolkit 11.8+ (for GPU acceleration)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/cs2-object-detection.git
cd cs2-object-detection
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify CUDA Installation

```bash
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

## Model Setup

This project requires a YOLOv8 trained model. You have two options:

### Option 1: Use Pre-trained YOLOv8 Model

```bash
# Download pre-trained model
pip install ultralytics
yolo detect download model=yolov8n.pt
```

Then rename or copy to `best.pt`:

```bash
cp yolov8n.pt best.pt
```

### Option 2: Train Your Own Model

```bash
# Prepare your dataset in YOLO format:
# dataset/
#   ├── train/
#   │   ├── images/
#   │   └── labels/
#   └── val/
#       ├── images/
#       └── labels/

# Train the model
yolo detect train data=dataset.yaml model=yolov8n.pt epochs=100 imgsz=640
```

### Option 3: Export to TensorRT (Maximum Performance)

```bash
# Export to TensorRT engine for faster inference
yolo export model=best.pt format=engine device=0
```

The application will automatically detect and use `.engine` file if available.

## Usage

### Basic Usage

```bash
python main.py
```

### Keyboard Controls

| Key | Action |
|-----|--------|
| `T` | Set target to class 1 only |
| `Y` | Set target to class 3 only |
| `U` | Set target to class 1 and 3 |
| `Q` | Quit application |

### Expected Output

```
CUDA is available. Using GPU: NVIDIA GeForce RTX 3080
Using model: /path/to/best.pt
FPS: 65 | 15.2ms
```

## Configuration

You can modify these parameters in `main.py`:

### Screen Region

```python
screen_width, screen_height = 1280, 960
region_width, region_height = 300, 180
```

### Detection Settings

```python
model.conf = 0.65    # Confidence threshold (0.0 - 1.0)
model.iou = 0.45     # IoU threshold for NMS
model.max_det = 100  # Maximum detections per frame
```

### PID Controller Tuning

```python
kp, ki, kd = 4, 0, 0  # Proportional, Integral, Derivative gains
```

| Parameter | Effect |
|-----------|--------|
| Higher `kp` | Faster response, may overshoot |
| Higher `ki` | Eliminates steady-state error |
| Higher `kd` | Reduces overshoot, smoother motion |

### Target Classes

```python
TARGET_CLASS_IDS = [1, 3]  # YOLO class IDs to track
```

## How It Works

### 1. Screen Capture

The MSS library captures a specific region of the screen with minimal latency:

```python
screenshot = np.array(sct.grab(region))
frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)
```

### 2. Object Detection

YOLOv8 processes the frame using GPU acceleration:

```python
with torch.amp.autocast('cuda', enabled=True):
    results = model(frame, verbose=False)
```

### 3. Target Selection Algorithm

Targets are prioritized by distance from screen center with temporal consistency:

```python
# Find closest target to center
best_target = min(targets_found, key=lambda x: x[4])  # x[4] = distance

# Target memory prevents rapid switching
if current_time - last_target_time > target_memory_time:
    # Allow target switch
```

### 4. PID Control

Smooth tracking is achieved through PID control:

```python
class PIDController:
    def compute(self, error, dt):
        p_term = self.kp * error
        self.integral += error * dt
        i_term = self.ki * self.integral
        d_term = self.kd * (error - self.prev_error) / dt
        return p_term + i_term + d_term
```

### 5. Vector Mathematics

Custom Vector class handles 3D position calculations:

```python
class Vector:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def length(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)
```

## Performance

### Benchmarks

| Configuration | FPS | Latency |
|---------------|-----|---------|
| RTX 3080 + YOLOv8n | 60+ | <16ms |
| RTX 3080 + TensorRT | 100+ | <10ms |
| GTX 1660 + YOLOv8n | 45+ | <22ms |

### Optimization Techniques Used

1. **CUDA Acceleration**: All inference runs on GPU
2. **Mixed Precision**: FP16 inference with `torch.amp.autocast`
3. **Memory Management**: `torch.cuda.empty_cache()` prevents memory buildup
4. **Small Detection Region**: 300x180 pixels reduces computation
5. **Efficient Screen Capture**: MSS library optimized for speed

## Project Structure

```
cs2-object-detection/
├── main.py              # Main application entry point
├── requirements.txt     # Python dependencies
├── README.md            # Documentation
├── .gitignore           # Git ignore rules
└── best.pt              # YOLOv8 model (not included, see Model Setup)
```

## Key Components

### PIDController Class

Implements a standard PID control algorithm for smooth tracking:

- **Proportional (P)**: Immediate response to error
- **Integral (I)**: Accumulates error over time
- **Derivative (D)**: Predicts future error based on rate of change

### Vector Class

Provides 3D vector operations:

- Addition, subtraction, multiplication
- Length calculation
- Used for position and movement calculations

## Troubleshooting

### CUDA Not Available

```bash
# Check CUDA installation
nvidia-smi
nvcc --version

# Reinstall PyTorch with CUDA
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

### Low FPS

1. Reduce detection region size
2. Use TensorRT export
3. Lower confidence threshold
4. Check GPU utilization with `nvidia-smi`

### Model Not Found

Ensure `best.pt` exists in the project root directory.

## License

MIT License - feel free to use and modify for your projects.

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)
