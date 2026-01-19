# Real-Time Object Detection & Tracking System

A high-performance computer vision application demonstrating real-time object detection and precision tracking using YOLOv8 and PID control algorithms.

## Features

- **Real-time Object Detection**: YOLOv8 model integration with CUDA acceleration
- **PID Controller**: Smooth tracking with Proportional-Integral-Derivative control
- **Screen Capture Pipeline**: Low-latency frame capture using MSS library
- **Dynamic Target Selection**: Distance-based prioritization algorithm
- **Performance Optimized**: 60+ FPS with GPU acceleration

## Technical Stack

- Python 3.10+
- PyTorch + CUDA
- Ultralytics YOLOv8
- OpenCV
- NumPy

## Installation

```bash
pip install -r requirements.txt
```

## Model

This project requires a YOLOv8 trained model. Place your `best.pt` file in the root directory.

## Usage

```bash
python main.py
```

## Key Components

| Component | Description |
|-----------|-------------|
| `Vector` class | 3D vector mathematics for position calculations |
| `PIDController` | Tunable PID for smooth movement interpolation |
| Detection Pipeline | Real-time inference with configurable confidence |

## Performance

- Detection Region: 300x180 pixels
- Latency: <16ms per frame
- FPS: 60+ with CUDA

## License

MIT
