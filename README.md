# Gesture Controlled Gate System

An intelligent hand-gesture controlled gate/claw system built with OpenCV, MediaPipe Tasks, PySerial, and Arduino (compatible with the RoboCore Starter Kit V8).

---

## Overview

This project detects hand gestures from a webcam stream using MediaPipe HandLandmarker in continuous video mode and sends serial commands to an Arduino micro-controller:
- **Open Hand** (3+ extended fingers) -> Sends `'1'` over Serial -> Servo moves to **0 deg** (Gate/Claw OPEN), Green LED lights up.
- **Closed Hand** (Fist / 0-1 extended fingers) -> Sends `'0'` over Serial -> Servo moves to **130 deg** (Gate/Claw CLOSED), Red LED lights up.

---

## Features

- **Continuous Video Tracking**: Runs MediaPipe Task in `RunningMode.VIDEO` for high FPS, low CPU overhead, and zero frame lag.
- **Landmark Smoothing**: Temporal Exponential Moving Average (EMA) filtering removes pixel jitter for smooth visual tracking.
- **Rotation-Invariant Finger Math**: Relative distance ratios accurately classify open vs. closed fingers regardless of hand orientation or rotation angle.
- **HUD Interface**: Real-time bounding boxes, FPS metric, finger status pills, and serial command logs.
- **Simulation Mode**: If an Arduino is not connected, the application runs seamlessly in visual simulation mode.

---

## Hardware Components and Wiring

### Components
- Arduino UNO / BlackBoard
- SG90 Micro Servo Motor (9g)
- Breadboard and Male-to-Male Jumper Wires
- Red LED and Green LED
- Two 330 Ohm Resistors

### Wiring Diagram

| Component | Pin | Arduino Connection | Notes |
| :--- | :--- | :--- | :--- |
| **SG90 Servo** | Red (VCC) | **5V** | Power supply |
| **SG90 Servo** | Brown / Black (GND) | **GND** | Ground reference |
| **SG90 Servo** | Orange / Yellow (Signal) | **Pin D9** | PWM control signal |
| **Red LED** | Anode (`+`) | **Pin D8** via 330 Ohm Resistor | Lights up when CLOSED |
| **Red LED** | Cathode (`-`) | **GND** | Ground |
| **Green LED** | Anode (`+`) | **Pin D7** via 330 Ohm Resistor | Lights up when OPEN |
| **Green LED** | Cathode (`-`) | **GND** | Ground |

---

## Software Setup and Installation

### Prerequisites
- Python 3.9+
- PlatformIO extension for VSCode (or Arduino IDE)

### Installation

```bash
# Clone or navigate to repository root
cd /path/to/gesture_controlled_gate

# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Application

Flash `arduino/gate.ino` onto your Arduino using PlatformIO or Arduino IDE, then launch the Python controller:

```bash
python main.py
```

### CLI Arguments

- `--port`: Manually specify serial port (e.g. `python main.py --port /dev/ttyACM0` or `COM3`).
- `--cam`: Specify camera index (Default: `0`).
- `--confidence`: Set detection confidence threshold (Default: `0.4`).
- `--smoothing`: Set landmark EMA smoothing factor between 0.1 and 1.0 (Default: `0.6`).
- `--no-serial`: Launch application in visual simulation mode without serial port connection.

---

## Keyboard Shortcuts

| Key | Description |
| :---: | :--- |
| **`1`** | Force **OPEN** gate (Manual Mode, Servo at 0 deg) |
| **`0`** | Force **CLOSE** gate (Manual Mode, Servo at 130 deg) |
| **`M`** | Toggle between Automatic (Gestures) and Manual Mode |
| **`C`** | Toggle auto-contrast enhancement for low-light environments |
| **`R`** | Reconnect to Arduino serial port |
| **`Q` / `ESC`** | Quit application |
