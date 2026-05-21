# AeroPointer VR

Zero-friction webcam-based hand-tracking for OS-level mouse control.

## Installation

1. Ensure you have Python 3.8+ installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the application:
```bash
python main.py
```

## Gesture Matrix

- **Move Cursor:** Move your index finger tip.
- **Left Click:** Pinch Index finger and Thumb tips together.
- **Right Click:** Pinch Middle finger and Thumb tips together.
- **Drag & Move:** Form a closed fist.
- **Scrolling:** Extend Index and Middle fingers, then move hand vertically.

## Safety Feature
- **Fail-Safe:** Move your physical mouse to any corner of the screen to instantly kill the process.
- **Exit:** Press `ESC` on the HUD window to close.
