import argparse
import time
import sys
import cv2

from hand_detector import HandDetector
from serial_controller import ArduinoSerialController

def parse_args():
    parser = argparse.ArgumentParser(description="Gesture Controlled Gate System - OpenCV + MediaPipe")
    parser.add_argument("--port", type=str, default=None, help="Arduino serial port (e.g. /dev/ttyACM0 or COM3). Default: Auto-detect")
    parser.add_argument("--baud", type=int, default=9600, help="Baud rate for serial communication (Default: 9600)")
    parser.add_argument("--cam", type=int, default=0, help="Camera index (Default: 0)")
    parser.add_argument("--confidence", type=float, default=0.4, help="Hand detection confidence threshold (Default: 0.4)")
    parser.add_argument("--smoothing", type=float, default=0.6, help="Landmark EMA smoothing factor (Default: 0.6)")
    parser.add_argument("--no-serial", action="store_true", help="Run in simulation mode without Arduino serial connection")
    return parser.parse_args()

def main():
    args = parse_args()

    print("==========================================================")
    print("      GESTURE CONTROLLED GATE SYSTEM (AI VISION)         ")
    print("==========================================================")
    print(" Keyboard Controls:")
    print("   [Q] or [ESC] : Quit application")
    print("   [1]          : Force OPEN gate (Manual Mode)")
    print("   [0]          : Force CLOSE gate (Manual Mode)")
    print("   [M]          : Toggle Automatic / Manual Mode")
    print("   [C]          : Toggle Auto-Contrast Enhance")
    print("   [R]          : Reconnect Serial Port")
    print("==========================================================\n")

    if args.no_serial:
        print("[System] Option --no-serial enabled. Starting without serial connection.")
        serial_ctrl = ArduinoSerialController(port=None)
        serial_ctrl.is_connected = False
    else:
        serial_ctrl = ArduinoSerialController(port=args.port, baud_rate=args.baud)

    print(f"[System] Initializing MediaPipe Detector (Confidence: {args.confidence} | Smoothing: {args.smoothing})...")
    detector = HandDetector(min_confidence=args.confidence, smoothing_factor=args.smoothing)

    print(f"[System] Opening camera stream (ID: {args.cam})...")
    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open camera ID {args.cam}.")
        print("Hint: Specify an alternative camera using '--cam 1'")
        serial_ctrl.close()
        detector.close()
        sys.exit(1)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)

    prev_time = time.time()
    fps = 0

    manual_mode = False
    auto_contrast = False
    current_gate_state = 0
    
    target_state = None
    state_frame_count = 0
    REQUIRED_STABLE_FRAMES = 2

    print("[System] System initialized successfully. Displaying video stream...\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
            prev_time = curr_time

            gesture_name, detected_state, finger_count, finger_states, result, bbox = detector.process_frame(
                frame, auto_contrast=auto_contrast
            )

            if not manual_mode:
                if detected_state is not None:
                    if detected_state == target_state:
                        state_frame_count += 1
                    else:
                        target_state = detected_state
                        state_frame_count = 1

                    if state_frame_count >= REQUIRED_STABLE_FRAMES:
                        if current_gate_state != target_state:
                            current_gate_state = target_state
                            serial_ctrl.send_command(current_gate_state)

            frame = detector.draw_landmarks(
                frame, result, current_gate_state, gesture_name, finger_count, finger_states, bbox
            )

            h, w, _ = frame.shape
            mode_str = "MODE: MANUAL (1/0)" if manual_mode else "MODE: AUTOMATIC"
            serial_str = f"SERIAL: {serial_ctrl.port}" if serial_ctrl.is_connected else "SERIAL: SIMULATION"
            
            cv2.rectangle(frame, (w - 140, 15), (w - 15, 45), (20, 20, 30), -1)
            cv2.rectangle(frame, (w - 140, 15), (w - 15, 45), (0, 255, 200), 1)
            cv2.putText(frame, f"FPS: {int(fps)}", (w - 125, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2)
            
            cv2.putText(frame, mode_str, (w - 380, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0) if manual_mode else (0, 255, 255), 1)
            cv2.putText(frame, serial_str, (w - 380, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0) if serial_ctrl.is_connected else (150, 150, 150), 1)

            cv2.putText(frame, "[Q]: Quit | [1]: Open | [0]: Close | [M]: Mode | [C]: Contrast | [R]: Reconnect", 
                        (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

            cv2.imshow("Gesture Controlled Gate System - MediaPipe PRO", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('1'):
                manual_mode = True
                current_gate_state = 1
                serial_ctrl.send_command(1)
            elif key == ord('0'):
                manual_mode = True
                current_gate_state = 0
                serial_ctrl.send_command(0)
            elif key == ord('m') or key == ord('M'):
                manual_mode = not manual_mode
                print(f"[System] Mode set to: {'MANUAL' if manual_mode else 'AUTOMATIC'}")
            elif key == ord('c') or key == ord('C'):
                auto_contrast = not auto_contrast
                print(f"[System] Auto contrast enhancement {'ENABLED' if auto_contrast else 'DISABLED'}")
            elif key == ord('r') or key == ord('R'):
                serial_ctrl.connect()

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        serial_ctrl.close()
        detector.close()
        print("[System] Resources released successfully.")

if __name__ == "__main__":
    main()
