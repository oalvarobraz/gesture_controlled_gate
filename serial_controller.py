import sys
import time
import serial
import serial.tools.list_ports

class ArduinoSerialController:
    """
    Serial controller class for managing communication between Python and Arduino.
    """
    def __init__(self, port=None, baud_rate=9600, debounce_time=0.3):
        self.port = port
        self.baud_rate = baud_rate
        self.debounce_time = debounce_time
        self.serial_conn = None
        self.is_connected = False
        self.last_state = None
        self.last_send_time = 0
        
        self.connect()

    def find_arduino_port(self):
        """Scans available serial ports and identifies potential Arduino devices."""
        ports = serial.tools.list_ports.comports()
        if not ports:
            return None
        
        print("[Serial] Available ports found:")
        for p in ports:
            print(f"  - {p.device}: {p.description}")
            desc_lower = p.description.lower()
            if "arduino" in desc_lower or "ch340" in desc_lower or "usb" in desc_lower:
                print(f"[Serial] Likely Arduino detected on: {p.device}")
                return p.device
        
        return ports[0].device

    def connect(self):
        """Connects to the specified serial port or defaults to simulation mode if unavailable."""
        target_port = self.port or self.find_arduino_port()
        
        if not target_port:
            print("[Serial WARNING] No serial port detected. Running in SIMULATION mode.")
            self.is_connected = False
            return False

        try:
            print(f"[Serial] Attempting connection on {target_port} at {self.baud_rate} baud...")
            self.serial_conn = serial.Serial(target_port, self.baud_rate, timeout=1)
            time.sleep(2)
            self.is_connected = True
            self.port = target_port
            print(f"[Serial SUCCESS] Successfully connected to Arduino on {target_port}.")
            return True
        except Exception as e:
            print(f"[Serial ERROR] Connection failed on {target_port}: {e}")
            print("[Serial INFO] Continuing in SIMULATION mode.")
            self.is_connected = False
            self.serial_conn = None
            return False

    def send_command(self, state):
        """
        Sends a command byte to Arduino.
        state: 1 for OPEN, 0 for CLOSE.
        Includes debounce filtering to prevent rapid redundant serial writes.
        """
        if state not in (0, 1):
            return

        current_time = time.time()
        if state == self.last_state and (current_time - self.last_send_time) < 1.0:
            return

        if state != self.last_state and (current_time - self.last_send_time) < self.debounce_time:
            return

        cmd_char = str(state)
        self.last_state = state
        self.last_send_time = current_time

        if self.is_connected and self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.write(cmd_char.encode('utf-8'))
                state_str = "OPEN (1 -> 0 deg)" if state == 1 else "CLOSE (0 -> 130 deg)"
                print(f"[Serial SENT] Command sent: '{cmd_char}' | Gate: {state_str}")
            except Exception as e:
                print(f"[Serial ERROR] Failed to write command: {e}")
                self.is_connected = False
        else:
            state_str = "OPEN (0 deg)" if state == 1 else "CLOSE (130 deg)"
            print(f"[SIMULATION] Gate command triggered: '{cmd_char}' ({state_str})")

    def close(self):
        """Safely closes the serial connection."""
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.close()
                print("[Serial] Connection closed.")
            except Exception:
                pass
        self.is_connected = False

if __name__ == "__main__":
    controller = ArduinoSerialController()
    print("Testing command dispatch...")
    controller.send_command(1)
    time.sleep(1)
    controller.send_command(0)
    controller.close()
