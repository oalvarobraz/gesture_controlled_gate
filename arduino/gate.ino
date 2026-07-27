/*
  Gesture Controlled Gate / Claw Mechanism
  Arduino firmware for servo and LED indicator control via Serial communication.

  Hardware Wiring:
  - Servo Motor (SG90): Signal -> Pin D9 | VCC -> 5V | GND -> GND
  - Red LED:  Pin D8 (with 330 ohm resistor)
  - Green LED: Pin D7 (with 330 ohm resistor)
*/

#include <Servo.h>

const int SERVO_PIN = 9;
const int LED_BUILTIN_PIN = 13;
const int LED_RED_PIN = 8;
const int LED_GREEN_PIN = 7;

// Servo Angle Configuration
const int ANGLE_OPEN = 0;
const int ANGLE_CLOSED = 130;

Servo gateServo;
int currentAngle = ANGLE_CLOSED;

void setup() {
  Serial.begin(9600);
  
  pinMode(LED_BUILTIN_PIN, OUTPUT);
  pinMode(LED_RED_PIN, OUTPUT);
  pinMode(LED_GREEN_PIN, OUTPUT);
  
  gateServo.attach(SERVO_PIN);
  
  gateServo.write(ANGLE_CLOSED);
  digitalWrite(LED_BUILTIN_PIN, LOW);
  digitalWrite(LED_RED_PIN, HIGH);
  digitalWrite(LED_GREEN_PIN, LOW);
  
  Serial.println("Arduino Gate Controller initialized.");
  Serial.println("Awaiting serial commands: '1' (Open) or '0' (Close)");
}

void loop() {
  if (Serial.available() > 0) {
    char command = Serial.read();
    
    if (command == '1') {
      if (currentAngle != ANGLE_OPEN) {
        currentAngle = ANGLE_OPEN;
        gateServo.write(ANGLE_OPEN);
        
        digitalWrite(LED_BUILTIN_PIN, HIGH);
        digitalWrite(LED_GREEN_PIN, HIGH);
        digitalWrite(LED_RED_PIN, LOW);
        
        Serial.print("Status: OPEN (Angle: ");
        Serial.print(ANGLE_OPEN);
        Serial.println(" deg)");
      }
    } 
    else if (command == '0') {
      if (currentAngle != ANGLE_CLOSED) {
        currentAngle = ANGLE_CLOSED;
        gateServo.write(ANGLE_CLOSED);
        
        digitalWrite(LED_BUILTIN_PIN, LOW);
        digitalWrite(LED_GREEN_PIN, LOW);
        digitalWrite(LED_RED_PIN, HIGH);
        
        Serial.print("Status: CLOSED (Angle: ");
        Serial.print(ANGLE_CLOSED);
        Serial.println(" deg)");
      }
    }
  }
}
