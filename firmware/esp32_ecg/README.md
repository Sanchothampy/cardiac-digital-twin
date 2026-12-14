# ESP32 ECG node

## Parts
| Part | Notes |
|---|---|
| ESP32 DevKit v1 | WiFi, 12-bit ADC |
| AD8232 ECG module | single-lead analog front end with leads-off detection |
| 3 snap electrodes + 3.5 mm cable | disposable Ag/AgCl pads |
| LiPo 3.7 V + charger board (TP4056) | **battery power only while attached to a person** |
| MAX30102 (optional) | SpO2 and pulse, I2C |
| 2x 100 kΩ | battery voltage divider (optional) |

## Wiring
```
AD8232            ESP32
GND      ------>  GND
3.3V     ------>  3V3
OUTPUT   ------>  GPIO34   (ADC1: ADC2 stops working when WiFi is on)
LO+      ------>  GPIO32
LO-      ------>  GPIO33
SDN      ------>  (leave open)

MAX30102 (optional): VIN 3V3, GND, SDA GPIO21, SCL GPIO22
Battery + --[100k]--+--[100k]-- GND ; middle point -> GPIO35
```
Electrodes for lead II: red (RA) right shoulder or right wrist, yellow (LA) left shoulder or left wrist, green (RL) right hip or right leg. For a chest patch use RA below the right collarbone, LA below the left, RL on the lower left ribs.

## Build
1. `cp secrets.h.example secrets.h`, then set WiFi, server URL, patient id and key.
2. Arduino IDE: install the "esp32" board package **v3.x** and the ArduinoJson (v7) library; or open this folder in PlatformIO.
3. Upload, open the serial monitor at 115200 baud. You should see the IP address; the dashboard shows the patient live a few seconds later.

## Checks
- Electrodes off: the dashboard shows "No signal" (LO+/LO- pins pulled high).
- Hold still, breathe normally. A clean trace has visible P, QRS and T. Noise that looks like a thick fuzzy line is usually 50 Hz mains: move away from chargers and mains cables, run on battery, twist the electrode leads together.
- The firmware sends millivolts at the electrodes (ADC volts minus 1.5 V, divided by the gain of 1100). The ESP32 ADC is nonlinear near its limits; for best accuracy calibrate against a known source.

## Safety and ethics
- Battery power only. Never connect the board to a USB port of a mains-powered computer while electrodes are on a person; use a power bank.
- This is a prototype, not a medical device. Record only team members who have given written consent, and store the data securely.
- Sending over plain HTTP is for a lab network only. Use HTTPS with a certificate for anything else.
