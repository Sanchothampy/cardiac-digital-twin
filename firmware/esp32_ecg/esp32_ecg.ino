/*
 * CardioTwin ESP32 ECG node (AD8232 + optional MAX30102)
 *
 * Samples ECG at 250 Hz on a hardware timer, batches 1 second, and POSTs JSON to /api/ingest.
 * Copy secrets.h.example to secrets.h and fill it in before building.
 *
 * Arduino IDE: board "ESP32 Dev Module", libraries: ArduinoJson (v7), SparkFun MAX3010x (only if USE_MAX30102).
 * PlatformIO:  see platformio.ini.
 *
 * SAFETY: power the board from a battery or a USB power bank, never from mains while electrodes
 * are attached to a person. This is a prototype, not a medical device.
 */
#include <WiFi.h>
#include <HTTPClient.h>
#include <WiFiClientSecure.h>
#include <ArduinoJson.h>
#include "secrets.h"

#define USE_MAX30102 0   // set to 1 if a MAX30102 is wired to I2C (SDA 21, SCL 22)

#if USE_MAX30102
#include <Wire.h>
#include "MAX30105.h"
#include "spo2_algorithm.h"
MAX30105 pox;
#endif

// ---- Pins (ESP32 DevKit v1) ----
const int PIN_ECG = 34;       // AD8232 OUTPUT -> ADC1 (ADC2 conflicts with WiFi)
const int PIN_LO_PLUS = 32;   // AD8232 LO+
const int PIN_LO_MINUS = 33;  // AD8232 LO-
const int PIN_BATT = 35;      // battery through a 100k/100k divider (optional)

// ---- Sampling ----
const int FS = 250;
const int BATCH = FS;         // 1 second per POST
const float VREF_AD8232 = 1.5f;   // AD8232 output rests at ~REFOUT (1.5 V)
const float GAIN = 1100.0f;       // AD8232 fixed gain (V/V)

volatile uint16_t ringBuf[BATCH * 4];
volatile uint32_t head = 0, tail = 0;
volatile bool leadsOffNow = false;
hw_timer_t *timer = nullptr;
portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;

void IRAM_ATTR onTimer() {
  portENTER_CRITICAL_ISR(&mux);
  leadsOffNow = digitalRead(PIN_LO_PLUS) || digitalRead(PIN_LO_MINUS);
  ringBuf[head % (BATCH * 4)] = leadsOffNow ? 2048 : analogRead(PIN_ECG);
  head++;
  portEXIT_CRITICAL_ISR(&mux);
}

float adcToMilliVolts(uint16_t raw) {
  // 12-bit ADC with 11 dB attenuation ~ 0..3.1 V (roughly linear in the middle; calibrate for accuracy)
  float volts = raw / 4095.0f * 3.1f;
  return (volts - VREF_AD8232) / GAIN * 1000.0f;   // millivolts at the electrodes
}

int batteryPercent() {
  float v = analogRead(PIN_BATT) / 4095.0f * 3.1f * 2.0f;  // undo the divider
  return constrain((int)((v - 3.3f) / (4.2f - 3.3f) * 100), 0, 100);
}

void connectWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("WiFi");
  for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) { delay(500); Serial.print("."); }
  Serial.println(WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString() : " failed");
}

float readSpo2() {
#if USE_MAX30102
  static float last = NAN;
  // Left as an exercise: collect 100 IR/red samples with pox.getIR()/getRed(), call
  // maxim_heart_rate_and_oxygen_saturation(), and keep the last valid SpO2.
  return last;
#else
  return NAN;
#endif
}

bool postBatch(const float *mv, int n, bool leadsOff) {
  if (WiFi.status() != WL_CONNECTED) return false;
  JsonDocument doc;
  doc["patient_id"] = PATIENT_ID;
  doc["fs"] = FS;
  doc["leads_off"] = leadsOff;
  doc["battery"] = batteryPercent();
  float s = readSpo2();
  if (!isnan(s)) doc["spo2"] = s;
  JsonArray a = doc["ecg"].to<JsonArray>();
  for (int i = 0; i < n; i++) a.add(serialized(String(mv[i], 3)));

  String body;
  serializeJson(doc, body);

  HTTPClient http;
  WiFiClientSecure tls;
  WiFiClient plain;
  bool https = String(SERVER_URL).startsWith("https");
  if (https) { tls.setCACert(ROOT_CA); http.begin(tls, String(SERVER_URL) + "/api/ingest"); }
  else       { http.begin(plain, String(SERVER_URL) + "/api/ingest"); }
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-Device-Key", DEVICE_KEY);
  http.setTimeout(4000);
  int code = http.POST(body);
  http.end();
  if (code != 200) Serial.printf("POST failed: %d\n", code);
  return code == 200;
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LO_PLUS, INPUT);
  pinMode(PIN_LO_MINUS, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ECG, ADC_11db);
  connectWifi();

#if USE_MAX30102
  Wire.begin();
  if (!pox.begin(Wire, I2C_SPEED_FAST)) Serial.println("MAX30102 not found");
  pox.setup(60, 4, 2, 100, 411, 4096);
#endif

  timer = timerBegin(1000000);                 // 1 MHz tick (arduino-esp32 v3 API)
  timerAttachInterrupt(timer, &onTimer);
  timerAlarm(timer, 1000000 / FS, true, 0);    // every 4 ms
}

void loop() {
  static float mv[BATCH];
  static uint32_t consumed = 0;
  uint32_t avail;
  portENTER_CRITICAL(&mux); avail = head - consumed; portEXIT_CRITICAL(&mux);

  if (avail >= (uint32_t)BATCH) {
    bool leadsOff;
    portENTER_CRITICAL(&mux);
    for (int i = 0; i < BATCH; i++) mv[i] = adcToMilliVolts(ringBuf[(consumed + i) % (BATCH * 4)]);
    consumed += BATCH;
    leadsOff = leadsOffNow;
    portEXIT_CRITICAL(&mux);
    if (WiFi.status() != WL_CONNECTED) connectWifi();
    postBatch(mv, BATCH, leadsOff);
    if (head - consumed > (uint32_t)BATCH * 3) consumed = head - BATCH;  // drop old samples if we fell behind
  }
  delay(5);
}
