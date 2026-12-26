// ENG401 - 8-channel FSR406 reader over USB serial (Wi-Fi off)
const int NUM_SENSORS = 8;
const int sensorPins[NUM_SENSORS] = {
  32, 33, 34, 35, // Seat: S1, S2, S3, S4
  4, 13, 14, 27   // Back:   B1, B2, B3, B4 (B4 reads 0 if not fitted)
};

const char* sensorNames[NUM_SENSORS] = {
  "S1", "S2", "S3", "S4", "B1", "B2", "B3", "B4"
};

const int SAMPLES = 8; // samples averaged to filter noise

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);       // 0 - 4095 resolution
  analogSetAttenuation(ADC_11db); // 0 - ~3.3V full-range measurement
  delay(500);
}

void loop() {
  Serial.print("{");
  for (int i = 0; i < NUM_SENSORS; i++) {
    long sumMv = 0;
    for (int s = 0; s < SAMPLES; s++) {
      sumMv += analogReadMilliVolts(sensorPins[i]);
      delayMicroseconds(200);
    }
    int avgMv = sumMv / SAMPLES;

    Serial.print("\"");
    Serial.print(sensorNames[i]);
    Serial.print("\":");
    Serial.print(avgMv);
    if (i < NUM_SENSORS - 1) Serial.print(",");
  }
  Serial.println("}");
  delay(100); // about 10 Hz data stream
}
