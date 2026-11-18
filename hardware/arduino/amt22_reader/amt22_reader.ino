// amt22_reader.ino -- stream a CUI / Same Sky AMT22 (AMT222B) absolute SPI encoder
// over USB serial at a fixed sample rate. Bench board (2026-11-18): Arduino Nano ESP32
// (3.3 V GPIO -- see docs/hardware/PENDULUM_ENCODER.md before wiring a 5 V encoder).
// Pin numbers D10..D13 are the same on Uno and Nano. Runbook: docs/hardware/PENDULUM_ENCODER.md.
//
// READ-ONLY: this sketch only reads the encoder. It never sends the AMT22's
// "set zero" (0x00 0x70) or "reset" (0x00 0x60) commands -- set-zero writes the
// encoder's non-volatile memory. The hanging-zero offset is applied on the host.
//
// Wiring (AMT22 6-pin cable -> Uno). CHECK against the label on your cable /
// the AMT22 datasheet before powering:
//   AMT22 pin 1  +5V   -> Uno 5V
//   AMT22 pin 2  SCLK  -> Uno D13 (SCK)
//   AMT22 pin 3  MOSI  -> Uno D11 (MOSI)
//   AMT22 pin 4  GND   -> Uno GND
//   AMT22 pin 5  MISO  -> Uno D12 (MISO)
//   AMT22 pin 6  /CS   -> Uno D10
//
// Output: one CSV line per sample, after a '#' header line at boot:
//   t_us,seq,raw_hex,ok,pos14
//     t_us    micros() at the read (uint32, wraps every ~71.6 min)
//     seq     sample counter (uint32); a jump on the host = dropped lines
//     raw_hex the full 16-bit SPI word, hex, no leading zeros
//     ok      1 if the 2 check bits verify, else 0 (e.g. encoder unplugged)
//     pos14   raw & 0x3FFF -- the 14-bit position field. A 12-bit AMT22 puts
//             its position in bits 13..2 and leaves bits 1..0 at zero, so
//             angle = pos14 / 16384 * 2*pi is correct for BOTH resolutions.
//
// Serial Monitor: set it to 1000000 baud, "Newline".

#include <SPI.h>

const uint8_t  PIN_CS            = 10;       // must stay an OUTPUT for SPI master mode anyway
const uint32_t SERIAL_BAUD       = 1000000;  // exact on a 16 MHz Uno; if your board/cable
                                             // garbles it, use 500000 here AND on the host
const uint32_t SAMPLE_PERIOD_US  = 1000;     // 1 kHz
const uint32_t SPI_CLOCK_HZ      = 500000;   // AMT22 max is 2 MHz; 500 kHz is conservative
const uint8_t  AMT22_BYTE_GAP_US = 3;        // datasheet: >= 2.5 us CS->clock, between bytes, clock->CS

uint32_t seq = 0;
uint32_t next_sample_us = 0;

uint16_t readAmt22Raw() {
  SPI.beginTransaction(SPISettings(SPI_CLOCK_HZ, MSBFIRST, SPI_MODE0));
  digitalWrite(PIN_CS, LOW);
  delayMicroseconds(AMT22_BYTE_GAP_US);
  uint8_t hi = SPI.transfer(0x00);
  delayMicroseconds(AMT22_BYTE_GAP_US);
  uint8_t lo = SPI.transfer(0x00);
  delayMicroseconds(AMT22_BYTE_GAP_US);
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();
  return ((uint16_t)hi << 8) | lo;
}

// AMT22 check bits: bit15 = odd parity of the odd bits 13..1, bit14 = odd parity
// of the even bits 12..0. Equivalently: XOR of all seven 2-bit pairs, seeded with
// 0b11, must equal the top two bits. (Same rule as hardware/amt22_stream.py.)
bool amt22ChecksumOk(uint16_t w) {
  uint16_t c = 0x3;
  for (uint8_t i = 0; i < 14; i += 2) {
    c ^= (w >> i) & 0x3;
  }
  return c == (w >> 14);
}

void setup() {
  pinMode(PIN_CS, OUTPUT);
  digitalWrite(PIN_CS, HIGH);
  SPI.begin();
  Serial.begin(SERIAL_BAUD);
  delay(300);  // AMT22 needs ~200 ms after power-up before it answers
  Serial.print(F("# amt22_reader v1 fields=t_us,seq,raw_hex,ok,pos14 period_us="));
  Serial.print(SAMPLE_PERIOD_US);
  Serial.print(F(" baud="));
  Serial.println(SERIAL_BAUD);
  next_sample_us = micros();
}

void loop() {
  uint32_t now = micros();
  if ((int32_t)(now - next_sample_us) < 0) {
    return;  // not time yet (wrap-safe comparison)
  }
  // Fixed-rate schedule; if we fell more than one period behind (a blocked
  // Serial write, say), resync instead of bursting to catch up. The host sees
  // the slip as a larger t_us step, never as a silent rate change.
  if ((uint32_t)(now - next_sample_us) > SAMPLE_PERIOD_US) {
    next_sample_us = now;
  }
  next_sample_us += SAMPLE_PERIOD_US;

  uint32_t t_us = micros();
  uint16_t raw = readAmt22Raw();
  bool ok = amt22ChecksumOk(raw);

  Serial.print(t_us);
  Serial.print(',');
  Serial.print(seq++);
  Serial.print(',');
  Serial.print(raw, HEX);
  Serial.print(',');
  Serial.print(ok ? 1 : 0);
  Serial.print(',');
  Serial.println(raw & 0x3FFF);
}
