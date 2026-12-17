// Agent Eyes firmware for the Seeed XIAO ESP32-S3 Sense with the OV5640 autofocus camera.
//
// Written 2026-10-29; first compiled and run on the bench 2026-11-14 (esp32 core 3.3.12): Wi-Fi, stream, full stills,
// button and microphone work. The pin numbers are the XIAO ESP32-S3 Sense's (Seeed's camera_pins.h,
// CAMERA_MODEL_XIAO_ESP32S3; PDM mic CLK 42, DATA 41).
//
// Build: arduino-cli compile -b esp32:esp32:XIAO_ESP32S3:PSRAM=opi (or Arduino IDE 2: board "XIAO_ESP32S3", PSRAM
// "OPI PSRAM", the default partition: 3 MB app). Library: "OV5640 Auto Focus for ESP32 Camera" (ESP32_OV5640_AF.h) for the autofocus firmware. Put the
// Wi-Fi name and password in secrets.h (#define WIFI_SSID "...", #define WIFI_PASS "..."), never in this file.
//
// HTTP on port 80, found as agent-eyes.local (mDNS); what software/agent_eyes_bridge.py reads:
//   /stream      MJPEG, 1280 x 720, served on port 81 (/stream on port 80 redirects there): a stream holds its
//                server's task for as long as it runs, so on port 80 nothing else would answer meanwhile (seen 2026-11-14).
//                ?s=10&fps=5 (the defaults): a stream ends by itself after s seconds (60 at most), fps at most 15
//
// Power (2026-11-14, the user: the board and camera get warm; continuous frames only in short bursts): the sensor goes
// to standby 5 s after the last frame, autofocus runs once before each still (not continuously), the camera's pads
// drive at 1x (Seeed's fix for the OV5640's heat, register 0x302C), the CPU runs at 160 MHz and streams end by
// themselves.
//   /capture     one JPEG: ?res=full (2560 x 1920, QSXGA, autofocus first) or ?res=720p
//   /status      JSON: battery, chip temperature, RSSI, fps, streaming, pins and utterances (counters)
//   /pin.jpg     the full-resolution still taken at the last short press of the look button
//   /voice.wav   the last thing said while the button was held (16 kHz, 16-bit mono), /voice.jpg its frame
//   /record      ?s=3: records s seconds now as if the button were held (bench tests), then answers with /status
//   /audio       the microphone live: raw 16 kHz 16-bit mono PCM (audio/L16;rate=16000) in 20 ms chunks, on port 82
//                (/audio on port 80 answers 307 to it): ?s=30 (300 at most, the client renews), ?gain=16 (1-64). The
//                offset is taken out as it streams; the LED is lit and Wi-Fi modem sleep is off while it runs. While
//                it runs the button still pins stills, but a held button records nothing (the live audio carries it)
//
// The recording LED (D0) is lit whenever a frame or sound leaves the camera or the microphone, by this code: there is
// no path that sends one with the LED dark. A thermal governor lowers the frame rate above 70 C and stops the stream
// above 80 C (chip temperature; the pod's PLA softens at about 57 C, see docs/feasibility.md).

#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiMulti.h>
#include <ESPmDNS.h>
#include "esp_http_server.h"
#include "esp_wifi.h"
#include "freertos/stream_buffer.h"
#include <ESP_I2S.h>
#include "ESP32_OV5640_AF.h"
#include "secrets.h"

// XIAO ESP32-S3 Sense camera connector
#define PWDN_GPIO_NUM -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM 10
#define SIOD_GPIO_NUM 40
#define SIOC_GPIO_NUM 39
#define Y9_GPIO_NUM 48
#define Y8_GPIO_NUM 11
#define Y7_GPIO_NUM 12
#define Y6_GPIO_NUM 14
#define Y5_GPIO_NUM 16
#define Y4_GPIO_NUM 18
#define Y3_GPIO_NUM 17
#define Y2_GPIO_NUM 15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM 47
#define PCLK_GPIO_NUM 13

const int LED_PIN = D0;          // recording LED, through 1 kOhm
const int BUTTON_PIN = D1;       // look button to GND (internal pull-up)
const int VBAT_PIN = D2;         // battery through a 2 x 100 kOhm divider
#define HAS_DIVIDER 0       // 1 once the battery divider is soldered on: until then D2 floats, and no battery reading
                            // (status battery_v) means anything or may put the board to sleep
const int MIC_CLK = 42, MIC_DATA = 41;
const uint32_t SAMPLE_RATE = 16000;
const uint32_t MAX_TALK_MS = 30000;
const uint32_t HOLD_MS = 400;    // a press longer than this is talk, shorter is a pin
// Settings that set how warm the board runs; /set changes them while it runs (heat tests, firmware/heat_test.py), and
// /status reports them. The values here are the defaults.
uint32_t xclkMHz = 20;           // the camera's master clock: the sensor's own frame rate and its power follow it
uint32_t idleMs = 1500;          // the sensor goes to standby this long after its last frame
uint32_t cpuMHz = 160;
int wifiPs = 1;                  // Wi-Fi power save: 0 none, 1 modem sleep (wakes each beacon), 2 the longest modem sleep
bool audioAwake = false;         // /audio turns Wi-Fi power save off while it streams (no cooler, no need: 2026-11-20)
uint32_t audioChunkMs = 250;     // /audio sends this much sound at a time: the radio can only rest between sends.
                                 // Heat test 2026-11-20, chip after 2 min from 41 C: 20 ms pieces 51 C (the radio
                                 // never rests), 100 ms 46 C, 250 ms 42 C, 500 ms 41 C. ?chunk= asks for another size
int txDbm = 13;                  // Wi-Fi transmit power
bool vcmRelease = false;         // after a focused still, let the lens go (its coil then draws nothing; the next fast
                                 // frame is focused far away)
const uint32_t STREAM_S = 10, STREAM_MAX_S = 60, STREAM_FPS = 5, STREAM_MAX_FPS = 15;
const uint32_t DEBOUNCE_MS = 60; // the button counts as released only after this long open: a contact that bounces
                                 // (a hand-held jumper split one 3 s hold into two recordings, 2026-11-14) stays one press

OV5640 ov5640;
I2SClass mic;
httpd_handle_t server = nullptr, streamServer = nullptr, audioServer = nullptr;
SemaphoreHandle_t micLock;                         // one reader of the microphone at a time: /audio or the button

volatile uint32_t pins = 0, utterances = 0, active = 0;    // active: requests sending frames or recording now
volatile uint32_t camBusy = 0;                             // streams filming now: the sensor stays awake for them
StreamBufferHandle_t micBuf = nullptr;                     // /audio: the microphone's sound, read by its own task so a
volatile bool micStreaming = false;                        // send that waits on the radio loses none (5 % was lost)
uint8_t *pinJpg = nullptr;   size_t pinLen = 0;
uint8_t *voiceJpg = nullptr; size_t voiceJpgLen = 0;
uint8_t *voiceWav = nullptr; size_t voiceWavLen = 0;
float fps = 0;
extern bool asleep;
bool hot = false, tooHot = false;
SemaphoreHandle_t camLock;

void ledOn()  { active++; digitalWrite(LED_PIN, HIGH); }
void ledOff() { if (active) active--; if (!active) digitalWrite(LED_PIN, LOW); }

float batteryVolts() { return analogReadMilliVolts(VBAT_PIN) * 2 / 1000.0; }

// ---------------------------------------------------------------------------------------------------- camera
bool cameraInit() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0; c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM; c.pin_pclk = PCLK_GPIO_NUM; c.pin_vsync = VSYNC_GPIO_NUM; c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM; c.pin_pwdn = PWDN_GPIO_NUM; c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = xclkMHz * 1000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_QSXGA;            // allocate for the largest frame; the stream then runs at HD
  c.jpeg_quality = 12;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  if (esp_camera_init(&c) != ESP_OK) return false;
  sensor_t *s = esp_camera_sensor_get();
  s->set_framesize(s, FRAMESIZE_HD);
  s->set_reg(s, 0x302C, 0xC0, 0x00);                         // pads at 1x drive: less heat (Seeed's OV5640 note)
  ov5640.start(s);
  ov5640.focusInit();                                        // focus firmware loaded; focus runs per still
  return true;
}

// The sensor's standby (OV5640 0x3008 bit 6, software power down: registers and the focus firmware are kept).
bool asleep = false;
uint32_t lastFrame = 0;
void sensorSleep(bool on) {
  sensor_t *s = esp_camera_sensor_get();
  s->set_reg(s, 0x3008, 0x40, on ? 0x40 : 0x00);
  asleep = on;
  if (!on) { delay(120); esp_camera_fb_return(esp_camera_fb_get()); }   // a frame to settle exposure after waking
}

// The lens let go (OV5640 focus firmware: 0x3022 = 0x08, release: it returns to rest and its coil's current stops).
void lensRelease() {
  sensor_t *s = esp_camera_sensor_get();
  s->set_reg(s, 0x3023, 0xff, 0x01);
  s->set_reg(s, 0x3022, 0xff, 0x08);
  for (int i = 0; i < 50 && s->get_reg(s, 0x3023, 0xff) != 0x00; i++) delay(5);
}

// One autofocus pass (OV5640 focus firmware: 0x3022 = 0x03 single, 0x3029 = 0x10 focused), then the lens is held.
void focusOnce() {
  sensor_t *s = esp_camera_sensor_get();
  s->set_reg(s, 0x3023, 0xff, 0x01);
  s->set_reg(s, 0x3022, 0xff, 0x03);
  for (int i = 0; i < 150 && s->get_reg(s, 0x3029, 0xff) != 0x10; i++) delay(10);
}

// A frame at `size`, then back to HD. Caller frees with esp_camera_fb_return.
camera_fb_t *grab(framesize_t size, bool focus = false) {
  xSemaphoreTake(camLock, portMAX_DELAY);
  if (asleep) sensorSleep(false);
  sensor_t *s = esp_camera_sensor_get();
  if (focus) focusOnce();
  if (size != FRAMESIZE_HD) { s->set_framesize(s, size); delay(250); esp_camera_fb_return(esp_camera_fb_get()); }
  camera_fb_t *fb = esp_camera_fb_get();
  if (size != FRAMESIZE_HD) s->set_framesize(s, FRAMESIZE_HD);
  if (focus && vcmRelease) lensRelease();
  lastFrame = millis();
  xSemaphoreGive(camLock);
  return fb;
}

uint8_t *copyToPsram(const uint8_t *src, size_t n) {
  uint8_t *p = (uint8_t *)ps_malloc(n);
  if (p) memcpy(p, src, n);
  return p;
}

// ---------------------------------------------------------------------------------------------------- http
esp_err_t sendJpeg(httpd_req_t *req, const uint8_t *buf, size_t len) {
  if (!buf) return httpd_resp_send_404(req);
  httpd_resp_set_type(req, "image/jpeg");
  return httpd_resp_send(req, (const char *)buf, len);
}

esp_err_t statusHandler(httpd_req_t *req) {
  char json[560];
  float v = batteryVolts();
  int pct = constrain((int)((v - 3.4) / (4.15 - 3.4) * 100), 0, 100);
  snprintf(json, sizeof json,
           "{\"battery_v\":%.2f,\"battery_pct\":%d,\"chip_temp_c\":%.1f,\"rssi_dbm\":%d,\"fps\":%.1f,"
           "\"streaming\":%s,\"camera_asleep\":%s,\"hot\":%s,\"uptime_s\":%lu,\"pins\":%lu,\"utterances\":%lu,"
           "\"xclk_mhz\":%lu,\"idle_ms\":%lu,\"cpu_mhz\":%lu,\"wifi_ps\":%d,\"audio_awake\":%s,\"vcm_release\":%s,"
           "\"audio_chunk_ms\":%lu,\"tx_dbm\":%d}",
           v, pct, temperatureRead(), WiFi.RSSI(), fps, active ? "true" : "false", asleep ? "true" : "false",
           hot ? "true" : "false",
           millis() / 1000, (unsigned long)pins, (unsigned long)utterances,
           (unsigned long)xclkMHz, (unsigned long)idleMs, (unsigned long)getCpuFrequencyMhz(), wifiPs,
           audioAwake ? "true" : "false", vcmRelease ? "true" : "false", (unsigned long)audioChunkMs, txDbm);
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

// /set?xclk=10&idle=1000&cpu=80&ps=1&audio_awake=0&vcm=1: the settings above, while it runs. Answers with /status.
void applyTxPower() {
  WiFi.setTxPower(txDbm <= 2 ? WIFI_POWER_2dBm : txDbm <= 5 ? WIFI_POWER_5dBm : txDbm <= 8 ? WIFI_POWER_8_5dBm
                  : txDbm <= 11 ? WIFI_POWER_11dBm : txDbm <= 13 ? WIFI_POWER_13dBm : txDbm <= 15 ? WIFI_POWER_15dBm
                  : WIFI_POWER_19_5dBm);
}
void applyWifiPs() { esp_wifi_set_ps(wifiPs == 0 ? WIFI_PS_NONE : wifiPs == 2 ? WIFI_PS_MAX_MODEM : WIFI_PS_MIN_MODEM); }
bool cameraInit();
esp_err_t setHandler(httpd_req_t *req) {
  char q[128] = "", v[12];
  httpd_req_get_url_query_str(req, q, sizeof q);
  if (httpd_query_key_value(q, "idle", v, sizeof v) == ESP_OK) idleMs = constrain(atoi(v), 200, 600000);
  if (httpd_query_key_value(q, "ps", v, sizeof v) == ESP_OK) { wifiPs = constrain(atoi(v), 0, 2); applyWifiPs(); }
  if (httpd_query_key_value(q, "audio_awake", v, sizeof v) == ESP_OK) audioAwake = atoi(v) != 0;
  if (httpd_query_key_value(q, "vcm", v, sizeof v) == ESP_OK) vcmRelease = atoi(v) != 0;
  if (httpd_query_key_value(q, "chunk", v, sizeof v) == ESP_OK) audioChunkMs = constrain(atoi(v), 20, 1000);
  if (httpd_query_key_value(q, "txp", v, sizeof v) == ESP_OK) { txDbm = constrain(atoi(v), 2, 19); applyTxPower(); }
  if (httpd_query_key_value(q, "cpu", v, sizeof v) == ESP_OK) {
    int f = atoi(v);
    if (f == 80 || f == 160 || f == 240) { cpuMHz = f; setCpuFrequencyMhz(f); }
  }
  if (httpd_query_key_value(q, "xclk", v, sizeof v) == ESP_OK) {
    int f = constrain(atoi(v), 4, 24);
    if ((uint32_t)f != xclkMHz) {                    // the camera driver is started again on the new clock
      xSemaphoreTake(camLock, portMAX_DELAY);
      esp_camera_deinit();
      xclkMHz = f;
      asleep = false;
      if (!cameraInit()) Serial.println("camera init failed");
      lastFrame = millis();
      xSemaphoreGive(camLock);
    }
  }
  return statusHandler(req);
}

esp_err_t captureHandler(httpd_req_t *req) {
  char q[32] = "";
  httpd_req_get_url_query_str(req, q, sizeof q);
  bool full = strstr(q, "res=full") != nullptr;
  ledOn();
  camera_fb_t *fb = grab(full ? FRAMESIZE_QSXGA : FRAMESIZE_HD, full);   // a full still is focused first
  esp_err_t r = fb ? sendJpeg(req, fb->buf, fb->len) : httpd_resp_send_500(req);
  if (fb) esp_camera_fb_return(fb);
  ledOff();
  return r;
}

esp_err_t streamHandler(httpd_req_t *req) {
  static const char *TYPE = "multipart/x-mixed-replace;boundary=frame";
  httpd_resp_set_type(req, TYPE);
  char q[32] = "", v[8];
  httpd_req_get_url_query_str(req, q, sizeof q);
  uint32_t secs = STREAM_S, rate = STREAM_FPS;
  if (httpd_query_key_value(q, "s", v, sizeof v) == ESP_OK) secs = constrain(atoi(v), 1, (int)STREAM_MAX_S);
  if (httpd_query_key_value(q, "fps", v, sizeof v) == ESP_OK) rate = constrain(atoi(v), 1, (int)STREAM_MAX_FPS);
  ledOn();
  camBusy++;
  esp_err_t r = ESP_OK;
  uint32_t last = millis(), t0 = millis();
  while (r == ESP_OK && !tooHot && millis() - t0 < secs * 1000) {
    uint32_t start = millis();
    camera_fb_t *fb = grab(FRAMESIZE_HD);
    if (!fb) { r = ESP_FAIL; break; }
    char head[96];
    int n = snprintf(head, sizeof head, "\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", fb->len);
    r = httpd_resp_send_chunk(req, head, n);
    if (r == ESP_OK) r = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    uint32_t now = millis();
    fps = 0.9 * fps + 0.1 * (1000.0 / max<uint32_t>(1, now - last));
    last = now;
    uint32_t gap = 1000 / (hot ? min<uint32_t>(rate, 2) : rate);   // the governor: 2 fps at most when hot
    uint32_t spent = millis() - start;
    if (spent < gap) delay(gap - spent);
  }
  if (r == ESP_OK) httpd_resp_send_chunk(req, nullptr, 0);         // the stream's end, when its time is up
  camBusy--;
  ledOff();
  return r;
}

// /stream and /audio on port 80: sent on to ports 81 and 82, where each has a server of its own
esp_err_t redirectTo(httpd_req_t *req, int port, const char *path) {
  char q[32] = "", loc[96];
  httpd_req_get_url_query_str(req, q, sizeof q);
  snprintf(loc, sizeof loc, "http://%s:%d%s%s%s", WiFi.localIP().toString().c_str(), port, path, q[0] ? "?" : "", q);
  httpd_resp_set_status(req, "307 Temporary Redirect");
  httpd_resp_set_hdr(req, "Location", loc);
  return httpd_resp_send(req, nullptr, 0);
}
esp_err_t streamRedirect(httpd_req_t *req) { return redirectTo(req, 81, "/stream"); }
esp_err_t audioRedirect(httpd_req_t *req)  { return redirectTo(req, 82, "/audio"); }

// /audio on port 82: the microphone live, 20 ms chunks of raw PCM, the offset removed as it goes and a fixed gain
esp_err_t audioHandler(httpd_req_t *req) {
  char q[48] = "", v[8];
  httpd_req_get_url_query_str(req, q, sizeof q);
  uint32_t secs = 30; float gain = 16;
  if (httpd_query_key_value(q, "s", v, sizeof v) == ESP_OK) secs = constrain(atoi(v), 1, 300);
  if (httpd_query_key_value(q, "gain", v, sizeof v) == ESP_OK) gain = constrain(atof(v), 1.0, 64.0);
  if (xSemaphoreTake(micLock, pdMS_TO_TICKS(500)) != pdTRUE) {
    httpd_resp_set_status(req, "409 Conflict");
    return httpd_resp_sendstr(req, "the microphone is recording a held button");
  }
  httpd_resp_set_type(req, "audio/L16;rate=16000;channels=1");
  ledOn();
  if (audioAwake) esp_wifi_set_ps(WIFI_PS_NONE);    // power save delays what comes IN by a beacon interval; the audio
                                                    // goes OUT, so it may not need this: audio_awake=0 keeps the save
  uint32_t chunk = audioChunkMs;
  if (httpd_query_key_value(q, "chunk", v, sizeof v) == ESP_OK) chunk = constrain(atoi(v), 20, 1000);
  size_t want = SAMPLE_RATE / 1000 * chunk;         // samples in one send
  int16_t *buf = (int16_t *)ps_malloc(want * 2);
  float dc = NAN;                                   // seeded from the first chunk: from 0 the start thumped
  esp_err_t r = buf ? ESP_OK : ESP_FAIL;
  uint32_t t0 = millis();
  xStreamBufferReset(micBuf);
  micStreaming = true;
  while (r == ESP_OK && millis() - t0 < secs * 1000) {
    size_t have = 0;                                // bytes: the microphone's task fills micBuf, sent `chunk` at a time
    uint32_t tw = millis();
    while (have < want * 2 && millis() - tw < chunk + 500)
      have += xStreamBufferReceive(micBuf, (uint8_t *)buf + have, want * 2 - have, pdMS_TO_TICKS(50));
    size_t n = have / 2;
    if (isnan(dc) && n) { int32_t sum = 0; for (size_t i = 0; i < n; i++) sum += buf[i]; dc = (float)sum / n; }
    for (size_t i = 0; i < n; i++) {
      dc += (buf[i] - dc) / 1024.0f;                // a slow running mean: the offset, not the voice
      buf[i] = (int16_t)constrain((int32_t)((buf[i] - dc) * gain), -32768, 32767);
    }
    if (n) r = httpd_resp_send_chunk(req, (const char *)buf, n * 2);
  }
  micStreaming = false;
  free(buf);
  if (r == ESP_OK) httpd_resp_send_chunk(req, nullptr, 0);
  applyWifiPs();
  ledOff();
  xSemaphoreGive(micLock);
  return r;
}

// /record?s=3: record s seconds now, as a held button would (bench tests without touching the pads); answers when done
void recordWhileHeld();
extern uint32_t recordUntil;
esp_err_t recordHandler(httpd_req_t *req) {
  char q[16] = "", v[8];
  int secs = 3;
  if (httpd_req_get_url_query_str(req, q, sizeof q) == ESP_OK && httpd_query_key_value(q, "s", v, sizeof v) == ESP_OK)
    secs = constrain(atoi(v), 1, 30);
  recordUntil = millis() + secs * 1000;
  recordWhileHeld();
  return statusHandler(req);
}

esp_err_t pinHandler(httpd_req_t *req)       { return sendJpeg(req, pinJpg, pinLen); }
esp_err_t voiceJpgHandler(httpd_req_t *req)  { return sendJpeg(req, voiceJpg, voiceJpgLen); }
esp_err_t voiceWavHandler(httpd_req_t *req) {
  if (!voiceWav) return httpd_resp_send_404(req);
  httpd_resp_set_type(req, "audio/wav");
  return httpd_resp_send(req, (const char *)voiceWav, voiceWavLen);
}

void startServer() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.max_open_sockets = 5;
  cfg.max_uri_handlers = 12;
  cfg.lru_purge_enable = true;
  if (httpd_start(&server, &cfg) != ESP_OK) return;
  struct { const char *uri; esp_err_t (*fn)(httpd_req_t *); } routes[] = {
      {"/status", statusHandler}, {"/set", setHandler}, {"/capture", captureHandler}, {"/stream", streamRedirect},
      {"/record", recordHandler}, {"/audio", audioRedirect}, {"/pin.jpg", pinHandler}, {"/voice.jpg", voiceJpgHandler}, {"/voice.wav", voiceWavHandler}};
  for (auto &rt : routes) {
    httpd_uri_t u = {.uri = rt.uri, .method = HTTP_GET, .handler = rt.fn, .user_ctx = nullptr};
    httpd_register_uri_handler(server, &u);
  }
  httpd_config_t sc = HTTPD_DEFAULT_CONFIG();       // the stream's own server
  sc.server_port = 81;
  sc.ctrl_port = cfg.ctrl_port + 1;
  sc.max_open_sockets = 3;
  sc.lru_purge_enable = true;
  if (httpd_start(&streamServer, &sc) == ESP_OK) {
    httpd_uri_t u = {.uri = "/stream", .method = HTTP_GET, .handler = streamHandler, .user_ctx = nullptr};
    httpd_register_uri_handler(streamServer, &u);
  }
  httpd_config_t ac = HTTPD_DEFAULT_CONFIG();       // the microphone's own server
  ac.server_port = 82;
  ac.ctrl_port = cfg.ctrl_port + 2;
  ac.max_open_sockets = 2;
  ac.lru_purge_enable = true;
  if (httpd_start(&audioServer, &ac) == ESP_OK) {
    httpd_uri_t u = {.uri = "/audio", .method = HTTP_GET, .handler = audioHandler, .user_ctx = nullptr};
    httpd_register_uri_handler(audioServer, &u);
  }
}

// ---------------------------------------------------------------------------------------------------- the button
// Held: closed now, or open for less than DEBOUNCE_MS since it was last closed.
uint32_t lastClosed = 0;
bool held() {
  if (digitalRead(BUTTON_PIN) == LOW) { lastClosed = millis(); return true; }
  return millis() - lastClosed < DEBOUNCE_MS;
}

void pinFrame() {
  ledOn();
  camera_fb_t *fb = grab(FRAMESIZE_QSXGA, true);
  if (fb) {
    free(pinJpg);
    pinJpg = copyToPsram(fb->buf, fb->len); pinLen = pinJpg ? fb->len : 0;
    esp_camera_fb_return(fb);
    pins++;
  }
  ledOff();
}

uint32_t recordUntil = 0;     // /record: a recording of fixed length with no button (bench tests), 0 = the button's
void recordWhileHeld() {
  if (xSemaphoreTake(micLock, 0) != pdTRUE) {      // /audio is streaming the microphone: it carries the voice
    recordUntil = 0;
    return;
  }
  ledOn();
  camera_fb_t *fb = grab(FRAMESIZE_HD);             // what the wearer looks at as they start talking
  if (fb) { free(voiceJpg); voiceJpg = copyToPsram(fb->buf, fb->len); voiceJpgLen = voiceJpg ? fb->len : 0;
            esp_camera_fb_return(fb); }
  size_t cap = SAMPLE_RATE * 2 * MAX_TALK_MS / 1000;
  uint8_t *pcm = (uint8_t *)ps_malloc(cap);
  size_t n = 0;
  uint32_t t0 = millis();
  while (pcm && (recordUntil ? millis() < recordUntil : held()) && millis() - t0 < MAX_TALK_MS) {
    n += mic.readBytes((char *)pcm + n, min<size_t>(1024, cap - n));
    if ((millis() / 250) % 2) digitalWrite(LED_PIN, LOW); else digitalWrite(LED_PIN, HIGH);   // blink: sound on
  }
  if (pcm && n > SAMPLE_RATE / 2) {                  // half a second at least
    int16_t *smp = (int16_t *)pcm;                   // the PDM microphone's output sits about 1440 above zero
    size_t ns = n / 2;                               // (measured 2026-11-14): take its mean out
    int64_t sum = 0;
    for (size_t i = 0; i < ns; i++) sum += smp[i];
    int32_t mean = (int32_t)(sum / (int64_t)ns);
    int32_t peak = 1;
    for (size_t i = 0; i < ns; i++) peak = max<int32_t>(peak, abs((int32_t)smp[i] - mean));
    // Level: the microphone is quiet (speech at glasses distance peaked near 1000 of 32767, 2026-11-14), so each
    // recording is scaled until its loudest sample reaches half of full scale, by 32 at most (room noise stays noise)
    float gain = constrain(16384.0f / peak, 1.0f, 32.0f);
    for (size_t i = 0; i < ns; i++) smp[i] = (int16_t)constrain((int32_t)(((int32_t)smp[i] - mean) * gain), -32768, 32767);
    free(voiceWav);
    voiceWavLen = 44 + n;
    voiceWav = (uint8_t *)ps_malloc(voiceWavLen);
    if (voiceWav) {
      uint32_t r = SAMPLE_RATE, br = SAMPLE_RATE * 2, sz = 36 + n, dn = n, fmt = 16;
      uint16_t pcmf = 1, ch = 1, ba = 2, bits = 16;
      uint8_t *h = voiceWav;
      memcpy(h, "RIFF", 4); memcpy(h + 4, &sz, 4); memcpy(h + 8, "WAVEfmt ", 8); memcpy(h + 16, &fmt, 4);
      memcpy(h + 20, &pcmf, 2); memcpy(h + 22, &ch, 2); memcpy(h + 24, &r, 4); memcpy(h + 28, &br, 4);
      memcpy(h + 32, &ba, 2); memcpy(h + 34, &bits, 2); memcpy(h + 36, "data", 4); memcpy(h + 40, &dn, 4);
      memcpy(h + 44, pcm, n);
      utterances++;
    }
  }
  free(pcm);
  recordUntil = 0;
  ledOff();
  xSemaphoreGive(micLock);
}

// The microphone for /audio: read 20 ms at a time into micBuf, whatever the sender is waiting for.
void micTask(void *) {
  static int16_t b[320];
  for (;;) {
    if (!micStreaming) { delay(10); continue; }
    size_t n = mic.readBytes((char *)b, sizeof b);
    if (n) xStreamBufferSend(micBuf, b, n, 0);      // full (2 s unsent): this piece is dropped
  }
}

void buttonTask(void *) {
  for (;;) {
    if (digitalRead(BUTTON_PIN) == LOW) {
      uint32_t t0 = millis();
      while (held() && millis() - t0 < HOLD_MS) delay(5);
      if (held()) recordWhileHeld();
      else pinFrame();
      while (held()) delay(5);
    }
    delay(10);
  }
}

// ---------------------------------------------------------------------------------------------------- setup, loop
void setup() {
  setCpuFrequencyMhz(cpuMHz);                       // Wi-Fi and the camera need no more than 160
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT); digitalWrite(LED_PIN, LOW);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  analogReadResolution(12);
  camLock = xSemaphoreCreateMutex();
  micLock = xSemaphoreCreateMutex();
  if (!cameraInit()) Serial.println("camera init failed");
  else sensorSleep(true);                           // asleep until a frame is asked for, also while Wi-Fi is not yet joined
  mic.setPinsPdmRx(MIC_CLK, MIC_DATA);
  if (!mic.begin(I2S_MODE_PDM_RX, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO))
    Serial.println("microphone init failed");
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(true);                              // modem sleep between frames
  // secrets.h may name a second network (WIFI_SSID2, WIFI_PASS2): the glasses join whichever they find
  static WiFiMulti nets;
  nets.addAP(WIFI_SSID, WIFI_PASS);
#ifdef WIFI_SSID2
  nets.addAP(WIFI_SSID2, WIFI_PASS2);
#endif
  while (nets.run() != WL_CONNECTED) delay(500);
  applyTxPower();                                   // 13 dBm: a room, not a field: less heat and RF near the head
  MDNS.begin("agent-eyes");
  MDNS.addService("http", "tcp", 80);
  startServer();
  micBuf = xStreamBufferCreate(SAMPLE_RATE * 2 * 2, 1);
  xTaskCreatePinnedToCore(micTask, "mic", 4096, nullptr, 5, nullptr, 1);
  xTaskCreatePinnedToCore(buttonTask, "button", 8192, nullptr, 2, nullptr, 0);
  Serial.printf("agent-eyes ready at http://%s (agent-eyes.local)\n", WiFi.localIP().toString().c_str());
}

void loop() {
  if (!asleep && !camBusy && millis() - lastFrame > idleMs &&   // (not `active`: /audio counts there too, and the
      // sensor never slept while the microphone streamed, 2026-11-20)
      xSemaphoreTake(camLock, 0) == pdTRUE) {     // nothing taking frames: the sensor to standby
    sensorSleep(true);
    xSemaphoreGive(camLock);
  }
  float t = temperatureRead();
  hot = t > 70 || (hot && t > 65);
  tooHot = t > 80;
  // Cell nearly empty: deep sleep, woken by switching off and on. Only once a cell has been seen (above 3.6 V since
  // power-up) and after 10 low readings in a row: with no cell or no divider D2 floats, and a hand near it read as
  // 2.5-3.4 V and put the board to sleep on the bench (USB and Wi-Fi gone until replugged, 2026-11-14).
#if HAS_DIVIDER
  static bool cellSeen = false;
  static int low = 0;
  float vb = batteryVolts();
  if (vb > 3.6) cellSeen = true;
  low = (cellSeen && vb < 3.40) ? low + 1 : 0;
  if (low >= 10) {
    digitalWrite(LED_PIN, LOW);
    esp_deep_sleep_start();
  }
#endif
  delay(250);
}
