#pragma once

#include "esphome/core/component.h"
#include "esphome/core/automation.h"
#include "esphome/core/ring_buffer.h"
#include "esphome/components/microphone/microphone.h"
#include "esphome/components/media_player/media_player.h"

#include "esp_websocket_client.h"

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace esphome {
namespace gemini_proxy {

// Protocol: ESP32→Proxy
static const uint8_t MSG_AUDIO_IN = 0x01;
static const uint8_t MSG_AUDIO_END = 0x02;
static const uint8_t MSG_BARGE_IN = 0x03;
static const uint8_t MSG_CAPTURE_START = 0x10;
static const uint8_t MSG_HELLO = 0x11;  // capability negotiation (JSON)

// Protocol: Proxy→ESP32
static const uint8_t MSG_AUDIO_OUT = 0x01;
static const uint8_t MSG_RESPONSE_END = 0x02;
static const uint8_t MSG_RESPONSE_START = 0x06;
static const uint8_t MSG_FOLLOWUP_LISTEN = 0x07;  // multi-turn: re-open mic, no wake word
static const uint8_t MSG_HELLO_ACK = 0x08;        // negotiated capabilities (reply to HELLO)
static const uint8_t MSG_STOP_PLAYBACK = 0x09;    // abort current playback now (continuous)

enum class SessionState : uint8_t {
  IDLE = 0,
  CONNECTING = 1,
  STREAMING_MIC = 2,
  WAITING_RESPONSE = 3,
  RESPONDING = 4,
};

class GeminiProxy : public Component {
 public:
  void setup() override;
  void loop() override;
  float get_setup_priority() const override { return setup_priority::AFTER_WIFI; }

  void set_microphone(microphone::Microphone *mic) { this->mic_ = mic; }
  void set_media_player(media_player::MediaPlayer *mp) { this->media_player_ = mp; }
  void set_debug_logging(bool debug_logging) { this->debug_logging_ = debug_logging; }
  void set_barge_in(bool enabled, uint32_t arm_delay_ms, float rms_threshold, uint32_t sustain_ms) {
    this->barge_in_enabled_ = enabled;
    this->barge_in_arm_delay_ms_ = arm_delay_ms;
    this->barge_in_rms_threshold_ = rms_threshold;
    this->barge_in_sustain_ms_ = sustain_ms;
  }
  void set_continuous(bool capable, const std::string &token) {
    this->continuous_capable_ = capable;
    this->ws_auth_token_ = token;
  }

  /// Returns pending LED phase change, or -1 if none (for YAML interval polling)
  int consume_pending_phase();
  void set_proxy_url(const std::string &url) { this->proxy_url_ = url; }

  void start();
  void stop();
  void capture(const std::string &sample_type, uint32_t duration_ms);
  bool is_running() const;

 protected:
  void connect_();
  void disconnect_(const char *reason = "unknown");
  void send_binary_(uint8_t type, const uint8_t *data, size_t len);
  void reset_session_(bool close_socket, const char *reason = "unknown");
  std::string build_default_audio_url_() const;
  void set_audio_url_(std::string url);
  std::string take_audio_url_();
  void start_audio_tx_task_();
  void stop_audio_tx_task_(const char *reason = "unknown");
  static void audio_tx_task_(void *arg);
  static const char *state_name_(SessionState state);
  void log_state_(const char *event, const char *reason = "");

  static void ws_event_handler_(void *arg, esp_event_base_t event_base,
                                 int32_t event_id, void *event_data);
  void on_ws_data_(const uint8_t *data, size_t len);

  microphone::Microphone *mic_{nullptr};
  media_player::MediaPlayer *media_player_{nullptr};
  std::string proxy_url_;
  bool debug_logging_{false};

  esp_websocket_client_handle_t ws_{nullptr};
  std::atomic<bool> ws_connected_{false};
  std::atomic<SessionState> session_state_{SessionState::IDLE};
  std::atomic<bool> start_mic_requested_{false};
  std::atomic<bool> stop_mic_requested_{false};
  std::atomic<bool> disconnect_requested_{false};
  std::atomic<bool> audio_tx_running_{false};
  std::atomic<bool> audio_tx_stop_requested_{false};
  uint32_t connect_started_ms_{0};
  uint32_t streaming_started_ms_{0};
  uint32_t waiting_response_started_ms_{0};
  uint32_t response_started_ms_{0};
  uint32_t session_id_{0};
  // Multi-turn follow-up (Fase 2a): set from the WS thread when the proxy sends
  // MSG_FOLLOWUP_LISTEN; consumed in loop() to re-arm the mic once playback has
  // drained (echo gate). Inert unless the proxy opts in, so default behavior is
  // unchanged.
  std::atomic<bool> followup_requested_{false};
  uint32_t followup_requested_ms_{0};
  bool followup_playback_seen_{false};
  // Barge-in (Fase 2b): during the follow-up playback-drain wait, monitor the
  // (XMOS AEC-cleaned) mic for the user speaking over the response. On sustained
  // speech, stop playback and re-open the mic immediately for a new turn.
  bool barge_in_enabled_{true};
  uint32_t barge_in_arm_delay_ms_{800};
  float barge_in_rms_threshold_{1500.0f};
  uint32_t barge_in_sustain_ms_{250};
  std::atomic<bool> barge_monitor_{false};   // mic RMS watched for barge-in
  std::atomic<bool> barge_detected_{false};  // sustained speech seen -> trigger
  uint32_t barge_speech_ms_{0};              // accumulated speech time (mic-callback thread)
  uint32_t barge_last_log_ms_{0};            // throttle for barge RMS diagnostics
  std::atomic<bool> prepend_preroll_{false}; // next stream prepends look-back (recover barge-in onset)
  // Full-duplex continuous conversation (Fase 2.7). continuous_capable_ (compile/
  // config) = the firmware attempts HELLO; continuous_ (runtime) = the gateway
  // acked continuous_v1. In continuous mode the mic streams ch1 (AEC) the whole
  // time (incl. playback) and per-turn mic-stop / RESPONDING transitions are skipped.
  bool continuous_capable_{false};
  std::string ws_auth_token_;
  std::atomic<bool> continuous_{false};
  std::atomic<bool> hello_pending_{false};
  std::atomic<bool> awaiting_hello_ack_{false};
  uint32_t hello_sent_ms_{0};
  bool capture_mode_{false};
  std::string capture_sample_type_;
  uint32_t capture_duration_ms_{2000};
  uint32_t last_active_diag_ms_{0};
  SessionState last_logged_state_{SessionState::IDLE};

  // Mic send buffer — use ring buffer for thread safety (mic callback vs main loop)
  std::shared_ptr<RingBuffer> ring_buffer_;
  // Rolling look-back buffer — always filled with the most recent mic audio,
  // even before a session starts. When debug_logging is on, its contents are
  // prepended to the outgoing stream so the proxy-saved WAV begins with the
  // audio that triggered the wake word (for diagnosing false activations).
  std::shared_ptr<RingBuffer> preroll_buffer_;
  std::atomic<size_t> dropped_audio_bytes_{0};
  std::atomic<uint32_t> audio_chunks_sent_{0};
  std::atomic<uint32_t> audio_bytes_sent_{0};
  std::atomic<uint32_t> audio_send_failures_{0};

  std::mutex audio_url_mutex_;
  std::mutex ws_mutex_;
  std::string audio_url_;
  std::atomic<bool> play_audio_{false};
};

// Actions for YAML
template<typename... Ts> class StartAction : public Action<Ts...> {
 public:
  explicit StartAction(GeminiProxy *parent) : parent_(parent) {}
  void play(const Ts &...x) override { this->parent_->start(); }
 protected:
  GeminiProxy *parent_;
};

template<typename... Ts> class StopAction : public Action<Ts...> {
 public:
  explicit StopAction(GeminiProxy *parent) : parent_(parent) {}
  void play(const Ts &...x) override { this->parent_->stop(); }
 protected:
  GeminiProxy *parent_;
};

template<typename... Ts> class CaptureAction : public Action<Ts...> {
 public:
  explicit CaptureAction(GeminiProxy *parent) : parent_(parent) {}
  TEMPLATABLE_VALUE(std::string, sample_type)
  TEMPLATABLE_VALUE(uint32_t, duration_ms)
  void play(const Ts &...x) override {
    this->parent_->capture(this->sample_type_.value(x...), this->duration_ms_.value(x...));
  }
 protected:
  GeminiProxy *parent_;
};

}  // namespace gemini_proxy
}  // namespace esphome
