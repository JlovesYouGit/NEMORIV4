/* SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: MIT */

#ifndef BLUETOOTH_LAG_CORRECTION_H
#define BLUETOOTH_LAG_CORRECTION_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Forward declarations
typedef struct bt_lag_corrector bt_lag_corrector_t;
typedef struct bt_spectrum_optimizer bt_spectrum_optimizer_t;

/**
 * @brief Bluetooth 5.2 lag correction configuration
 */
typedef struct {
    uint32_t target_latency_ms;           // Target latency in milliseconds
    size_t jitter_buffer_size;             // Jitter buffer size
    uint32_t correction_interval_ms;       // Correction interval in milliseconds
    bool enable_prediction;                // Enable packet prediction
    bool enable_adaptive;                  // Enable adaptive correction
    bool enable_distortion_correction;     // Enable audio distortion correction
    float max_correction_factor;           // Maximum correction factor
    float correction_threshold;            // Correction threshold
} bt_lag_config_t;

/**
 * @brief Bluetooth 5.2 spectrum optimizer configuration
 */
typedef struct {
    uint32_t center_frequency;             // Center frequency in MHz
    uint32_t bandwidth;                    // Bandwidth in MHz
    uint32_t power_level;                  // Power level in dBm
    uint32_t channel_spacing;              // Channel spacing in MHz
    uint32_t optimization_interval_ms;     // Optimization interval in milliseconds
    bool enable_adaptive;                  // Enable adaptive optimization
    bool enable_interference_detection;    // Enable interference detection
    bool enable_frequency_hopping;         // Enable frequency hopping
    uint32_t hop_sequence_length;          // Hop sequence length
} bt_spectrum_config_t;

/**
 * @brief Packet information for prediction
 */
typedef struct {
    uint64_t timestamp;                    // Packet timestamp
    size_t size;                           // Packet size
    float latency;                         // Packet latency
    uint64_t sequence;                     // Packet sequence number
} bt_packet_info_t;

/**
 * @brief Bluetooth lag statistics
 */
typedef struct {
    uint64_t total_packets;                // Total packets processed
    uint64_t dropped_packets;              // Dropped packets
    uint64_t late_packets;                 // Late packets
    float average_latency;                 // Average latency
    float max_latency;                     // Maximum latency
    float min_latency;                     // Minimum latency
    float jitter;                          // Current jitter
    float distortion_level;                // Current distortion level
} bt_lag_stats_t;

/**
 * @brief Bluetooth lag correction status
 */
typedef struct {
    uint64_t total_packets;                // Total packets processed
    uint64_t dropped_packets;              // Dropped packets
    uint64_t late_packets;                 // Late packets
    float average_latency;                 // Average latency
    float max_latency;                     // Maximum latency
    float min_latency;                     // Minimum latency
    float current_jitter;                  // Current jitter
    float distortion_level;                // Current distortion level
    float correction_factor;                // Current correction factor
    bool prediction_enabled;               // Prediction enabled
    bool adaptive_enabled;                 // Adaptive correction enabled
} bt_lag_status_t;

/**
 * @brief Bluetooth spectrum optimizer status
 */
typedef struct {
    uint32_t center_frequency;             // Current center frequency
    uint32_t bandwidth;                    // Current bandwidth
    uint32_t power_level;                  // Current power level
    float signal_quality;                  // Signal quality (0-1)
    float interference_level;              // Interference level (0-1)
    uint32_t optimal_frequency;            // Optimal frequency
    uint32_t hop_sequence;                 // Current hop sequence
    bool adaptive_enabled;                 // Adaptive optimization enabled
    bool interference_detection_enabled;   // Interference detection enabled
    bool frequency_hopping_enabled;        // Frequency hopping enabled
} bt_spectrum_status_t;

/**
 * @brief Bluetooth 5.2 lag corrector structure
 */
struct bt_lag_corrector {
    bt_lag_config_t config;                // Configuration
    bt_lag_stats_t stats;                  // Statistics
    bt_packet_info_t* packet_history;      // Packet history for prediction
    uint8_t* jitter_buffer;                // Jitter buffer
    size_t jitter_buffer_size;              // Jitter buffer size
    float correction_factor;                // Current correction factor
    bool prediction_enabled;                // Prediction enabled
    bool adaptive_enabled;                  // Adaptive correction enabled
    bool distortion_correction_enabled;     // Distortion correction enabled
    uint64_t last_packet_time;             // Last packet timestamp
    uint64_t correction_interval;           // Correction interval
    uint64_t last_correction_time;          // Last correction timestamp
    bool initialized;                       // Initialization flag
};

/**
 * @brief Bluetooth 5.2 spectrum optimizer structure
 */
struct bt_spectrum_optimizer {
    bt_spectrum_config_t config;            // Configuration
    uint8_t* analysis_buffer;              // Spectrum analysis buffer
    uint32_t center_frequency;             // Current center frequency
    uint32_t bandwidth;                    // Current bandwidth
    uint32_t power_level;                  // Current power level
    uint32_t channel_spacing;              // Channel spacing
    float signal_quality;                  // Signal quality
    float interference_level;              // Interference level
    uint32_t optimal_frequency;            // Optimal frequency
    uint32_t hop_sequence;                 // Current hop sequence
    bool adaptive_enabled;                 // Adaptive optimization enabled
    bool interference_detection_enabled;   // Interference detection enabled
    bool frequency_hopping_enabled;        // Frequency hopping enabled
    uint64_t last_optimization_time;       // Last optimization timestamp
    bool initialized;                       // Initialization flag
};

/**
 * @brief Initialize Bluetooth 5.2 lag corrector
 * @param corrector Pointer to corrector structure
 * @param config Lag correction configuration
 * @return true on success, false on failure
 */
bool bt_lag_corrector_init(bt_lag_corrector_t* corrector, const bt_lag_config_t* config);

/**
 * @brief Cleanup Bluetooth 5.2 lag corrector
 * @param corrector Pointer to corrector structure
 */
void bt_lag_corrector_cleanup(bt_lag_corrector_t* corrector);

/**
 * @brief Process audio packet with lag correction
 * @param corrector Pointer to corrector structure
 * @param input_data Input audio data
 * @param input_size Input data size
 * @param output_data Output buffer for corrected data
 * @param output_size Pointer to output size (in/out)
 * @return true on success, false on failure
 */
bool bt_lag_corrector_process_packet(bt_lag_corrector_t* corrector, 
                                    const uint8_t* input_data, size_t input_size,
                                    uint8_t* output_data, size_t* output_size);

/**
 * @brief Get lag correction status
 * @param corrector Pointer to corrector structure
 * @param status Pointer to status structure
 * @return true on success, false on failure
 */
bool bt_lag_corrector_get_status(const bt_lag_corrector_t* corrector, bt_lag_status_t* status);

/**
 * @brief Update lag correction configuration
 * @param corrector Pointer to corrector structure
 * @param config New configuration
 * @return true on success, false on failure
 */
bool bt_lag_corrector_update_config(bt_lag_corrector_t* corrector, const bt_lag_config_t* config);

/**
 * @brief Reset lag corrector statistics
 * @param corrector Pointer to corrector structure
 * @return true on success, false on failure
 */
bool bt_lag_corrector_reset(bt_lag_corrector_t* corrector);

/**
 * @brief Initialize Bluetooth 5.2 spectrum optimizer
 * @param optimizer Pointer to optimizer structure
 * @param config Spectrum optimizer configuration
 * @return true on success, false on failure
 */
bool bt_spectrum_optimizer_init(bt_spectrum_optimizer_t* optimizer, const bt_spectrum_config_t* config);

/**
 * @brief Cleanup Bluetooth 5.2 spectrum optimizer
 * @param optimizer Pointer to optimizer structure
 */
void bt_spectrum_optimizer_cleanup(bt_spectrum_optimizer_t* optimizer);

/**
 * @brief Optimize spectrum for Bluetooth 5.2 connectivity
 * @param optimizer Pointer to optimizer structure
 * @param audio_data Audio data to analyze
 * @param size Audio data size
 * @return true on success, false on failure
 */
bool bt_spectrum_optimizer_process(bt_spectrum_optimizer_t* optimizer, 
                                  const uint8_t* audio_data, size_t size);

/**
 * @brief Get spectrum optimizer status
 * @param optimizer Pointer to optimizer structure
 * @param status Pointer to status structure
 * @return true on success, false on failure
 */
bool bt_spectrum_optimizer_get_status(const bt_spectrum_optimizer_t* optimizer, bt_spectrum_status_t* status);

/**
 * @brief Update spectrum optimizer configuration
 * @param optimizer Pointer to optimizer structure
 * @param config New configuration
 * @return true on success, false on failure
 */
bool bt_spectrum_optimizer_update_config(bt_spectrum_optimizer_t* optimizer, const bt_spectrum_config_t* config);

/**
 * @brief Reset spectrum optimizer statistics
 * @param optimizer Pointer to optimizer structure
 * @return true on success, false on failure
 */
bool bt_spectrum_optimizer_reset(bt_spectrum_optimizer_t* optimizer);

/**
 * @brief Create default lag correction configuration
 * @param config Pointer to configuration structure
 */
void bt_lag_config_default(bt_lag_config_t* config);

/**
 * @brief Create configuration optimized for HD audio
 * @param config Pointer to configuration structure
 */
void bt_lag_config_hd_audio(bt_lag_config_t* config);

/**
 * @brief Create configuration optimized for Bluetooth 5.2
 * @param config Pointer to configuration structure
 */
void bt_lag_config_bluetooth_5_2(bt_lag_config_t* config);

/**
 * @brief Create default spectrum optimizer configuration
 * @param config Pointer to configuration structure
 */
void bt_spectrum_config_default(bt_spectrum_config_t* config);

/**
 * @brief Create configuration optimized for 5.2 Bluetooth
 * @param config Pointer to configuration structure
 */
void bt_spectrum_config_bluetooth_5_2(bt_spectrum_config_t* config);

/**
 * @brief Get current processing latency in milliseconds
 * @param corrector Pointer to corrector structure
 * @return Current latency in milliseconds
 */
static inline float bt_lag_corrector_get_latency(const bt_lag_corrector_t* corrector) {
    return corrector ? corrector->stats.average_latency : 0.0f;
}

/**
 * @brief Get current packet loss rate
 * @param corrector Pointer to corrector structure
 * @return Packet loss rate as percentage (0-100)
 */
static inline float bt_lag_corrector_get_packet_loss_rate(const bt_lag_corrector_t* corrector) {
    if (!corrector || corrector->stats.total_packets == 0) {
        return 0.0f;
    }
    return (float)corrector->stats.dropped_packets / corrector->stats.total_packets * 100.0f;
}

/**
 * @brief Get current signal quality
 * @param optimizer Pointer to optimizer structure
 * @return Signal quality (0-1)
 */
static inline float bt_spectrum_optimizer_get_signal_quality(const bt_spectrum_optimizer_t* optimizer) {
    return optimizer ? optimizer->signal_quality : 0.0f;
}

/**
 * @brief Get current interference level
 * @param optimizer Pointer to optimizer structure
 * @return Interference level (0-1)
 */
static inline float bt_spectrum_optimizer_get_interference_level(const bt_spectrum_optimizer_t* optimizer) {
    return optimizer ? optimizer->interference_level : 0.0f;
}

/**
 * @brief Check if lag corrector is ready for processing
 * @param corrector Pointer to corrector structure
 * @return true if ready, false otherwise
 */
static inline bool bt_lag_corrector_is_ready(const bt_lag_corrector_t* corrector) {
    return corrector && corrector->initialized;
}

/**
 * @brief Check if spectrum optimizer is ready for processing
 * @param optimizer Pointer to optimizer structure
 * @return true if ready, false otherwise
 */
static inline bool bt_spectrum_optimizer_is_ready(const bt_spectrum_optimizer_t* optimizer) {
    return optimizer && optimizer->initialized;
}

// Constants
#define BT_5_2_MIN_LATENCY_MS 10
#define BT_5_2_MAX_LATENCY_MS 200
#define BT_5_2_DEFAULT_LATENCY_MS 40
#define BT_5_2_MIN_SAMPLE_RATE 8000
#define BT_5_2_MAX_SAMPLE_RATE 192000
#define BT_5_2_DEFAULT_SAMPLE_RATE 48000
#define BT_5_2_MIN_CHANNELS 1
#define BT_5_2_MAX_CHANNELS 8
#define BT_5_2_DEFAULT_CHANNELS 2

#define BT_5_2_MIN_FREQUENCY_MHZ 2402
#define BT_5_2_MAX_FREQUENCY_MHZ 2480
#define BT_5_2_DEFAULT_FREQUENCY_MHZ 2402
#define BT_5_2_MIN_BANDWIDTH_MHZ 1
#define BT_5_2_MAX_BANDWIDTH_MHZ 8
#define BT_5_2_DEFAULT_BANDWIDTH_MHZ 2

#define BT_5_2_MAX_PACKET_SIZE 1024
#define BT_5_2_MIN_PACKET_SIZE 32
#define BT_5_2_DEFAULT_PACKET_SIZE 256

#define BT_5_2_JITTER_BUFFER_SIZE 4096
#define BT_5_2_PREDICTION_WINDOW 10
#define BT_5_2_CORRECTION_THRESHOLD 5.0f
#define BT_5_2_SPECTRUM_ANALYSIS_SAMPLES 256

// Error codes
typedef enum {
    BT_LAG_CORRECTION_SUCCESS = 0,
    BT_LAG_CORRECTION_ERROR_INVALID_PARAM,
    BT_LAG_CORRECTION_ERROR_NOT_INITIALIZED,
    BT_LAG_CORRECTION_ERROR_BUFFER_OVERFLOW,
    BT_LAG_CORRECTION_ERROR_PROCESSING_FAILED,
    BT_LAG_CORRECTION_ERROR_MEMORY_ALLOCATION,
    BT_LAG_CORRECTION_ERROR_CONFIG_INVALID
} bt_lag_correction_error_t;

/**
 * @brief Get error string for error code
 * @param error Error code
 * @return Error description string
 */
static inline const char* bt_lag_correction_error_string(bt_lag_correction_error_t error) {
    switch (error) {
        case BT_LAG_CORRECTION_SUCCESS:
            return "Success";
        case BT_LAG_CORRECTION_ERROR_INVALID_PARAM:
            return "Invalid parameter";
        case BT_LAG_CORRECTION_ERROR_NOT_INITIALIZED:
            return "Not initialized";
        case BT_LAG_CORRECTION_ERROR_BUFFER_OVERFLOW:
            return "Buffer overflow";
        case BT_LAG_CORRECTION_ERROR_PROCESSING_FAILED:
            return "Processing failed";
        case BT_LAG_CORRECTION_ERROR_MEMORY_ALLOCATION:
            return "Memory allocation failed";
        case BT_LAG_CORRECTION_ERROR_CONFIG_INVALID:
            return "Invalid configuration";
        default:
            return "Unknown error";
    }
}

#ifdef __cplusplus
}
#endif

#endif // BLUETOOTH_LAG_CORRECTION_H
