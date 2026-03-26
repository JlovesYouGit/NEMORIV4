/* SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: MIT */

#ifndef SPECTRUM_CONNECTIVITY_OPTIMIZER_H
#define SPECTRUM_CONNECTIVITY_OPTIMIZER_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// Forward declaration
typedef struct bt_spectrum_optimizer bt_spectrum_optimizer_t;

/**
 * @brief Bluetooth 5.2 spectrum optimization configuration
 */
typedef struct {
    uint32_t center_frequency;             // Center frequency in MHz
    uint32_t bandwidth;                    // Bandwidth in MHz
    int32_t power_level;                   // Power level in dBm
    uint32_t optimization_interval_ms;     // Optimization interval in milliseconds
    bool enable_adaptive;                  // Enable adaptive optimization
    bool enable_interference_detection;    // Enable interference detection
    bool enable_frequency_hopping;         // Enable frequency hopping
    bool enable_power_control;             // Enable power control
} bt_spectrum_config_t;

/**
 * @brief Bluetooth spectrum optimization status
 */
typedef struct {
    uint32_t current_frequency;            // Current frequency in MHz
    uint32_t current_bandwidth;             // Current bandwidth in MHz
    int32_t current_power_level;            // Current power level in dBm
    uint32_t optimal_frequency;            // Optimal frequency in MHz
    float signal_quality;                  // Signal quality (0-1)
    float interference_level;               // Interference level (0-1)
    uint32_t hop_sequence_index;           // Current hop sequence index
    uint64_t total_optimizations;          // Total optimizations performed
    uint64_t frequency_changes;             // Total frequency changes
    uint64_t power_adjustments;             // Total power adjustments
    uint64_t interference_detections;       // Total interference detections
    uint64_t hop_sequences_completed;      // Total hop sequences completed
    bool adaptive_enabled;                 // Adaptive optimization enabled
    bool frequency_hopping_enabled;        // Frequency hopping enabled
    bool interference_detection_enabled;  // Interference detection enabled
    bool power_control_enabled;            // Power control enabled
} bt_spectrum_status_t;

/**
 * @brief Bluetooth 5.2 spectrum optimizer structure
 */
struct bt_spectrum_optimizer {
    bt_spectrum_config_t config;            // Configuration
    uint8_t* spectrum_buffer;              // Spectrum analysis buffer
    float* channel_quality;                // Channel quality array
    float* interference_pattern;           // Interference pattern array
    uint32_t* hop_sequence;                // Frequency hopping sequence
    uint32_t current_frequency;             // Current frequency in MHz
    uint32_t current_bandwidth;             // Current bandwidth in MHz
    int32_t current_power_level;            // Current power level in dBm
    uint32_t optimal_frequency;            // Optimal frequency in MHz
    float signal_quality;                  // Signal quality (0-1)
    float interference_level;               // Interference level (0-1)
    uint32_t hop_sequence_index;           // Current hop sequence index
    bool adaptive_enabled;                 // Adaptive optimization enabled
    bool interference_detection_enabled;  // Interference detection enabled
    bool frequency_hopping_enabled;        // Frequency hopping enabled
    bool power_control_enabled;            // Power control enabled
    uint64_t last_optimization_time;       // Last optimization timestamp
    uint64_t last_spectrum_analysis_time;  // Last spectrum analysis timestamp
    uint32_t optimization_interval;         // Optimization interval in ms
    
    // Statistics
    uint64_t total_optimizations;          // Total optimizations performed
    uint64_t frequency_changes;             // Total frequency changes
    uint64_t power_adjustments;             // Total power adjustments
    uint64_t interference_detections;       // Total interference detections
    uint64_t hop_sequences_completed;      // Total hop sequences completed
    
    bool initialized;                       // Initialization flag
};

/**
 * @brief Initialize Bluetooth 5.2 spectrum connectivity optimizer
 * @param optimizer Pointer to optimizer structure
 * @param config Spectrum optimization configuration
 * @return true on success, false on failure
 */
bool bt_spectrum_optimizer_init(bt_spectrum_optimizer_t* optimizer, const bt_spectrum_config_t* config);

/**
 * @brief Cleanup Bluetooth 5.2 spectrum connectivity optimizer
 * @param optimizer Pointer to optimizer structure
 */
void bt_spectrum_optimizer_cleanup(bt_spectrum_optimizer_t* optimizer);

/**
 * @brief Optimize spectrum connectivity for audio transmission
 * @param optimizer Pointer to optimizer structure
 * @param audio_data Audio data to analyze
 * @param audio_size Audio data size
 * @return true on success, false on failure
 */
bool bt_spectrum_optimizer_optimize(bt_spectrum_optimizer_t* optimizer, 
                                    const uint8_t* audio_data, size_t audio_size);

/**
 * @brief Process audio with spectrum optimization
 * @param optimizer Pointer to optimizer structure
 * @param input_audio Input audio data
 * @param input_size Input audio size
 * @param output_audio Output audio buffer
 * @param output_size Pointer to output size (in/out)
 * @return true on success, false on failure
 */
bool bt_spectrum_optimizer_process_audio(bt_spectrum_optimizer_t* optimizer, 
                                        const uint8_t* input_audio, size_t input_size,
                                        uint8_t* output_audio, size_t* output_size);

/**
 * @brief Get spectrum optimization status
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
 * @brief Create default spectrum optimizer configuration
 * @param config Pointer to configuration structure
 */
void bt_spectrum_config_default(bt_spectrum_config_t* config);

/**
 * @brief Create configuration optimized for HD audio
 * @param config Pointer to configuration structure
 */
void bt_spectrum_config_hd_audio(bt_spectrum_config_t* config);

/**
 * @brief Create configuration optimized for Bluetooth 5.2
 * @param config Pointer to configuration structure
 */
void bt_spectrum_config_bluetooth_5_2(bt_spectrum_config_t* config);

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
 * @brief Get current frequency in MHz
 * @param optimizer Pointer to optimizer structure
 * @return Current frequency in MHz
 */
static inline uint32_t bt_spectrum_optimizer_get_current_frequency(const bt_spectrum_optimizer_t* optimizer) {
    return optimizer ? optimizer->current_frequency : 0;
}

/**
 * @brief Get current power level in dBm
 * @param optimizer Pointer to optimizer structure
 * @return Current power level in dBm
 */
static inline int32_t bt_spectrum_optimizer_get_power_level(const bt_spectrum_optimizer_t* optimizer) {
    return optimizer ? optimizer->current_power_level : 0;
}

/**
 * @brief Check if optimizer is ready for processing
 * @param optimizer Pointer to optimizer structure
 * @return true if ready, false otherwise
 */
static inline bool bt_spectrum_optimizer_is_ready(const bt_spectrum_optimizer_t* optimizer) {
    return optimizer && optimizer->initialized;
}

/**
 * @brief Get optimization efficiency
 * @param optimizer Pointer to optimizer structure
 * @return Optimization efficiency as percentage (0-100)
 */
static inline float bt_spectrum_optimizer_get_efficiency(const bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer || optimizer->total_optimizations == 0) {
        return 0.0f;
    }
    
    // Calculate efficiency based on successful optimizations vs total attempts
    float success_rate = (float)(optimizer->frequency_changes + optimizer->power_adjustments) / 
                        optimizer->total_optimizations * 100.0f;
    
    return fminf(100.0f, success_rate);
}

/**
 * @brief Get hop sequence progress
 * @param optimizer Pointer to optimizer structure
 * @return Hop sequence progress as percentage (0-100)
 */
static inline float bt_spectrum_optimizer_get_hop_progress(const bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer) {
        return 0.0f;
    }
    
    return (float)optimizer->hop_sequence_index / 79.0f * 100.0f;  // 79 channels in Bluetooth
}

// Constants
#define BT_5_2_MIN_FREQUENCY_MHZ 2402
#define BT_5_2_MAX_FREQUENCY_MHZ 2480
#define BT_5_2_DEFAULT_FREQUENCY_MHZ 2441
#define BT_5_2_MIN_BANDWIDTH_MHZ 1
#define BT_5_2_MAX_BANDWIDTH_MHZ 8
#define BT_5_2_DEFAULT_BANDWIDTH_MHZ 2
#define BT_5_2_MIN_POWER_LEVEL_DBM -30
#define BT_5_2_MAX_POWER_LEVEL_DBM 20
#define BT_5_2_DEFAULT_POWER_LEVEL_DBM 0

#define BT_5_2_SPECTRUM_BANDS 40
#define BT_5_2_HOP_SEQUENCE_LENGTH 79
#define BT_5_2_MIN_OPTIMIZATION_INTERVAL_MS 50
#define BT_5_2_MAX_OPTIMIZATION_INTERVAL_MS 1000
#define BT_5_2_DEFAULT_OPTIMIZATION_INTERVAL_MS 100

#define BT_5_2_SIGNAL_QUALITY_THRESHOLD 0.7f
#define BT_5_2_INTERFERENCE_THRESHOLD 0.3f
#define BT_5_2_FREQUENCY_CHANGE_THRESHOLD 0.1f  // 10% improvement threshold

// Error codes
typedef enum {
    BT_SPECTRUM_OPTIMIZER_SUCCESS = 0,
    BT_SPECTRUM_OPTIMIZER_ERROR_INVALID_PARAM,
    BT_SPECTRUM_OPTIMIZER_ERROR_NOT_INITIALIZED,
    BT_SPECTRUM_OPTIMIZER_ERROR_BUFFER_OVERFLOW,
    BT_SPECTRUM_OPTIMIZER_ERROR_PROCESSING_FAILED,
    BT_SPECTRUM_OPTIMIZER_ERROR_MEMORY_ALLOCATION,
    BT_SPECTRUM_OPTIMIZER_ERROR_CONFIG_INVALID,
    BT_SPECTRUM_OPTIMIZER_ERROR_FREQUENCY_OUT_OF_RANGE
} bt_spectrum_optimizer_error_t;

/**
 * @brief Get error string for error code
 * @param error Error code
 * @return Error description string
 */
static inline const char* bt_spectrum_optimizer_error_string(bt_spectrum_optimizer_error_t error) {
    switch (error) {
        case BT_SPECTRUM_OPTIMIZER_SUCCESS:
            return "Success";
        case BT_SPECTRUM_OPTIMIZER_ERROR_INVALID_PARAM:
            return "Invalid parameter";
        case BT_SPECTRUM_OPTIMIZER_ERROR_NOT_INITIALIZED:
            return "Not initialized";
        case BT_SPECTRUM_OPTIMIZER_ERROR_BUFFER_OVERFLOW:
            return "Buffer overflow";
        case BT_SPECTRUM_OPTIMIZER_ERROR_PROCESSING_FAILED:
            return "Processing failed";
        case BT_SPECTRUM_OPTIMIZER_ERROR_MEMORY_ALLOCATION:
            return "Memory allocation failed";
        case BT_SPECTRUM_OPTIMIZER_ERROR_CONFIG_INVALID:
            return "Invalid configuration";
        case BT_SPECTRUM_OPTIMIZER_ERROR_FREQUENCY_OUT_OF_RANGE:
            return "Frequency out of range";
        default:
            return "Unknown error";
    }
}

#ifdef __cplusplus
}
#endif

#endif // SPECTRUM_CONNECTIVITY_OPTIMIZER_H
