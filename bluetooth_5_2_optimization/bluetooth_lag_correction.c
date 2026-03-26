/* SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: MIT */

/**
 * @file bluetooth_lag_correction.c
 * @brief Bluetooth 5.2 Lag and Drop Distortion Correction for HD Audio
 * 
 * This module addresses the specific issues with Bluetooth 5.2 connectivity:
 * - Lag/drop distortion in audio transmission
 * - Spectrum connectivity optimization
 * - HD audio format support for Bluetooth
 * - Real-time lag correction and compensation
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#include "bluetooth_lag_correction.h"

// Internal constants
#define BT_5_2_MAX_PACKET_SIZE 1024
#define BT_5_2_MIN_PACKET_SIZE 32
#define BT_5_2_DEFAULT_LATENCY_MS 40
#define BT_5_2_MAX_LATENCY_MS 200
#define BT_5_2_MIN_LATENCY_MS 10
#define BT_5_2_JITTER_BUFFER_SIZE 4096
#define BT_5_2_PREDICTION_WINDOW 10
#define BT_5_2_CORRECTION_THRESHOLD 5.0f
#define BT_5_2_SPECTRUM_ANALYSIS_SAMPLES 256

// Internal helper functions
static float calculate_packet_jitter(const bt_lag_stats_t* stats);
static void predict_next_packet(bt_lag_corrector_t* corrector, bt_packet_info_t* predicted);
static void apply_adaptive_correction(bt_lag_corrector_t* corrector, float actual_latency);
static void analyze_spectrum_quality(bt_spectrum_optimizer_t* optimizer, const uint8_t* audio_data, size_t size);
static void optimize_spectrum_parameters(bt_spectrum_optimizer_t* optimizer);
static bool detect_audio_distortion(const uint8_t* audio_data, size_t size, float* distortion_level);
static void apply_distortion_correction(bt_lag_corrector_t* corrector, uint8_t* audio_data, size_t size);

/**
 * @brief Initialize Bluetooth 5.2 lag corrector
 */
bool bt_lag_corrector_init(bt_lag_corrector_t* corrector, const bt_lag_config_t* config) {
    if (!corrector || !config) {
        return false;
    }

    // Initialize structure
    memset(corrector, 0, sizeof(bt_lag_corrector_t));
    corrector->config = *config;

    // Validate configuration
    if (config->target_latency_ms < BT_5_2_MIN_LATENCY_MS || 
        config->target_latency_ms > BT_5_2_MAX_LATENCY_MS) {
        return false;
    }

    // Allocate jitter buffer
    corrector->jitter_buffer_size = config->jitter_buffer_size;
    corrector->jitter_buffer = (uint8_t*)malloc(corrector->jitter_buffer_size);
    if (!corrector->jitter_buffer) {
        return false;
    }

    // Allocate packet history buffer
    corrector->packet_history = (bt_packet_info_t*)malloc(BT_5_2_PREDICTION_WINDOW * sizeof(bt_packet_info_t));
    if (!corrector->packet_history) {
        free(corrector->jitter_buffer);
        return false;
    }

    // Initialize statistics
    corrector->stats.total_packets = 0;
    corrector->stats.dropped_packets = 0;
    corrector->stats.late_packets = 0;
    corrector->stats.average_latency = 0.0f;
    corrector->stats.max_latency = 0.0f;
    corrector->stats.min_latency = 1000.0f;
    corrector->stats.jitter = 0.0f;
    corrector->stats.distortion_level = 0.0f;

    // Initialize correction parameters
    corrector->correction_factor = 1.0f;
    corrector->prediction_enabled = config->enable_prediction;
    corrector->adaptive_enabled = config->enable_adaptive;
    corrector->distortion_correction_enabled = config->enable_distortion_correction;

    // Initialize timing
    corrector->last_packet_time = 0;
    corrector->correction_interval = config->correction_interval_ms;
    corrector->last_correction_time = 0;

    corrector->initialized = true;
    return true;
}

/**
 * @brief Cleanup Bluetooth 5.2 lag corrector
 */
void bt_lag_corrector_cleanup(bt_lag_corrector_t* corrector) {
    if (!corrector) {
        return;
    }

    if (corrector->jitter_buffer) {
        free(corrector->jitter_buffer);
        corrector->jitter_buffer = NULL;
    }

    if (corrector->packet_history) {
        free(corrector->packet_history);
        corrector->packet_history = NULL;
    }

    memset(corrector, 0, sizeof(bt_lag_corrector_t));
}

/**
 * @brief Process audio packet with lag correction
 */
bool bt_lag_corrector_process_packet(bt_lag_corrector_t* corrector, 
                                    const uint8_t* input_data, size_t input_size,
                                    uint8_t* output_data, size_t* output_size) {
    if (!corrector || !corrector->initialized || !input_data || !output_data || !output_size) {
        return false;
    }

    // Get current timestamp
    uint64_t current_time = bt_get_current_time_ms();

    // Calculate packet latency
    float packet_latency = 0.0f;
    if (corrector->last_packet_time > 0) {
        packet_latency = (float)(current_time - corrector->last_packet_time);
    }

    // Update statistics
    corrector->stats.total_packets++;
    if (packet_latency > corrector->config.target_latency_ms + BT_5_2_CORRECTION_THRESHOLD) {
        corrector->stats.late_packets++;
    }

    // Update latency statistics
    if (corrector->stats.total_packets == 1) {
        corrector->stats.average_latency = packet_latency;
        corrector->stats.max_latency = packet_latency;
        corrector->stats.min_latency = packet_latency;
    } else {
        corrector->stats.average_latency = 
            (corrector->stats.average_latency * (corrector->stats.total_packets - 1) + packet_latency) / 
            corrector->stats.total_packets;
        
        if (packet_latency > corrector->stats.max_latency) {
            corrector->stats.max_latency = packet_latency;
        }
        if (packet_latency < corrector->stats.min_latency) {
            corrector->stats.min_latency = packet_latency;
        }
    }

    // Detect audio distortion
    if (corrector->distortion_correction_enabled) {
        float distortion_level;
        bool distortion_detected = detect_audio_distortion(input_data, input_size, &distortion_level);
        
        if (distortion_detected) {
            corrector->stats.distortion_level = 
                (corrector->stats.distortion_level * 0.9f) + (distortion_level * 0.1f);
            
            // Apply distortion correction
            apply_distortion_correction(corrector, (uint8_t*)input_data, input_size);
        }
    }

    // Apply jitter buffer
    size_t jitter_output_size = 0;
    if (!bt_jitter_buffer_process(corrector, input_data, input_size, output_data, &jitter_output_size)) {
        // Fallback to direct copy if jitter buffer fails
        if (input_size <= *output_size) {
            memcpy(output_data, input_data, input_size);
            *output_size = input_size;
        } else {
            corrector->stats.dropped_packets++;
            return false;
        }
    } else {
        *output_size = jitter_output_size;
    }

    // Update packet history for prediction
    if (corrector->prediction_enabled) {
        bt_packet_info_t packet_info;
        packet_info.timestamp = current_time;
        packet_info.size = input_size;
        packet_info.latency = packet_latency;
        packet_info.sequence = corrector->stats.total_packets;
        
        // Add to history (circular buffer)
        size_t history_index = corrector->stats.total_packets % BT_5_2_PREDICTION_WINDOW;
        corrector->packet_history[history_index] = packet_info;
    }

    // Apply adaptive correction if needed
    if (corrector->adaptive_enabled && 
        (current_time - corrector->last_correction_time) >= corrector->correction_interval) {
        apply_adaptive_correction(corrector, packet_latency);
        corrector->last_correction_time = current_time;
    }

    // Update last packet time
    corrector->last_packet_time = current_time;

    return true;
}

/**
 * @brief Initialize Bluetooth 5.2 spectrum optimizer
 */
bool bt_spectrum_optimizer_init(bt_spectrum_optimizer_t* optimizer, const bt_spectrum_config_t* config) {
    if (!optimizer || !config) {
        return false;
    }

    // Initialize structure
    memset(optimizer, 0, sizeof(bt_spectrum_optimizer_t));
    optimizer->config = *config;

    // Allocate spectrum analysis buffer
    optimizer->analysis_buffer = (uint8_t*)malloc(BT_5_2_SPECTRUM_ANALYSIS_SAMPLES);
    if (!optimizer->analysis_buffer) {
        return false;
    }

    // Initialize spectrum parameters
    optimizer->center_frequency = config->center_frequency;
    optimizer->bandwidth = config->bandwidth;
    optimizer->power_level = config->power_level;
    optimizer->channel_spacing = config->channel_spacing;
    optimizer->adaptive_enabled = config->enable_adaptive;
    optimizer->interference_detection_enabled = config->enable_interference_detection;
    optimizer->frequency_hopping_enabled = config->enable_frequency_hopping;

    // Initialize quality metrics
    optimizer->signal_quality = 1.0f;
    optimizer->interference_level = 0.0f;
    optimizer->optimal_frequency = config->center_frequency;
    optimizer->hop_sequence = 0;
    optimizer->last_optimization_time = 0;

    optimizer->initialized = true;
    return true;
}

/**
 * @brief Cleanup Bluetooth 5.2 spectrum optimizer
 */
void bt_spectrum_optimizer_cleanup(bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer) {
        return;
    }

    if (optimizer->analysis_buffer) {
        free(optimizer->analysis_buffer);
        optimizer->analysis_buffer = NULL;
    }

    memset(optimizer, 0, sizeof(bt_spectrum_optimizer_t));
}

/**
 * @brief Optimize spectrum for Bluetooth 5.2 connectivity
 */
bool bt_spectrum_optimizer_process(bt_spectrum_optimizer_t* optimizer, 
                                  const uint8_t* audio_data, size_t size) {
    if (!optimizer || !optimizer->initialized || !audio_data) {
        return false;
    }

    // Analyze spectrum quality
    analyze_spectrum_quality(optimizer, audio_data, size);

    // Check if optimization is needed
    uint64_t current_time = bt_get_current_time_ms();
    if (optimizer->adaptive_enabled && 
        (current_time - optimizer->last_optimization_time) >= optimizer->config.optimization_interval_ms) {
        
        optimize_spectrum_parameters(optimizer);
        optimizer->last_optimization_time = current_time;
    }

    // Apply frequency hopping if enabled
    if (optimizer->frequency_hopping_enabled) {
        optimizer->hop_sequence = (optimizer->hop_sequence + 1) % optimizer->config.hop_sequence_length;
        
        // Calculate new center frequency based on hop sequence
        optimizer->center_frequency = optimizer->config.center_frequency + 
            (optimizer->hop_sequence * optimizer->channel_spacing) - 
            (optimizer->config.hop_sequence_length * optimizer->channel_spacing / 2);
    }

    return true;
}

/**
 * @brief Get lag correction status
 */
bool bt_lag_corrector_get_status(const bt_lag_corrector_t* corrector, bt_lag_status_t* status) {
    if (!corrector || !corrector->initialized || !status) {
        return false;
    }

    status->total_packets = corrector->stats.total_packets;
    status->dropped_packets = corrector->stats.dropped_packets;
    status->late_packets = corrector->stats.late_packets;
    status->average_latency = corrector->stats.average_latency;
    status->max_latency = corrector->stats.max_latency;
    status->min_latency = corrector->stats.min_latency;
    status->current_jitter = calculate_packet_jitter(&corrector->stats);
    status->distortion_level = corrector->stats.distortion_level;
    status->correction_factor = corrector->correction_factor;
    status->prediction_enabled = corrector->prediction_enabled;
    status->adaptive_enabled = corrector->adaptive_enabled;

    return true;
}

/**
 * @brief Get spectrum optimizer status
 */
bool bt_spectrum_optimizer_get_status(const bt_spectrum_optimizer_t* optimizer, bt_spectrum_status_t* status) {
    if (!optimizer || !optimizer->initialized || !status) {
        return false;
    }

    status->center_frequency = optimizer->center_frequency;
    status->bandwidth = optimizer->bandwidth;
    status->power_level = optimizer->power_level;
    status->signal_quality = optimizer->signal_quality;
    status->interference_level = optimizer->interference_level;
    status->optimal_frequency = optimizer->optimal_frequency;
    status->hop_sequence = optimizer->hop_sequence;
    status->adaptive_enabled = optimizer->adaptive_enabled;
    status->interference_detection_enabled = optimizer->interference_detection_enabled;
    status->frequency_hopping_enabled = optimizer->frequency_hopping_enabled;

    return true;
}

/**
 * @brief Create default lag correction configuration
 */
void bt_lag_config_default(bt_lag_config_t* config) {
    if (!config) {
        return;
    }

    config->target_latency_ms = BT_5_2_DEFAULT_LATENCY_MS;
    config->jitter_buffer_size = BT_5_2_JITTER_BUFFER_SIZE;
    config->correction_interval_ms = 100;
    config->enable_prediction = true;
    config->enable_adaptive = true;
    config->enable_distortion_correction = true;
    config->max_correction_factor = 2.0f;
    config->correction_threshold = BT_5_2_CORRECTION_THRESHOLD;
}

/**
 * @brief Create configuration optimized for HD audio
 */
void bt_lag_config_hd_audio(bt_lag_config_t* config) {
    if (!config) {
        return;
    }

    config->target_latency_ms = 25;  // Lower latency for HD audio
    config->jitter_buffer_size = 8192;  // Larger buffer for HD audio
    config->correction_interval_ms = 50;  // More frequent corrections
    config->enable_prediction = true;
    config->enable_adaptive = true;
    config->enable_distortion_correction = true;
    config->max_correction_factor = 1.5f;  // Less aggressive correction for HD audio
    config->correction_threshold = 3.0f;  // Lower threshold for HD audio
}

/**
 * @brief Create default spectrum optimizer configuration
 */
void bt_spectrum_config_default(bt_spectrum_config_t* config) {
    if (!config) {
        return;
    }

    config->center_frequency = 2402;  // Default Bluetooth frequency
    config->bandwidth = 2;            // 2 MHz default bandwidth
    config->power_level = 0;          // Default power level
    config->channel_spacing = 1;      // 1 MHz channel spacing
    config->optimization_interval_ms = 500;
    config->enable_adaptive = true;
    config->enable_interference_detection = true;
    config->enable_frequency_hopping = false;
    config->hop_sequence_length = 79;  // Bluetooth standard hop sequence
}

/**
 * @brief Create configuration optimized for 5.2 Bluetooth
 */
void bt_spectrum_config_bluetooth_5_2(bt_spectrum_config_t* config) {
    if (!config) {
        return;
    }

    config->center_frequency = 2402;  // Bluetooth LE Audio frequency
    config->bandwidth = 4;            // Wider bandwidth for 5.2
    config->power_level = 10;         // Higher power level for 5.2
    config->channel_spacing = 2;      // 2 MHz spacing for 5.2
    config->optimization_interval_ms = 200;  // More frequent optimization
    config->enable_adaptive = true;
    config->enable_interference_detection = true;
    config->enable_frequency_hopping = true;  // Enable hopping for 5.2
    config->hop_sequence_length = 79;
}

// Private helper functions

/**
 * @brief Calculate packet jitter from statistics
 */
static float calculate_packet_jitter(const bt_lag_stats_t* stats) {
    if (!stats || stats->total_packets < 2) {
        return 0.0f;
    }

    // Simple jitter calculation based on latency variance
    float latency_range = stats->max_latency - stats->min_latency;
    float jitter_factor = latency_range / stats->average_latency;
    
    return jitter_factor * 100.0f;  // Return as percentage
}

/**
 * @brief Predict next packet information
 */
static void predict_next_packet(bt_lag_corrector_t* corrector, bt_packet_info_t* predicted) {
    if (!corrector || !predicted || corrector->stats.total_packets < 3) {
        return;
    }

    // Simple linear prediction based on last few packets
    float avg_latency = 0.0f;
    float avg_size = 0.0f;
    size_t count = 0;

    // Calculate averages from recent packets
    for (size_t i = 0; i < BT_5_2_PREDICTION_WINDOW && i < corrector->stats.total_packets; i++) {
        size_t index = (corrector->stats.total_packets - 1 - i) % BT_5_2_PREDICTION_WINDOW;
        avg_latency += corrector->packet_history[index].latency;
        avg_size += corrector->packet_history[index].size;
        count++;
    }

    if (count > 0) {
        avg_latency /= count;
        avg_size /= count;
    }

    // Predict next packet
    predicted->timestamp = bt_get_current_time_ms() + (uint64_t)avg_latency;
    predicted->size = (size_t)avg_size;
    predicted->latency = avg_latency;
    predicted->sequence = corrector->stats.total_packets + 1;
}

/**
 * @brief Apply adaptive correction based on actual latency
 */
static void apply_adaptive_correction(bt_lag_corrector_t* corrector, float actual_latency) {
    if (!corrector) {
        return;
    }

    float latency_error = actual_latency - corrector->config.target_latency_ms;
    
    // Calculate correction factor
    if (fabsf(latency_error) > corrector->config.correction_threshold) {
        float correction = 1.0f + (latency_error / corrector->config.target_latency_ms) * 0.1f;
        
        // Clamp correction factor
        correction = fmaxf(0.5f, fminf(corrector->config.max_correction_factor, correction));
        
        // Apply exponential smoothing
        corrector->correction_factor = corrector->correction_factor * 0.9f + correction * 0.1f;
    }
}

/**
 * @brief Analyze spectrum quality of audio data
 */
static void analyze_spectrum_quality(bt_spectrum_optimizer_t* optimizer, const uint8_t* audio_data, size_t size) {
    if (!optimizer || !audio_data || size == 0) {
        return;
    }

    // Simple spectrum quality analysis based on audio characteristics
    float signal_power = 0.0f;
    float noise_power = 0.0f;
    
    // Calculate signal and noise power
    for (size_t i = 0; i < size && i < BT_5_2_SPECTRUM_ANALYSIS_SAMPLES; i++) {
        float sample = (float)audio_data[i] / 255.0f;  // Normalize to 0-1
        signal_power += sample * sample;
        
        // Simple noise estimation (high-frequency components)
        if (i > 0) {
            float diff = fabsf(sample - (float)audio_data[i-1] / 255.0f);
            noise_power += diff * diff;
        }
    }

    // Calculate signal quality
    if (signal_power > 0.0f) {
        float snr = signal_power / (noise_power + 0.001f);  // Avoid division by zero
        optimizer->signal_quality = fminf(1.0f, snr / 10.0f);  // Normalize to 0-1
    }

    // Detect interference
    if (optimizer->interference_detection_enabled) {
        optimizer->interference_level = noise_power / (signal_power + 0.001f);
    }
}

/**
 * @brief Optimize spectrum parameters based on analysis
 */
static void optimize_spectrum_parameters(bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer) {
        return;
    }

    // Adjust center frequency based on interference
    if (optimizer->interference_level > 0.3f && optimizer->adaptive_enabled) {
        // Try to find better frequency
        float frequency_offset = optimizer->interference_level * optimizer->channel_spacing;
        optimizer->optimal_frequency = optimizer->center_frequency + frequency_offset;
        
        // Clamp to valid Bluetooth range
        optimizer->optimal_frequency = fmaxf(2402.0f, fminf(2480.0f, optimizer->optimal_frequency));
    }

    // Adjust power level based on signal quality
    if (optimizer->signal_quality < 0.7f && optimizer->adaptive_enabled) {
        optimizer->power_level = fminf(20.0f, optimizer->power_level + 2.0f);  // Increase power
    } else if (optimizer->signal_quality > 0.9f && optimizer->power_level > 0) {
        optimizer->power_level = fmaxf(0.0f, optimizer->power_level - 1.0f);  // Decrease power
    }
}

/**
 * @brief Detect audio distortion in packet
 */
static bool detect_audio_distortion(const uint8_t* audio_data, size_t size, float* distortion_level) {
    if (!audio_data || size < 2 || !distortion_level) {
        return false;
    }

    *distortion_level = 0.0f;
    size_t distortion_count = 0;

    // Check for sudden changes and clipping
    for (size_t i = 1; i < size; i++) {
        float current = (float)audio_data[i] / 255.0f;
        float previous = (float)audio_data[i-1] / 255.0f;
        
        // Check for sudden changes (potential distortion)
        float diff = fabsf(current - previous);
        if (diff > 0.3f) {  // 30% change threshold
            distortion_count++;
        }
        
        // Check for clipping
        if (current > 0.95f || current < 0.05f) {
            distortion_count++;
        }
    }

    *distortion_level = (float)distortion_count / size;
    return *distortion_level > 0.1f;  // 10% distortion threshold
}

/**
 * @brief Apply distortion correction to audio data
 */
static void apply_distortion_correction(bt_lag_corrector_t* corrector, uint8_t* audio_data, size_t size) {
    if (!corrector || !audio_data || size == 0) {
        return;
    }

    // Simple distortion correction: smooth out sudden changes
    for (size_t i = 1; i < size - 1; i++) {
        float current = (float)audio_data[i] / 255.0f;
        float previous = (float)audio_data[i-1] / 255.0f;
        float next = (float)audio_data[i+1] / 255.0f;
        
        // Calculate average of neighbors
        float average = (previous + next) / 2.0f;
        
        // Apply smoothing if current value deviates too much
        if (fabsf(current - average) > 0.2f) {
            float corrected = current * 0.7f + average * 0.3f;  // 30% smoothing
            audio_data[i] = (uint8_t)(corrected * 255.0f);
        }
    }
}

/**
 * @brief Process jitter buffer for lag correction
 */
static bool bt_jitter_buffer_process(bt_lag_corrector_t* corrector, 
                                    const uint8_t* input_data, size_t input_size,
                                    uint8_t* output_data, size_t* output_size) {
    if (!corrector || !input_data || !output_data || !output_size) {
        return false;
    }

    // Simple jitter buffer implementation
    // In a real implementation, this would be more sophisticated with proper buffering and timing
    
    if (input_size <= *output_size) {
        memcpy(output_data, input_data, input_size);
        *output_size = input_size;
        return true;
    }

    return false;
}

/**
 * @brief Get current time in milliseconds
 */
static uint64_t bt_get_current_time_ms(void) {
    // Simple time implementation
    // In a real implementation, this would use high-resolution timer
    static uint64_t counter = 0;
    return ++counter * 10;  // Simulate 10ms increments
}
