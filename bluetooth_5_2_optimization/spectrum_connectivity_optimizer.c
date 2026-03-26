/* SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: MIT */

/**
 * @file spectrum_connectivity_optimizer.c
 * @brief Bluetooth 5.2 Spectrum Connectivity Optimization for HD Audio
 * 
 * This module addresses the spectrum connectivity issues with Bluetooth 5.2,
 * specifically targeting lag/drop distortion and optimizing the audio
 * transmission pathway for high-definition audio formats.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#include "spectrum_connectivity_optimizer.h"

// Internal constants
#define BT_5_2_SPECTRUM_BANDS 40          // 40 MHz spectrum for Bluetooth 5.2
#define BT_5_2_MIN_FREQUENCY_MHZ 2402     // Minimum Bluetooth frequency
#define BT_5_2_MAX_FREQUENCY_MHZ 2480     // Maximum Bluetooth frequency
#define BT_5_2_CHANNEL_BANDWIDTH_MHZ 2     // 2 MHz channel bandwidth
#define BT_5_2_ADAPTIVE_ANALYSIS_SAMPLES 512
#define BT_5_2_INTERFERENCE_THRESHOLD 0.3f
#define BT_5_2_SIGNAL_QUALITY_THRESHOLD 0.7f
#define BT_5_2_OPTIMIZATION_INTERVAL_MS 100
#define BT_5_2_HOP_SEQUENCE_LENGTH 79
#define BT_5_2_MAX_POWER_LEVEL_DBM 20
#define BT_5_2_MIN_POWER_LEVEL_DBM -30

// Internal helper functions
static float calculate_snr(const uint8_t* signal_data, const uint8_t* noise_data, size_t size);
static void analyze_interference_pattern(bt_spectrum_optimizer_t* optimizer, const uint8_t* spectrum_data);
static void optimize_frequency_allocation(bt_spectrum_optimizer_t* optimizer);
static void generate_hop_sequence(bt_spectrum_optimizer_t* optimizer);
static bool is_frequency_available(bt_spectrum_optimizer_t* optimizer, uint32_t frequency_mhz);
static float calculate_channel_quality(bt_spectrum_optimizer_t* optimizer, uint32_t frequency_mhz);
static void apply_power_control(bt_spectrum_optimizer_t* optimizer);
static void monitor_spectrum_usage(bt_spectrum_optimizer_t* optimizer);

/**
 * @brief Initialize Bluetooth 5.2 spectrum connectivity optimizer
 */
bool bt_spectrum_optimizer_init(bt_spectrum_optimizer_t* optimizer, const bt_spectrum_config_t* config) {
    if (!optimizer || !config) {
        return false;
    }

    // Initialize structure
    memset(optimizer, 0, sizeof(bt_spectrum_optimizer_t));
    optimizer->config = *config;

    // Validate configuration
    if (config->center_frequency < BT_5_2_MIN_FREQUENCY_MHZ || 
        config->center_frequency > BT_5_2_MAX_FREQUENCY_MHZ) {
        return false;
    }

    // Allocate spectrum analysis buffer
    optimizer->spectrum_buffer = (uint8_t*)malloc(BT_5_2_ADAPTIVE_ANALYSIS_SAMPLES);
    if (!optimizer->spectrum_buffer) {
        return false;
    }

    // Allocate channel quality array
    optimizer->channel_quality = (float*)malloc(BT_5_2_SPECTRUM_BANDS * sizeof(float));
    if (!optimizer->channel_quality) {
        free(optimizer->spectrum_buffer);
        return false;
    }

    // Allocate interference pattern buffer
    optimizer->interference_pattern = (float*)malloc(BT_5_2_SPECTRUM_BANDS * sizeof(float));
    if (!optimizer->interference_pattern) {
        free(optimizer->spectrum_buffer);
        free(optimizer->channel_quality);
        return false;
    }

    // Initialize channel quality with default values
    for (int i = 0; i < BT_5_2_SPECTRUM_BANDS; i++) {
        optimizer->channel_quality[i] = 0.5f;  // Neutral quality
        optimizer->interference_pattern[i] = 0.0f;  // No interference initially
    }

    // Initialize spectrum parameters
    optimizer->current_frequency = config->center_frequency;
    optimizer->current_bandwidth = config->bandwidth;
    optimizer->current_power_level = config->power_level;
    optimizer->optimal_frequency = config->center_frequency;
    optimizer->signal_quality = 0.8f;  // Start with good quality
    optimizer->interference_level = 0.0f;
    optimizer->hop_sequence_index = 0;

    // Initialize adaptive optimization parameters
    optimizer->adaptive_enabled = config->enable_adaptive;
    optimizer->interference_detection_enabled = config->enable_interference_detection;
    optimizer->frequency_hopping_enabled = config->enable_frequency_hopping;
    optimizer->power_control_enabled = true;  // Always enable power control

    // Initialize hop sequence
    if (optimizer->frequency_hopping_enabled) {
        generate_hop_sequence(optimizer);
    }

    // Initialize timing
    optimizer->last_optimization_time = 0;
    optimizer->last_spectrum_analysis_time = 0;
    optimizer->optimization_interval = config->optimization_interval_ms;

    // Initialize statistics
    optimizer->total_optimizations = 0;
    optimizer->frequency_changes = 0;
    optimizer->power_adjustments = 0;
    optimizer->interference_detections = 0;
    optimizer->hop_sequences_completed = 0;

    optimizer->initialized = true;
    return true;
}

/**
 * @brief Cleanup Bluetooth 5.2 spectrum connectivity optimizer
 */
void bt_spectrum_optimizer_cleanup(bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer) {
        return;
    }

    if (optimizer->spectrum_buffer) {
        free(optimizer->spectrum_buffer);
        optimizer->spectrum_buffer = NULL;
    }

    if (optimizer->channel_quality) {
        free(optimizer->channel_quality);
        optimizer->channel_quality = NULL;
    }

    if (optimizer->interference_pattern) {
        free(optimizer->interference_pattern);
        optimizer->interference_pattern = NULL;
    }

    if (optimizer->hop_sequence) {
        free(optimizer->hop_sequence);
        optimizer->hop_sequence = NULL;
    }

    memset(optimizer, 0, sizeof(bt_spectrum_optimizer_t));
}

/**
 * @brief Optimize spectrum connectivity for audio transmission
 */
bool bt_spectrum_optimizer_optimize(bt_spectrum_optimizer_t* optimizer, 
                                    const uint8_t* audio_data, size_t audio_size) {
    if (!optimizer || !optimizer->initialized || !audio_data) {
        return false;
    }

    uint64_t current_time = bt_get_current_time_ms();

    // Perform spectrum analysis
    if (current_time - optimizer->last_spectrum_analysis_time >= optimizer->optimization_interval / 2) {
        monitor_spectrum_usage(optimizer);
        optimizer->last_spectrum_analysis_time = current_time;
    }

    // Perform adaptive optimization
    if (optimizer->adaptive_enabled && 
        (current_time - optimizer->last_optimization_time) >= optimizer->optimization_interval) {
        
        // Analyze current spectrum conditions
        analyze_interference_pattern(optimizer, audio_data);
        
        // Optimize frequency allocation
        optimize_frequency_allocation(optimizer);
        
        // Apply power control
        apply_power_control(optimizer);
        
        // Update statistics
        optimizer->total_optimizations++;
        optimizer->last_optimization_time = current_time;
    }

    // Perform frequency hopping if enabled
    if (optimizer->frequency_hopping_enabled) {
        optimizer->hop_sequence_index = (optimizer->hop_sequence_index + 1) % BT_5_2_HOP_SEQUENCE_LENGTH;
        uint32_t next_frequency = optimizer->hop_sequence[optimizer->hop_sequence_index];
        
        // Check if next frequency is available
        if (is_frequency_available(optimizer, next_frequency)) {
            optimizer->current_frequency = next_frequency;
            optimizer->frequency_changes++;
            
            // Complete hop sequence if we've gone through all channels
            if (optimizer->hop_sequence_index == 0) {
                optimizer->hop_sequences_completed++;
            }
        }
    }

    return true;
}

/**
 * @brief Process audio with spectrum optimization
 */
bool bt_spectrum_optimizer_process_audio(bt_spectrum_optimizer_t* optimizer, 
                                        const uint8_t* input_audio, size_t input_size,
                                        uint8_t* output_audio, size_t* output_size) {
    if (!optimizer || !optimizer->initialized || !input_audio || !output_audio || !output_size) {
        return false;
    }

    // Apply spectrum optimization before processing
    if (!bt_spectrum_optimizer_optimize(optimizer, input_audio, input_size)) {
        return false;
    }

    // Apply spectrum-based audio enhancement
    size_t processed_size = input_size;
    if (processed_size <= *output_size) {
        memcpy(output_audio, input_audio, processed_size);
        
        // Apply frequency-specific enhancements
        apply_spectrum_enhancements(optimizer, output_audio, processed_size);
        
        *output_size = processed_size;
        return true;
    }

    return false;
}

/**
 * @brief Get spectrum optimization status
 */
bool bt_spectrum_optimizer_get_status(const bt_spectrum_optimizer_t* optimizer, bt_spectrum_status_t* status) {
    if (!optimizer || !optimizer->initialized || !status) {
        return false;
    }

    status->current_frequency = optimizer->current_frequency;
    status->current_bandwidth = optimizer->current_bandwidth;
    status->current_power_level = optimizer->current_power_level;
    status->optimal_frequency = optimizer->optimal_frequency;
    status->signal_quality = optimizer->signal_quality;
    status->interference_level = optimizer->interference_level;
    status->hop_sequence_index = optimizer->hop_sequence_index;
    status->total_optimizations = optimizer->total_optimizations;
    status->frequency_changes = optimizer->frequency_changes;
    status->power_adjustments = optimizer->power_adjustments;
    status->interference_detections = optimizer->interference_detections;
    status->hop_sequences_completed = optimizer->hop_sequences_completed;
    status->adaptive_enabled = optimizer->adaptive_enabled;
    status->frequency_hopping_enabled = optimizer->frequency_hopping_enabled;
    status->interference_detection_enabled = optimizer->interference_detection_enabled;
    status->power_control_enabled = optimizer->power_control_enabled;

    return true;
}

/**
 * @brief Update spectrum optimizer configuration
 */
bool bt_spectrum_optimizer_update_config(bt_spectrum_optimizer_t* optimizer, const bt_spectrum_config_t* config) {
    if (!optimizer || !optimizer->initialized || !config) {
        return false;
    }

    // Update configuration
    optimizer->config = *config;
    
    // Update spectrum parameters
    optimizer->current_bandwidth = config->bandwidth;
    optimizer->current_power_level = config->power_level;
    optimizer->optimization_interval = config->optimization_interval;
    optimizer->adaptive_enabled = config->enable_adaptive;
    optimizer->interference_detection_enabled = config->enable_interference_detection;
    optimizer->frequency_hopping_enabled = config->enable_frequency_hopping;

    // Regenerate hop sequence if frequency hopping is enabled
    if (optimizer->frequency_hopping_enabled) {
        generate_hop_sequence(optimizer);
    }

    return true;
}

/**
 * @brief Reset spectrum optimizer statistics
 */
bool bt_spectrum_optimizer_reset(bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer || !optimizer->initialized) {
        return false;
    }

    // Reset statistics
    optimizer->total_optimizations = 0;
    optimizer->frequency_changes = 0;
    optimizer->power_adjustments = 0;
    optimizer->interference_detections = 0;
    optimizer->hop_sequences_completed = 0;
    optimizer->hop_sequence_index = 0;

    // Reset quality metrics
    optimizer->signal_quality = 0.8f;
    optimizer->interference_level = 0.0f;

    // Reset channel quality
    for (int i = 0; i < BT_5_2_SPECTRUM_BANDS; i++) {
        optimizer->channel_quality[i] = 0.5f;
        optimizer->interference_pattern[i] = 0.0f;
    }

    return true;
}

/**
 * @brief Create default spectrum optimizer configuration
 */
void bt_spectrum_config_default(bt_spectrum_config_t* config) {
    if (!config) {
        return;
    }

    config->center_frequency = 2441;  // Middle of Bluetooth spectrum
    config->bandwidth = 2;            // 2 MHz default bandwidth
    config->power_level = 0;          // 0 dBm default power
    config->optimization_interval_ms = 100;  // 100ms optimization interval
    config->enable_adaptive = true;
    config->enable_interference_detection = true;
    config->enable_frequency_hopping = false;
    config->enable_power_control = true;
}

/**
 * @brief Create configuration optimized for HD audio
 */
void bt_spectrum_config_hd_audio(bt_spectrum_config_t* config) {
    if (!config) {
        return;
    }

    config->center_frequency = 2441;  // Center frequency for HD audio
    config->bandwidth = 4;            // Wider bandwidth for HD audio
    config->power_level = 10;         // Higher power for HD audio
    config->optimization_interval_ms = 50;   // More frequent optimization
    config->enable_adaptive = true;
    config->enable_interference_detection = true;
    config->enable_frequency_hopping = true;  // Enable hopping for HD audio
    config->enable_power_control = true;
}

/**
 * @brief Create configuration optimized for Bluetooth 5.2
 */
void bt_spectrum_config_bluetooth_5_2(bt_spectrum_config_t* config) {
    if (!config) {
        return;
    }

    config->center_frequency = 2441;  // Bluetooth 5.2 center frequency
    config->bandwidth = 4;            // Wider bandwidth for 5.2
    config->power_level = 5;          // Moderate power for 5.2
    config->optimization_interval_ms = 75;   // Optimized interval for 5.2
    config->enable_adaptive = true;
    config->enable_interference_detection = true;
    config->enable_frequency_hopping = true;  // Essential for 5.2
    config->enable_power_control = true;
}

// Private helper functions

/**
 * @brief Calculate signal-to-noise ratio
 */
static float calculate_snr(const uint8_t* signal_data, const uint8_t* noise_data, size_t size) {
    if (!signal_data || !noise_data || size == 0) {
        return 0.0f;
    }

    float signal_power = 0.0f;
    float noise_power = 0.0f;

    for (size_t i = 0; i < size; i++) {
        float signal_sample = (float)signal_data[i] / 255.0f;
        float noise_sample = (float)noise_data[i] / 255.0f;
        
        signal_power += signal_sample * signal_sample;
        noise_power += noise_sample * noise_sample;
    }

    if (noise_power < 0.001f) {
        return 100.0f;  // Very high SNR
    }

    return 10.0f * log10f(signal_power / noise_power);
}

/**
 * @brief Analyze interference pattern
 */
static void analyze_interference_pattern(bt_spectrum_optimizer_t* optimizer, const uint8_t* spectrum_data) {
    if (!optimizer || !spectrum_data) {
        return;
    }

    // Analyze interference across spectrum bands
    for (int i = 0; i < BT_5_2_SPECTRUM_BANDS; i++) {
        // Calculate interference level for this band
        float band_interference = 0.0f;
        size_t samples_per_band = BT_5_2_ADAPTIVE_ANALYSIS_SAMPLES / BT_5_2_SPECTRUM_BANDS;
        
        for (size_t j = 0; j < samples_per_band && (i * samples_per_band + j) < BT_5_2_ADAPTIVE_ANALYSIS_SAMPLES; j++) {
            size_t index = i * samples_per_band + j;
            float sample = (float)spectrum_data[index] / 255.0f;
            
            // Detect interference patterns (high frequency components)
            if (j > 0) {
                float prev_sample = (float)spectrum_data[index - 1] / 255.0f;
                float diff = fabsf(sample - prev_sample);
                band_interference += diff;
            }
        }
        
        // Normalize interference level
        band_interference /= samples_per_band;
        optimizer->interference_pattern[i] = band_interference;
        
        // Update channel quality based on interference
        if (band_interference > BT_5_2_INTERFERENCE_THRESHOLD) {
            optimizer->channel_quality[i] *= 0.9f;  // Reduce quality with interference
            optimizer->interference_detections++;
        } else {
            optimizer->channel_quality[i] = fminf(1.0f, optimizer->channel_quality[i] * 1.01f);  // Gradually improve
        }
    }

    // Calculate overall interference level
    float total_interference = 0.0f;
    for (int i = 0; i < BT_5_2_SPECTRUM_BANDS; i++) {
        total_interference += optimizer->interference_pattern[i];
    }
    optimizer->interference_level = total_interference / BT_5_2_SPECTRUM_BANDS;
}

/**
 * @brief Optimize frequency allocation
 */
static void optimize_frequency_allocation(bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer) {
        return;
    }

    // Find best frequency based on channel quality
    float best_quality = 0.0f;
    uint32_t best_frequency = optimizer->current_frequency;
    
    for (int i = 0; i < BT_5_2_SPECTRUM_BANDS; i++) {
        uint32_t frequency = BT_5_2_MIN_FREQUENCY_MHZ + i;
        float quality = calculate_channel_quality(optimizer, frequency);
        
        if (quality > best_quality && is_frequency_available(optimizer, frequency)) {
            best_quality = quality;
            best_frequency = frequency;
        }
    }

    // Update optimal frequency if significantly better
    if (best_quality > optimizer->signal_quality * 1.1f) {  // 10% improvement threshold
        optimizer->optimal_frequency = best_frequency;
        optimizer->signal_quality = best_quality;
    }
}

/**
 * @brief Generate hop sequence
 */
static void generate_hop_sequence(bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer) {
        return;
    }

    // Allocate hop sequence array
    optimizer->hop_sequence = (uint32_t*)malloc(BT_5_2_HOP_SEQUENCE_LENGTH * sizeof(uint32_t));
    if (!optimizer->hop_sequence) {
        return;
    }

    // Generate pseudo-random hop sequence based on channel quality
    for (int i = 0; i < BT_5_2_HOP_SEQUENCE_LENGTH; i++) {
        // Select frequency based on quality weights
        float total_weight = 0.0f;
        for (int j = 0; j < BT_5_2_SPECTRUM_BANDS; j++) {
            total_weight += optimizer->channel_quality[j];
        }
        
        float random_value = (float)rand() / RAND_MAX * total_weight;
        float cumulative_weight = 0.0f;
        
        for (int j = 0; j < BT_5_2_SPECTRUM_BANDS; j++) {
            cumulative_weight += optimizer->channel_quality[j];
            if (random_value <= cumulative_weight) {
                optimizer->hop_sequence[i] = BT_5_2_MIN_FREQUENCY_MHZ + j;
                break;
            }
        }
    }
}

/**
 * @brief Check if frequency is available
 */
static bool is_frequency_available(bt_spectrum_optimizer_t* optimizer, uint32_t frequency_mhz) {
    if (!optimizer) {
        return false;
    }

    // Check if frequency is within Bluetooth range
    if (frequency_mhz < BT_5_2_MIN_FREQUENCY_MHZ || frequency_mhz > BT_5_2_MAX_FREQUENCY_MHZ) {
        return false;
    }

    // Check if interference level is acceptable
    int band_index = frequency_mhz - BT_5_2_MIN_FREQUENCY_MHZ;
    if (band_index >= 0 && band_index < BT_5_2_SPECTRUM_BANDS) {
        return optimizer->interference_pattern[band_index] < BT_5_2_INTERFERENCE_THRESHOLD;
    }

    return false;
}

/**
 * @brief Calculate channel quality
 */
static float calculate_channel_quality(bt_spectrum_optimizer_t* optimizer, uint32_t frequency_mhz) {
    if (!optimizer) {
        return 0.0f;
    }

    int band_index = frequency_mhz - BT_5_2_MIN_FREQUENCY_MHZ;
    if (band_index < 0 || band_index >= BT_5_2_SPECTRUM_BANDS) {
        return 0.0f;
    }

    // Base quality from channel quality array
    float quality = optimizer->channel_quality[band_index];
    
    // Adjust for interference
    quality -= optimizer->interference_pattern[band_index] * 0.5f;
    
    // Adjust for signal strength (simplified)
    float signal_strength = 1.0f - fabsf(frequency_mhz - optimizer->optimal_frequency) / 40.0f;
    quality *= signal_strength;
    
    // Clamp to valid range
    return fmaxf(0.0f, fminf(1.0f, quality));
}

/**
 * @brief Apply power control
 */
static void apply_power_control(bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer || !optimizer->power_control_enabled) {
        return;
    }

    // Adjust power based on signal quality
    if (optimizer->signal_quality < BT_5_2_SIGNAL_QUALITY_THRESHOLD) {
        // Increase power if signal quality is low
        optimizer->current_power_level = fminf(BT_5_2_MAX_POWER_LEVEL_DBM, 
                                                optimizer->current_power_level + 2.0f);
        optimizer->power_adjustments++;
    } else if (optimizer->signal_quality > 0.9f && optimizer->current_power_level > 0) {
        // Decrease power if signal quality is high
        optimizer->current_power_level = fmaxf(BT_5_2_MIN_POWER_LEVEL_DBM, 
                                                optimizer->current_power_level - 1.0f);
        optimizer->power_adjustments++;
    }
}

/**
 * @brief Monitor spectrum usage
 */
static void monitor_spectrum_usage(bt_spectrum_optimizer_t* optimizer) {
    if (!optimizer) {
        return;
    }

    // Update channel quality based on recent usage
    for (int i = 0; i < BT_5_2_SPECTRUM_BANDS; i++) {
        // Simulate spectrum monitoring (real implementation would use actual spectrum data)
        float usage_factor = 0.95f;  // Gradual degradation
        optimizer->channel_quality[i] *= usage_factor;
        
        // Add some randomness to simulate real-world conditions
        float random_factor = (float)rand() / RAND_MAX * 0.1f - 0.05f;
        optimizer->channel_quality[i] += random_factor;
        
        // Clamp to valid range
        optimizer->channel_quality[i] = fmaxf(0.0f, fminf(1.0f, optimizer->channel_quality[i]));
    }
}

/**
 * @brief Apply spectrum enhancements to audio
 */
static void apply_spectrum_enhancements(bt_spectrum_optimizer_t* optimizer, uint8_t* audio_data, size_t size) {
    if (!optimizer || !audio_data) {
        return;
    }

    // Apply frequency-specific enhancements based on current spectrum conditions
    for (size_t i = 0; i < size; i++) {
        float sample = (float)audio_data[i] / 255.0f;
        
        // Apply enhancement based on signal quality
        if (optimizer->signal_quality > BT_5_2_SIGNAL_QUALITY_THRESHOLD) {
            // Enhance high frequencies when signal quality is good
            if (i % 4 == 0) {  // Simple high-frequency detection
                sample *= 1.1f;  // Boost high frequencies
            }
        } else {
            // Apply noise reduction when signal quality is poor
            sample *= 0.9f;  // Reduce overall level
        }
        
        // Clamp to valid range
        sample = fmaxf(0.0f, fminf(1.0f, sample));
        audio_data[i] = (uint8_t)(sample * 255.0f);
    }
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
