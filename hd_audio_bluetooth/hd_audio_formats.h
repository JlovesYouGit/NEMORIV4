/* SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved. */
/* SPDX-License-Identifier: MIT */

#ifndef HD_AUDIO_FORMATS_H
#define HD_AUDIO_FORMATS_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

// Forward declaration
typedef struct hd_audio_processor hd_audio_processor_t;

/**
 * @brief HD Audio codec types
 */
typedef enum {
    HD_AUDIO_CODEC_SBC = 0,        // Subband Coding (default)
    HD_AUDIO_CODEC_AAC,             // Advanced Audio Coding
    HD_AUDIO_CODEC_LDAC,            // Sony LDAC (HD audio)
    HD_AUDIO_CODEC_APTX,            // aptX (standard)
    HD_AUDIO_CODEC_APTX_HD,         // aptX HD (high definition)
    HD_AUDIO_CODEC_LC3,             // Low Complexity Communications Codec (Bluetooth 5.2)
    HD_AUDIO_CODEC_LC3_PLUS,        // LC3+ (enhanced)
    HD_AUDIO_CODEC_OPUS,            // Opus (versatile)
    HD_AUDIO_CODEC_MAX
} hd_audio_codec_t;

/**
 * @brief HD audio quality levels
 */
typedef enum {
    HD_AUDIO_QUALITY_STANDARD = 0,  // Standard quality
    HD_AUDIO_QUALITY_GOOD,          // Good quality
    HD_AUDIO_QUALITY_HIGH,          // High quality
    HD_AUDIO_QUALITY_HD,            // High definition
    HD_AUDIO_QUALITY_ULTRA_HD,      // Ultra high definition
    HD_AUDIO_QUALITY_MAX
} hd_audio_quality_t;

/**
 * @brief HD audio configuration
 */
typedef struct {
    hd_audio_codec_t codec;          // Audio codec
    uint32_t sample_rate;            // Sample rate in Hz
    uint32_t channels;                // Number of channels
    uint32_t bit_depth;              // Bit depth (16, 24, or 32)
    uint32_t bitrate;                // Target bitrate in bps
    bool enable_hd;                  // Enable HD audio processing
    bool enable_5_2;                 // Enable Bluetooth 5.2 features
    bool enable_le_audio;            // Enable LE Audio
} hd_audio_config_t;

/**
 * @brief HD audio processor status
 */
typedef struct {
    uint64_t frames_processed;       // Total frames processed
    uint64_t bytes_processed;        // Total bytes processed
    uint32_t current_bitrate;         // Current bitrate
    float peak_level;                // Peak audio level
    float average_level;             // Average audio level
    bool processing_enabled;         // Processing enabled flag
    bool hd_mode_enabled;            // HD mode enabled flag
} hd_audio_status_t;

/**
 * @brief HD audio processor structure
 */
struct hd_audio_processor {
    hd_audio_config_t config;        // Audio configuration
    int16_t* input_buffer;           // Input audio buffer
    int16_t* output_buffer;          // Output audio buffer
    float* temp_buffer;              // Temporary processing buffer
    size_t frame_size;               // Frame size for processing
    float eq_bands[5];               // 5-band equalizer
    float loudness_target;           // Target loudness level
    float compression_ratio;         // Dynamic range compression ratio
    float compression_threshold;      // Compression threshold
    bool processing_enabled;         // Processing enabled flag
    bool hd_mode_enabled;            // HD mode enabled flag
    
    // Statistics
    uint64_t frames_processed;       // Total frames processed
    uint64_t bytes_processed;        // Total bytes processed
    uint32_t current_bitrate;         // Current bitrate
    float peak_level;                // Peak audio level
    float average_level;             // Average audio level
    
    bool initialized;                // Initialization flag
};

/**
 * @brief Equalizer band definitions
 */
#define HD_AUDIO_EQ_BANDS 5
#define HD_AUDIO_EQ_BAND_1_60HZ      0   // 60 Hz band
#define HD_AUDIO_EQ_BAND_2_250HZ     1   // 250 Hz band
#define HD_AUDIO_EQ_BAND_3_1KHZ      2   // 1 kHz band
#define HD_AUDIO_EQ_BAND_4_4KHZ      3   // 4 kHz band
#define HD_AUDIO_EQ_BAND_5_16KHZ     4   // 16 kHz band

/**
 * @brief Initialize HD audio processor
 * @param processor Pointer to processor structure
 * @param config Audio configuration
 * @return true on success, false on failure
 */
bool hd_audio_processor_init(hd_audio_processor_t* processor, const hd_audio_config_t* config);

/**
 * @brief Cleanup HD audio processor
 * @param processor Pointer to processor structure
 */
void hd_audio_processor_cleanup(hd_audio_processor_t* processor);

/**
 * @brief Process HD audio frame
 * @param processor Pointer to processor structure
 * @param input_data Input audio data
 * @param input_size Input data size
 * @param output_data Output buffer for processed data
 * @param output_size Pointer to output size (in/out)
 * @return true on success, false on failure
 */
bool hd_audio_processor_process_frame(hd_audio_processor_t* processor, 
                                     const uint8_t* input_data, size_t input_size,
                                     uint8_t* output_data, size_t* output_size);

/**
 * @brief Process SBC codec
 * @param processor Pointer to processor structure
 * @param input Input audio samples
 * @param samples Number of samples
 * @param output Output buffer
 * @param output_size Pointer to output size
 * @return true on success, false on failure
 */
bool hd_audio_process_sbc(hd_audio_processor_t* processor, const int16_t* input, 
                          size_t samples, uint8_t* output, size_t* output_size);

/**
 * @brief Process AAC codec
 * @param processor Pointer to processor structure
 * @param input Input audio samples
 * @param samples Number of samples
 * @param output Output buffer
 * @param output_size Pointer to output size
 * @return true on success, false on failure
 */
bool hd_audio_process_aac(hd_audio_processor_t* processor, const int16_t* input, 
                          size_t samples, uint8_t* output, size_t* output_size);

/**
 * @brief Process LDAC codec
 * @param processor Pointer to processor structure
 * @param input Input audio samples
 * @param samples Number of samples
 * @param output Output buffer
 * @param output_size Pointer to output size
 * @return true on success, false on failure
 */
bool hd_audio_process_ldac(hd_audio_processor_t* processor, const int16_t* input, 
                           size_t samples, uint8_t* output, size_t* output_size);

/**
 * @brief Process aptX codec
 * @param processor Pointer to processor structure
 * @param input Input audio samples
 * @param samples Number of samples
 * @param output Output buffer
 * @param output_size Pointer to output size
 * @return true on success, false on failure
 */
bool hd_audio_process_aptx(hd_audio_processor_t* processor, const int16_t* input, 
                           size_t samples, uint8_t* output, size_t* output_size);

/**
 * @brief Process aptX HD codec
 * @param processor Pointer to processor structure
 * @param input Input audio samples
 * @param samples Number of samples
 * @param output Output buffer
 * @param output_size Pointer to output size
 * @return true on success, false on failure
 */
bool hd_audio_process_aptx_hd(hd_audio_processor_t* processor, const int16_t* input, 
                             size_t samples, uint8_t* output, size_t* output_size);

/**
 * @brief Process LC3 codec
 * @param processor Pointer to processor structure
 * @param input Input audio samples
 * @param samples Number of samples
 * @param output Output buffer
 * @param output_size Pointer to output size
 * @return true on success, false on failure
 */
bool hd_audio_process_lc3(hd_audio_processor_t* processor, const int16_t* input, 
                         size_t samples, uint8_t* output, size_t* output_size);

/**
 * @brief Process Opus codec
 * @param processor Pointer to processor structure
 * @param input Input audio samples
 * @param samples Number of samples
 * @param output Output buffer
 * @param output_size Pointer to output size
 * @return true on success, false on failure
 */
bool hd_audio_process_opus(hd_audio_processor_t* processor, const int16_t* input, 
                           size_t samples, uint8_t* output, size_t* output_size);

/**
 * @brief Set equalizer bands
 * @param processor Pointer to processor structure
 * @param bands Array of 5 band gains (in dB)
 * @param band_count Number of bands (should be 5)
 * @return true on success, false on failure
 */
bool hd_audio_processor_set_eq(hd_audio_processor_t* processor, const float* bands, size_t band_count);

/**
 * @brief Set loudness target
 * @param processor Pointer to processor structure
 * @param target_loudness Target loudness in dB
 * @return true on success, false on failure
 */
bool hd_audio_processor_set_loudness_target(hd_audio_processor_t* processor, float target_loudness);

/**
 * @brief Set compression parameters
 * @param processor Pointer to processor structure
 * @param ratio Compression ratio
 * @param threshold Compression threshold in dB
 * @return true on success, false on failure
 */
bool hd_audio_processor_set_compression(hd_audio_processor_t* processor, float ratio, float threshold);

/**
 * @brief Get processor status
 * @param processor Pointer to processor structure
 * @param status Pointer to status structure
 * @return true on success, false on failure
 */
bool hd_audio_processor_get_status(const hd_audio_processor_t* processor, hd_audio_status_t* status);

/**
 * @brief Enable/disable processing
 * @param processor Pointer to processor structure
 * @param enabled Processing enabled flag
 */
void hd_audio_processor_set_processing_enabled(hd_audio_processor_t* processor, bool enabled);

/**
 * @brief Enable/disable HD mode
 * @param processor Pointer to processor structure
 * @param enabled HD mode enabled flag
 */
void hd_audio_processor_set_hd_mode_enabled(hd_audio_processor_t* processor, bool enabled);

/**
 * @brief Create default HD audio configuration
 * @param config Pointer to configuration structure
 */
void hd_audio_config_default(hd_audio_config_t* config);

/**
 * @brief Create configuration optimized for HD audio
 * @param config Pointer to configuration structure
 */
void hd_audio_config_hd_audio(hd_audio_config_t* config);

/**
 * @brief Create configuration optimized for Bluetooth 5.2
 * @param config Pointer to configuration structure
 */
void hd_audio_config_bluetooth_5_2(hd_audio_config_t* config);

/**
 * @brief Get codec name
 * @param codec Codec type
 * @return Codec name string
 */
static inline const char* hd_audio_codec_name(hd_audio_codec_t codec) {
    switch (codec) {
        case HD_AUDIO_CODEC_SBC:
            return "SBC";
        case HD_AUDIO_CODEC_AAC:
            return "AAC";
        case HD_AUDIO_CODEC_LDAC:
            return "LDAC";
        case HD_AUDIO_CODEC_APTX:
            return "aptX";
        case HD_AUDIO_CODEC_APTX_HD:
            return "aptX HD";
        case HD_AUDIO_CODEC_LC3:
            return "LC3";
        case HD_AUDIO_CODEC_LC3_PLUS:
            return "LC3+";
        case HD_AUDIO_CODEC_OPUS:
            return "Opus";
        default:
            return "Unknown";
    }
}

/**
 * @brief Get codec bitrate range
 * @param codec Codec type
 * @param min_bitrate Pointer to minimum bitrate
 * @param max_bitrate Pointer to maximum bitrate
 * @return true on success, false on failure
 */
static inline bool hd_audio_codec_get_bitrate_range(hd_audio_codec_t codec, 
                                                     uint32_t* min_bitrate, uint32_t* max_bitrate) {
    if (!min_bitrate || !max_bitrate) {
        return false;
    }

    switch (codec) {
        case HD_AUDIO_CODEC_SBC:
            *min_bitrate = 32000;
            *max_bitrate = 328000;
            break;
        case HD_AUDIO_CODEC_AAC:
            *min_bitrate = 64000;
            *max_bitrate = 264000;
            break;
        case HD_AUDIO_CODEC_LDAC:
            *min_bitrate = 330000;
            *max_bitrate = 990000;
            break;
        case HD_AUDIO_CODEC_APTX:
            *min_bitrate = 320000;
            *max_bitrate = 352000;
            break;
        case HD_AUDIO_CODEC_APTX_HD:
            *min_bitrate = 400000;
            *max_bitrate = 576000;
            break;
        case HD_AUDIO_CODEC_LC3:
            *min_bitrate = 160000;
            *max_bitrate = 320000;
            break;
        case HD_AUDIO_CODEC_LC3_PLUS:
            *min_bitrate = 240000;
            *max_bitrate = 480000;
            break;
        case HD_AUDIO_CODEC_OPUS:
            *min_bitrate = 6000;
            *max_bitrate = 510000;
            break;
        default:
            return false;
    }

    return true;
}

/**
 * @brief Check if codec supports HD audio
 * @param codec Codec type
 * @return true if HD audio supported, false otherwise
 */
static inline bool hd_audio_codec_supports_hd(hd_audio_codec_t codec) {
    return (codec == HD_AUDIO_CODEC_LDAC || 
            codec == HD_AUDIO_CODEC_APTX_HD ||
            codec == HD_AUDIO_CODEC_OPUS);
}

/**
 * @brief Check if codec supports Bluetooth 5.2
 * @param codec Codec type
 * @return true if Bluetooth 5.2 supported, false otherwise
 */
static inline bool hd_audio_codec_supports_bluetooth_5_2(hd_audio_codec_t codec) {
    return (codec == HD_AUDIO_CODEC_LC3 || 
            codec == HD_AUDIO_CODEC_LC3_PLUS ||
            codec == HD_AUDIO_CODEC_OPUS);
}

/**
 * @brief Get current processing latency in milliseconds
 * @param processor Pointer to processor structure
 * @return Processing latency in milliseconds
 */
static inline float hd_audio_processor_get_latency(const hd_audio_processor_t* processor) {
    if (!processor || processor->config.sample_rate == 0) {
        return 0.0f;
    }
    
    // Calculate frame duration
    float frame_duration = (float)processor->frame_size / processor->config.sample_rate * 1000.0f;
    
    // Add processing overhead (estimated)
    float processing_overhead = processor->hd_mode_enabled ? 5.0f : 2.0f;
    
    return frame_duration + processing_overhead;
}

/**
 * @brief Check if processor is ready for processing
 * @param processor Pointer to processor structure
 * @return true if ready, false otherwise
 */
static inline bool hd_audio_processor_is_ready(const hd_audio_processor_t* processor) {
    return processor && processor->initialized;
}

// Constants
#define HD_AUDIO_MIN_SAMPLE_RATE 8000
#define HD_AUDIO_MAX_SAMPLE_RATE 192000
#define HD_AUDIO_DEFAULT_SAMPLE_RATE 48000
#define HD_AUDIO_MIN_CHANNELS 1
#define HD_AUDIO_MAX_CHANNELS 8
#define HD_AUDIO_DEFAULT_CHANNELS 2
#define HD_AUDIO_MIN_BIT_DEPTH 16
#define HD_AUDIO_MAX_BIT_DEPTH 32
#define HD_AUDIO_DEFAULT_BIT_DEPTH 16
#define HD_AUDIO_MIN_BITRATE 32000
#define HD_AUDIO_MAX_BITRATE 1500000
#define HD_AUDIO_DEFAULT_BITRATE 328000

#define HD_AUDIO_SBC_FRAME_SIZE 128
#define HD_AUDIO_AAC_FRAME_SIZE 1024
#define HD_AUDIO_LDAC_FRAME_SIZE 256
#define HD_AUDIO_APTX_FRAME_SIZE 192
#define HD_AUDIO_LC3_FRAME_SIZE 40

#define HD_AUDIO_MAX_LATENCY_MS 200
#define HD_AUDIO_MIN_LATENCY_MS 10
#define HD_AUDIO_DEFAULT_LATENCY_MS 40

// Error codes
typedef enum {
    HD_AUDIO_SUCCESS = 0,
    HD_AUDIO_ERROR_INVALID_PARAM,
    HD_AUDIO_ERROR_NOT_INITIALIZED,
    HD_AUDIO_ERROR_BUFFER_OVERFLOW,
    HD_AUDIO_ERROR_CODEC_NOT_SUPPORTED,
    HD_AUDIO_ERROR_PROCESSING_FAILED,
    HD_AUDIO_ERROR_MEMORY_ALLOCATION,
    HD_AUDIO_ERROR_CONFIG_INVALID
} hd_audio_error_t;

/**
 * @brief Get error string for error code
 * @param error Error code
 * @return Error description string
 */
static inline const char* hd_audio_error_string(hd_audio_error_t error) {
    switch (error) {
        case HD_AUDIO_SUCCESS:
            return "Success";
        case HD_AUDIO_ERROR_INVALID_PARAM:
            return "Invalid parameter";
        case HD_AUDIO_ERROR_NOT_INITIALIZED:
            return "Not initialized";
        case HD_AUDIO_ERROR_BUFFER_OVERFLOW:
            return "Buffer overflow";
        case HD_AUDIO_ERROR_CODEC_NOT_SUPPORTED:
            return "Codec not supported";
        case HD_AUDIO_ERROR_PROCESSING_FAILED:
            return "Processing failed";
        case HD_AUDIO_ERROR_MEMORY_ALLOCATION:
            return "Memory allocation failed";
        case HD_AUDIO_ERROR_CONFIG_INVALID:
            return "Invalid configuration";
        default:
            return "Unknown error";
    }
}

#ifdef __cplusplus
}
#endif

#endif // HD_AUDIO_FORMATS_H
