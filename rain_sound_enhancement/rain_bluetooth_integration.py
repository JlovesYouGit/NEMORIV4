# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Rain Sound Bluetooth Integration
Integrates rain sound enhancement with Bluetooth processing
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import logging

from nemo2riva.rain_sound_enhancement.rain_sound_processor import (
    RainSoundEnhancer, RainSoundConfig, create_light_smooth_rain_enhancer
)
from nemo2riva.bluetooth_5_2_optimization.bluetooth_lag_correction import BluetoothLagCorrector, BluetoothLagConfig
from nemo2riva.bluetooth_5_2_optimization.spectrum_connectivity_optimizer import SpectrumOptimizer, SpectrumConfig
from nemo2riva.hd_audio_bluetooth.hd_audio_formats import HDAudioProcessor, HDAudioConfig


@dataclass
class RainBluetoothConfig:
    """Configuration for rain sound Bluetooth enhancement"""
    
    # Rain sound settings
    rain_type: str = "light"  # light, moderate, heavy, storm
    smoothness_factor: float = 0.9
    lightness_factor: float = 0.8
    
    # Bluetooth optimization settings
    enable_bluetooth_optimization: bool = True
    enable_lag_correction: bool = True
    enable_spectrum_optimization: bool = True
    target_latency_ms: float = 30.0  # Slightly higher for rain sounds
    
    # Rain-specific Bluetooth settings
    preserve_rain_texture: bool = True
    rain_aware_optimization: bool = True
    smooth_transmission: bool = True
    
    # HD audio settings
    enable_hd_audio: bool = True
    hd_audio_codec: str = "LDAC"  # Best for rain sounds
    hd_audio_quality: str = "HD"


class RainBluetoothProcessor:
    """
    Processor for rain sounds with Bluetooth enhancement
    """
    
    def __init__(self, config: RainBluetoothConfig, sample_rate: int = 22050):
        self.config = config
        self.sample_rate = sample_rate
        
        # Initialize components
        self.rain_enhancer = None
        self.lag_corrector = None
        self.spectrum_optimizer = None
        self.hd_audio_processor = None
        
        # Processing state
        self.initialized = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Rain-specific metrics
        self.rain_metrics = {
            "original_smoothness": 0.0,
            "enhanced_smoothness": 0.0,
            "original_lightness": 0.0,
            "enhanced_lightness": 0.0,
            "texture_preservation": 0.0,
            "bluetooth_quality": 0.0
        }
        
        logging.info(f"Rain Bluetooth processor initialized on device: {self.device}")
    
    def initialize(self):
        """Initialize all processing components"""
        try:
            # Initialize rain sound enhancer
            rain_config = RainSoundConfig(
                rain_type=self.config.rain_type,
                smoothness_factor=self.config.smoothness_factor,
                lightness_factor=self.config.lightness_factor,
                high_freq_attenuation_db=-3.0,  # Reduce harsh frequencies
                mid_freq_boost_db=2.0,        # Gentle mid-frequency boost
                low_freq_rolloff_db=-2.0,      # Slight low-frequency rolloff
                temporal_smoothing_ms=15.0,    # Longer smoothing for smoothness
                attack_smoothing=0.2,          # Very smooth attack
                release_smoothing=0.5,         # Smooth release
                droplet_variation=0.7,         # Natural droplet variation
                spatial_spread=0.8,            # Wide spatial spread
                organic_modulation=0.6,         # Organic modulation
                texture_enhancement=True,      # Enable texture enhancement
                grain_size=0.01,               # Very fine grain
                randomization_factor=0.4,      # Natural randomization
                enable_adaptive_smoothing=True,
                adaptation_rate=0.15
            )
            self.rain_enhancer = RainSoundEnhancer(rain_config, self.sample_rate)
            self.rain_enhancer.initialize()
            
            # Initialize lag corrector (rain-optimized)
            if self.config.enable_lag_correction:
                lag_config = BluetoothLagConfig(
                    target_latency_ms=self.config.target_latency_ms,
                    jitter_buffer_size=4096,
                    correction_interval_ms=75,  # Slower correction for smoothness
                    enable_prediction=True,
                    enable_adaptive=True,
                    enable_distortion_correction=True,
                    max_correction_factor=1.3,  # Less aggressive for rain preservation
                    correction_threshold=4.0  # Higher threshold for smoothness
                )
                self.lag_corrector = BluetoothLagCorrector(lag_config)
                self.lag_corrector.initialize()
            
            # Initialize spectrum optimizer (rain-optimized)
            if self.config.enable_spectrum_optimization:
                spectrum_config = SpectrumConfig(
                    center_frequency=2441,
                    bandwidth=4,
                    power_level=5,
                    optimization_interval_ms=100,  # Slower optimization for smoothness
                    enable_adaptive=True,
                    enable_interference_detection=True,
                    enable_frequency_hopping=True,
                    # Rain-specific settings
                    interference_threshold=0.35,  # Higher threshold for smoothness
                    signal_quality_threshold=0.6,   # Lower threshold for better quality
                    hop_sequence_length=79
                )
                self.spectrum_optimizer = SpectrumOptimizer(spectrum_config)
                self.spectrum_optimizer.initialize()
            
            # Initialize HD audio processor
            if self.config.enable_hd_audio:
                hd_config = HDAudioConfig(
                    codec=self.config.hd_audio_codec,
                    sample_rate=self.sample_rate,
                    channels=2,
                    bitrate=660000 if self.config.hd_audio_codec == "LDAC" else 352000,
                    enable_hd=True,
                    enable_5_2=True,
                    enable_le_audio=True
                )
                self.hd_audio_processor = HDAudioProcessor(hd_config)
                self.hd_audio_processor.initialize()
            
            self.initialized = True
            logging.info("Rain Bluetooth processor fully initialized")
            
        except Exception as e:
            logging.error(f"Failed to initialize rain Bluetooth processor: {e}")
            raise
    
    def process_rain_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Process rain audio with Bluetooth enhancement
        
        Args:
            audio: Input rain audio tensor [batch_size, sequence_length] or [sequence_length]
            
        Returns:
            Enhanced rain audio tensor with smooth, light characteristics
        """
        if not self.initialized:
            raise RuntimeError("Processor not initialized. Call initialize() first.")
        
        # Ensure input is 2D
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Move to device
        audio = audio.to(self.device)
        
        # Analyze original rain characteristics
        original_analysis = self.rain_enhancer.analyze_rain_characteristics(audio)
        self.rain_metrics["original_smoothness"] = original_analysis["smoothness_score"]
        self.rain_metrics["original_lightness"] = original_analysis["lightness_score"]
        
        processed_audio = audio.clone()
        
        # Step 1: Apply rain sound enhancement (most important step)
        enhanced_rain = self.rain_enhancer.enhance_rain_audio(processed_audio, self.config.rain_type)
        
        # Step 2: Apply HD audio processing (rain-optimized)
        if self.hd_audio_processor:
            enhanced_rain = self.hd_audio_processor.process_audio_frame(enhanced_rain)
        
        # Step 3: Apply lag correction (smooth transmission)
        if self.lag_corrector and self.config.smooth_transmission:
            # Convert to bytes for lag correction
            audio_bytes = (enhanced_rain * 32767).short().cpu().numpy().tobytes()
            corrected_bytes = self.lag_corrector.correct_audio_lag(audio_bytes)
            
            # Convert back to tensor
            corrected_array = np.frombuffer(corrected_bytes, dtype=np.int16)
            enhanced_rain = torch.from_numpy(corrected_array.astype(np.float32) / 32767.0).to(self.device)
        
        # Step 4: Apply spectrum optimization (rain-aware)
        if self.spectrum_optimizer and self.config.rain_aware_optimization:
            # Convert to bytes for spectrum optimization
            audio_bytes = (enhanced_rain * 255).byte().cpu().numpy().tobytes()
            optimized_bytes = self.spectrum_optimizer.optimize_spectrum(audio_bytes)
            
            # Convert back to tensor
            optimized_array = np.frombuffer(optimized_bytes, dtype=np.uint8)
            enhanced_rain = torch.from_numpy(optimized_array.astype(np.float32) / 255.0).to(self.device)
        
        # Analyze enhanced rain characteristics
        enhanced_analysis = self.rain_enhancer.analyze_rain_characteristics(enhanced_rain)
        self.rain_metrics["enhanced_smoothness"] = enhanced_analysis["smoothness_score"]
        self.rain_metrics["enhanced_lightness"] = enhanced_analysis["lightness_score"]
        
        # Calculate texture preservation
        self.rain_metrics["texture_preservation"] = (
            enhanced_analysis["natural_rain_score"] - original_analysis["natural_rain_score"]
        )
        
        # Calculate Bluetooth quality
        self.rain_metrics["bluetooth_quality"] = enhanced_analysis["natural_rain_score"]
        
        # Return to original shape if input was 1D
        if audio.size(0) == 1:
            enhanced_rain = enhanced_rain.squeeze(0)
        
        return enhanced_rain.cpu()
    
    def batch_process_rain_audio(self, audio_list: List[torch.Tensor], 
                                 rain_types: List[str] = None) -> List[torch.Tensor]:
        """
        Batch process multiple rain audio samples
        
        Args:
            audio_list: List of input rain audio tensors
            rain_types: List of rain types for each audio
            
        Returns:
            List of enhanced rain audio tensors
        """
        if not self.initialized:
            raise RuntimeError("Processor not initialized. Call initialize() first.")
        
        if rain_types is None:
            rain_types = [self.config.rain_type] * len(audio_list)
        
        processed_audios = []
        
        for audio, rain_type in zip(audio_list, rain_types):
            processed_audio = self.process_rain_audio(audio)
            processed_audios.append(processed_audio)
        
        return processed_audios
    
    def get_rain_metrics(self) -> Dict[str, float]:
        """Get rain processing metrics"""
        return self.rain_metrics.copy()
    
    def get_processing_status(self) -> Dict[str, any]:
        """Get processing status"""
        status = {
            "initialized": self.initialized,
            "device": str(self.device),
            "sample_rate": self.sample_rate,
            "config": {
                "rain_type": self.config.rain_type,
                "smoothness_factor": self.config.smoothness_factor,
                "lightness_factor": self.config.lightness_factor,
                "enable_bluetooth_optimization": self.config.enable_bluetooth_optimization,
                "preserve_rain_texture": self.config.preserve_rain_texture,
                "rain_aware_optimization": self.config.rain_aware_optimization,
                "smooth_transmission": self.config.smooth_transmission,
                "enable_hd_audio": self.config.enable_hd_audio,
                "hd_audio_codec": self.config.hd_audio_codec
            },
            "rain_metrics": self.rain_metrics.copy(),
            "component_status": {}
        }
        
        # Get individual component status
        if self.rain_enhancer:
            status["component_status"]["rain_enhancer"] = self.rain_enhancer.get_enhancement_status()
        
        if self.lag_corrector:
            status["component_status"]["lag_corrector"] = self.lag_corrector.get_status()
        
        if self.spectrum_optimizer:
            status["component_status"]["spectrum_optimizer"] = self.spectrum_optimizer.get_status()
        
        if self.hd_audio_processor:
            status["component_status"]["hd_audio_processor"] = self.hd_audio_processor.get_status()
        
        return status
    
    def update_rain_type(self, rain_type: str):
        """Update rain type"""
        self.config.rain_type = rain_type
        
        # Update rain enhancer configuration
        if self.rain_enhancer:
            self.rain_enhancer.processor.config.rain_type = rain_type
        
        logging.info(f"Rain type updated to: {rain_type}")
    
    def update_config(self, new_config: RainBluetoothConfig):
        """Update configuration"""
        self.config = new_config
        
        # Reinitialize components with new config
        if self.initialized:
            self.initialize()
        
        logging.info("Rain Bluetooth processor configuration updated")
    
    def reset_metrics(self):
        """Reset rain metrics"""
        self.rain_metrics = {
            "original_smoothness": 0.0,
            "enhanced_smoothness": 0.0,
            "original_lightness": 0.0,
            "enhanced_lightness": 0.0,
            "texture_preservation": 0.0,
            "bluetooth_quality": 0.0
        }
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            if self.rain_enhancer:
                self.rain_enhancer.cleanup()
            
            if self.lag_corrector:
                self.lag_corrector.cleanup()
            
            if self.spectrum_optimizer:
                self.spectrum_optimizer.cleanup()
            
            if self.hd_audio_processor:
                self.hd_audio_processor.cleanup()
            
            torch.cuda.empty_cache()
            logging.info("Rain Bluetooth processor cleanup completed")
            
        except Exception as e:
            logging.error(f"Error during cleanup: {e}")


def create_rain_bluetooth_processor(config: Optional[RainBluetoothConfig] = None, 
                                   sample_rate: int = 22050) -> RainBluetoothProcessor:
    """
    Factory function to create rain Bluetooth processor
    
    Args:
        config: Rain Bluetooth configuration
        sample_rate: Audio sample rate
        
    Returns:
        RainBluetoothProcessor instance
    """
    if config is None:
        config = RainBluetoothConfig()
    
    processor = RainBluetoothProcessor(config, sample_rate)
    processor.initialize()
    
    return processor


def create_light_smooth_rain_processor(sample_rate: int = 22050) -> RainBluetoothProcessor:
    """
    Create processor optimized for light and smooth rain sounds
    
    Args:
        sample_rate: Audio sample rate
        
    Returns:
        Optimized RainBluetoothProcessor instance
    """
    config = RainBluetoothConfig(
        rain_type="light",
        smoothness_factor=0.95,  # Very smooth
        lightness_factor=0.9,   # Very light
        enable_bluetooth_optimization=True,
        enable_lag_correction=True,
        enable_spectrum_optimization=True,
        target_latency_ms=35.0,  # Higher latency for smoothness
        preserve_rain_texture=True,
        rain_aware_optimization=True,
        smooth_transmission=True,
        enable_hd_audio=True,
        hd_audio_codec="LDAC",  # Best codec for rain sounds
        hd_audio_quality="HD"
    )
    
    return create_rain_bluetooth_processor(config, sample_rate)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create rain processor
    processor = create_light_smooth_rain_processor()
    
    # Create sample harsh rain audio (plastic-like)
    sample_rate = 22050
    duration = 3.0
    t = torch.linspace(0, duration, int(sample_rate * duration))
    
    # Create harsh rain sound (plastic-like)
    harsh_rain = torch.zeros_like(t)
    
    # Add high-frequency components (harsh)
    for freq in [8000, 10000, 12000, 15000]:
        harsh_rain += 0.3 * torch.sin(2 * torch.pi * freq * t)
    
    # Add some mid-frequency components
    for freq in [2000, 3000, 4000]:
        harsh_rain += 0.2 * torch.sin(2 * torch.pi * freq * t)
    
    # Add noise for texture
    noise = torch.randn_like(t) * 0.1
    harsh_rain += noise
    
    # Process rain audio with Bluetooth enhancement
    enhanced_rain = processor.process_rain_audio(harsh_rain.unsqueeze(0))
    
    print(f"Original rain shape: {harsh_rain.shape}")
    print(f"Enhanced rain shape: {enhanced_rain.shape}")
    
    # Get rain metrics
    metrics = processor.get_rain_metrics()
    print(f"Rain processing metrics: {metrics}")
    
    # Get processing status
    status = processor.get_processing_status()
    print(f"Processing status: {status}")
    
    # Cleanup
    processor.cleanup()
    
    print("Rain Bluetooth processor example completed")
