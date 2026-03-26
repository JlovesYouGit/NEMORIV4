# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Bluetooth Integration for Directional Audio System
Integrates HD audio Bluetooth processing with 5.2 optimization and directional audio
"""

import torch
import numpy as np
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from nemo.utils import logging

from nemo2riva.directional_audio_3d import DirectionalAudioProcessor, DirectionalController, DirectionalConfig
from nemo2riva.hd_audio_bluetooth.hd_audio_formats import HDAudioProcessor, HDAudioConfig
from nemo2riva.bluetooth_5_2_optimization.bluetooth_lag_correction import BluetoothLagCorrector, BluetoothLagConfig
from nemo2riva.bluetooth_5_2_optimization.spectrum_connectivity_optimizer import SpectrumOptimizer, SpectrumConfig
from nemo2riva.metallic_sound_enhancement.metallic_preservation_processor import MetallicSoundEnhancer, MetallicPreservationConfig
from nemo2riva.metallic_sound_enhancement.enhanced_bluetooth_processor import EnhancedBluetoothProcessor, EnhancedBluetoothConfig
from nemo2riva.rain_sound_enhancement.rain_sound_processor import RainSoundEnhancer, RainSoundConfig
from nemo2riva.rain_sound_enhancement.rain_bluetooth_integration import RainBluetoothProcessor, RainBluetoothConfig


@dataclass
class BluetoothDirectionalConfig:
    """Configuration for integrated Bluetooth directional audio system"""
    # Directional audio parameters
    sample_rate: int = 48000
    channels: int = 2
    max_azimuth_degrees: float = 40.0
    avoidance_angle_degrees: float = 20.0
    enable_hrtf: bool = True
    
    # HD audio parameters
    hd_audio_codec: str = "LDAC"  # SBC, AAC, LDAC, aptX, aptX_HD, LC3, Opus
    hd_audio_quality: str = "HD"  # STANDARD, GOOD, HIGH, HD, ULTRA_HD
    enable_hd_processing: bool = True
    
    # Bluetooth 5.2 parameters
    enable_bluetooth_5_2: bool = True
    enable_lag_correction: bool = True
    enable_spectrum_optimization: bool = True
    target_latency_ms: float = 25.0
    enable_frequency_hopping: bool = True
    
    # Windows driver integration
    enable_windows_driver: bool = True
    driver_interface: str = "HD_AUDIO_BLUETOOTH"
    
    # Metallic sound preservation
    enable_metallic_preservation: bool = True
    metallic_preservation_strength: float = 0.8
    preserve_high_frequencies: bool = True
    high_freq_threshold: float = 4000.0
    preserve_audio_quality: bool = True
    
    # Rain sound enhancement
    enable_rain_enhancement: bool = True
    rain_type: str = "light"  # light, moderate, heavy, storm
    rain_smoothness_factor: float = 0.9
    rain_lightness_factor: float = 0.8
    preserve_rain_texture: bool = True


class HDAudioBluetoothProcessor:
    """HD Audio Bluetooth processor for Windows LHD connectivity"""
    
    def __init__(self, config: HDAudioConfig):
        self.config = config
        self.processor = None
        self.initialized = False
        
        try:
            # Initialize HD audio processor
            self.processor = HDAudioProcessor(config)
            self.initialized = True
            logging.info(f"HD Audio Bluetooth processor initialized with codec: {config.codec}")
        except Exception as e:
            logging.error(f"Failed to initialize HD Audio Bluetooth processor: {e}")
    
    def process_audio_frame(self, audio_data: torch.Tensor) -> torch.Tensor:
        """Process audio frame with HD audio Bluetooth encoding"""
        if not self.initialized or self.processor is None:
            return audio_data
        
        try:
            # Convert tensor to numpy for processing
            audio_np = audio_data.cpu().numpy()
            
            # Process with HD audio codec
            processed_audio = self.processor.process_frame(audio_np)
            
            # Convert back to tensor
            return torch.from_numpy(processed_audio).to(audio_data.device)
        except Exception as e:
            logging.error(f"HD Audio processing failed: {e}")
            return audio_data
    
    def get_status(self) -> Dict[str, Any]:
        """Get HD audio processor status"""
        if not self.initialized or self.processor is None:
            return {"initialized": False}
        
        return {
            "initialized": True,
            "codec": self.config.codec,
            "sample_rate": self.config.sample_rate,
            "channels": self.config.channels,
            "bitrate": self.config.bitrate,
            "hd_enabled": self.config.enable_hd
        }


class BluetoothLagCorrector:
    """Bluetooth 5.2 lag and drop distortion correction"""
    
    def __init__(self, config: BluetoothLagConfig):
        self.config = config
        self.corrector = None
        self.initialized = False
        
        try:
            # Initialize lag corrector
            self.corrector = BluetoothLagCorrector(config)
            self.initialized = True
            logging.info(f"Bluetooth lag corrector initialized with target latency: {config.target_latency_ms}ms")
        except Exception as e:
            logging.error(f"Failed to initialize Bluetooth lag corrector: {e}")
    
    def correct_audio_lag(self, audio_data: torch.Tensor) -> torch.Tensor:
        """Apply lag correction to audio data"""
        if not self.initialized or self.corrector is None:
            return audio_data
        
        try:
            # Convert tensor to bytes for processing
            audio_bytes = (audio_data * 32767).short().cpu().numpy().tobytes()
            
            # Apply lag correction
            corrected_bytes = self.corrector.process_packet(audio_bytes)
            
            # Convert back to tensor
            corrected_array = np.frombuffer(corrected_bytes, dtype=np.int16)
            corrected_tensor = torch.from_numpy(corrected_array.astype(np.float32) / 32767.0)
            
            return corrected_tensor.to(audio_data.device)
        except Exception as e:
            logging.error(f"Lag correction failed: {e}")
            return audio_data
    
    def get_status(self) -> Dict[str, Any]:
        """Get lag corrector status"""
        if not self.initialized or self.corrector is None:
            return {"initialized": False}
        
        return {
            "initialized": True,
            "target_latency_ms": self.config.target_latency_ms,
            "packet_loss_rate": self.corrector.get_packet_loss_rate(),
            "current_latency": self.corrector.get_current_latency(),
            "jitter_level": self.corrector.get_jitter_level()
        }


class SpectrumOptimizer:
    """Bluetooth 5.2 spectrum connectivity optimization"""
    
    def __init__(self, config: SpectrumConfig):
        self.config = config
        self.optimizer = None
        self.initialized = False
        
        try:
            # Initialize spectrum optimizer
            self.optimizer = SpectrumOptimizer(config)
            self.initialized = True
            logging.info(f"Spectrum optimizer initialized with center frequency: {config.center_frequency}MHz")
        except Exception as e:
            logging.error(f"Failed to initialize spectrum optimizer: {e}")
    
    def optimize_spectrum(self, audio_data: torch.Tensor) -> torch.Tensor:
        """Apply spectrum optimization to audio data"""
        if not self.initialized or self.optimizer is None:
            return audio_data
        
        try:
            # Convert tensor to bytes for processing
            audio_bytes = (audio_data * 255).byte().cpu().numpy().tobytes()
            
            # Apply spectrum optimization
            optimized_bytes = self.optimizer.process_audio(audio_bytes)
            
            # Convert back to tensor
            optimized_array = np.frombuffer(optimized_bytes, dtype=np.uint8)
            optimized_tensor = torch.from_numpy(optimized_array.astype(np.float32) / 255.0)
            
            return optimized_tensor.to(audio_data.device)
        except Exception as e:
            logging.error(f"Spectrum optimization failed: {e}")
            return audio_data
    
    def get_status(self) -> Dict[str, Any]:
        """Get spectrum optimizer status"""
        if not self.initialized or self.optimizer is None:
            return {"initialized": False}
        
        return {
            "initialized": True,
            "current_frequency": self.optimizer.get_current_frequency(),
            "signal_quality": self.optimizer.get_signal_quality(),
            "interference_level": self.optimizer.get_interference_level(),
            "power_level": self.optimizer.get_power_level(),
            "hop_sequence_progress": self.optimizer.get_hop_progress()
        }


class BluetoothDirectionalIntegrator:
    """Integrated Bluetooth directional audio system"""
    
    def __init__(self, config: BluetoothDirectionalConfig):
        self.config = config
        
        # Initialize directional audio processor
        self.directional_processor = DirectionalAudioProcessor(
            DirectionalConfig(
                sample_rate=config.sample_rate,
                channels=config.channels,
                max_azimuth_degrees=config.max_azimuth_degrees,
                avoidance_angle_degrees=config.avoidance_angle_degrees,
                enable_hrtf=config.enable_hrtf
            )
        )
        
        # Initialize HD audio Bluetooth processor
        hd_config = HDAudioConfig(
            codec=config.hd_audio_codec,
            sample_rate=config.sample_rate,
            channels=config.channels,
            enable_hd=config.enable_hd_processing,
            enable_5_2=config.enable_bluetooth_5_2
        )
        self.hd_processor = HDAudioBluetoothProcessor(hd_config)
        
        # Initialize Bluetooth 5.2 lag corrector
        if config.enable_lag_correction:
            lag_config = BluetoothLagConfig(
                target_latency_ms=config.target_latency_ms,
                enable_prediction=True,
                enable_adaptive=True,
                enable_distortion_correction=True,
                max_correction_factor=1.5,  # Less aggressive for metallic preservation
                correction_threshold=3.0  # Lower threshold for better quality
            )
            self.lag_corrector = BluetoothLagCorrector(lag_config)
        else:
            self.lag_corrector = None
        
        # Initialize spectrum optimizer
        if config.enable_spectrum_optimization:
            spectrum_config = SpectrumConfig(
                center_frequency=2441,
                bandwidth=4,
                power_level=5,
                enable_adaptive=True,
                enable_interference_detection=True,
                enable_frequency_hopping=config.enable_frequency_hopping
            )
            self.spectrum_optimizer = SpectrumOptimizer(spectrum_config)
        else:
            self.spectrum_optimizer = None
        
        # Initialize metallic sound enhancer
        if config.enable_metallic_preservation:
            metallic_config = MetallicPreservationConfig(
                preserve_high_freq=config.preserve_high_frequencies,
                high_freq_threshold=config.high_freq_threshold,
                freq_preservation_strength=config.metallic_preservation_strength,
                metallic_boost_db=4.0,  # Moderate boost for metallic sounds
                low_freq_attenuation_db=-0.5,  # Slight low freq attenuation
                enable_spectral_shaping=True,
                enable_adaptive_preservation=True
            )
            self.metallic_enhancer = MetallicSoundEnhancer(metallic_config)
            self.metallic_enhancer.initialize()
        else:
            self.metallic_enhancer = None
        
        # Initialize rain sound enhancer
        if config.enable_rain_enhancement:
            rain_config = RainSoundConfig(
                rain_type=config.rain_type,
                smoothness_factor=config.rain_smoothness_factor,
                lightness_factor=config.rain_lightness_factor,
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
            self.rain_enhancer = RainSoundEnhancer(rain_config, config.sample_rate)
            self.rain_enhancer.initialize()
        else:
            self.rain_enhancer = None
        
        logging.info("Bluetooth directional audio integrator initialized successfully")
    
    def process_audio(self, audio: torch.Tensor, x_position: float = 0.0, 
                     y_position: float = 0.0, avoid_center: bool = True, 
                     audio_type: str = "general") -> torch.Tensor:
        """
        Process audio through complete Bluetooth directional pipeline with specialized enhancement
        
        Args:
            audio: Input audio tensor
            x_position: X position for directional audio
            y_position: Y position for directional audio
            avoid_center: Whether to apply center avoidance logic
            audio_type: Type of audio (general, metallic, rain)
            
        Returns:
            Processed audio tensor with specialized enhancement
        """
        try:
            # Step 0: Apply specialized enhancement based on audio type
            if audio_type == "metallic" and self.metallic_enhancer and self.config.enable_metallic_preservation:
                audio = self.metallic_enhancer.enhance_metallic_sounds(audio)
            elif audio_type == "rain" and self.rain_enhancer and self.config.enable_rain_enhancement:
                audio = self.rain_enhancer.enhance_rain_audio(audio, self.config.rain_type)
            
            # Step 1: Apply HD audio Bluetooth processing
            if self.hd_processor.initialized:
                audio = self.hd_processor.process_audio_frame(audio)
            
            # Step 2: Apply Bluetooth 5.2 lag correction (less aggressive)
            if self.lag_corrector and self.lag_corrector.initialized:
                audio = self.lag_corrector.correct_audio_lag(audio)
            
            # Step 3: Apply spectrum optimization (with preservation awareness)
            if self.spectrum_optimizer and self.spectrum_optimizer.initialized:
                audio = self.spectrum_optimizer.optimize_spectrum(audio)
            
            # Step 4: Apply directional audio processing
            audio = self.directional_processor.forward(audio, x_position, y_position, avoid_center)
            
            return audio
            
        except Exception as e:
            logging.error(f"Bluetooth directional processing failed: {e}")
            return audio
    
    def get_integrated_status(self) -> Dict[str, Any]:
        """Get status of all integrated components"""
        status = {
            "directional_audio": {
                "initialized": True,
                "sample_rate": self.config.sample_rate,
                "channels": self.config.channels,
                "max_azimuth": self.config.max_azimuth_degrees,
                "avoidance_angle": self.config.avoidance_angle_degrees
            },
            "hd_audio_bluetooth": self.hd_processor.get_status(),
            "lag_correction": self.lag_corrector.get_status() if self.lag_corrector else {"enabled": False},
            "spectrum_optimization": self.spectrum_optimizer.get_status() if self.spectrum_optimizer else {"enabled": False},
            "bluetooth_5_2_enabled": self.config.enable_bluetooth_5_2,
            "windows_driver_enabled": self.config.enable_windows_driver
        }
        
        return status
    
    def update_position(self, x: float, y: float, avoid_center: Optional[bool] = None) -> Dict[str, Any]:
        """Update audio position and get configuration"""
        if avoid_center is None:
            avoid_center = True
        
        config = self.directional_processor.controller.set_position(x, y, avoid_center)
        return config
    
    def optimize_for_hd_audio(self):
        """Optimize settings for HD audio over Bluetooth"""
        # Update lag correction for HD audio
        if self.lag_corrector and self.lag_corrector.initialized:
            hd_lag_config = BluetoothLagConfig(
                target_latency_ms=20.0,  # Lower latency for HD audio
                jitter_buffer_size=8192,  # Larger buffer for HD audio
                correction_interval_ms=50,  # More frequent corrections
                enable_prediction=True,
                enable_adaptive=True,
                enable_distortion_correction=True
            )
            self.lag_corrector.corrector.update_config(hd_lag_config)
        
        # Update spectrum optimizer for HD audio
        if self.spectrum_optimizer and self.spectrum_optimizer.initialized:
            hd_spectrum_config = SpectrumConfig(
                center_frequency=2441,
                bandwidth=4,  # Wider bandwidth for HD audio
                power_level=10,  # Higher power for HD audio
                optimization_interval_ms=50,  # More frequent optimization
                enable_adaptive=True,
                enable_interference_detection=True,
                enable_frequency_hopping=True
            )
            self.spectrum_optimizer.optimizer.update_config(hd_spectrum_config)
        
        logging.info("Optimized settings for HD audio over Bluetooth")
    
    def optimize_for_bluetooth_5_2(self):
        """Optimize settings specifically for Bluetooth 5.2"""
        # Update lag correction for 5.2
        if self.lag_corrector and self.lag_corrector.initialized:
            bt52_lag_config = BluetoothLagConfig(
                target_latency_ms=15.0,  # Very low latency for 5.2
                jitter_buffer_size=4096,
                correction_interval_ms=25,  # Very frequent corrections
                enable_prediction=True,
                enable_adaptive=True,
                enable_distortion_correction=True
            )
            self.lag_corrector.corrector.update_config(bt52_lag_config)
        
        # Update spectrum optimizer for 5.2
        if self.spectrum_optimizer and self.spectrum_optimizer.initialized:
            bt52_spectrum_config = SpectrumConfig(
                center_frequency=2441,
                bandwidth=4,  # 5.2 supports wider bandwidth
                power_level=5,  # Moderate power for 5.2
                optimization_interval_ms=75,  # Optimized interval for 5.2
                enable_adaptive=True,
                enable_interference_detection=True,
                enable_frequency_hopping=True  # Essential for 5.2
            )
            self.spectrum_optimizer.optimizer.update_config(bt52_spectrum_config)
        
        logging.info("Optimized settings for Bluetooth 5.2")


def create_bluetooth_directional_processor(config: Optional[BluetoothDirectionalConfig] = None) -> BluetoothDirectionalIntegrator:
    """Factory function to create integrated Bluetooth directional processor"""
    if config is None:
        config = BluetoothDirectionalConfig()
    
    return BluetoothDirectionalIntegrator(config)


def create_hd_audio_bluetooth_processor() -> BluetoothDirectionalIntegrator:
    """Create processor optimized for HD audio over Bluetooth"""
    config = BluetoothDirectionalConfig(
        sample_rate=96000,  # Higher sample rate for HD audio
        channels=2,
        hd_audio_codec="LDAC",  # Best codec for HD audio
        hd_audio_quality="ULTRA_HD",
        enable_hd_processing=True,
        enable_bluetooth_5_2=True,
        enable_lag_correction=True,
        enable_spectrum_optimization=True,
        target_latency_ms=20.0,  # Low latency for HD audio
        enable_frequency_hopping=True
    )
    
    processor = BluetoothDirectionalIntegrator(config)
    processor.optimize_for_hd_audio()
    
    return processor


def create_bluetooth_5_2_processor() -> BluetoothDirectionalIntegrator:
    """Create processor optimized for Bluetooth 5.2"""
    config = BluetoothDirectionalConfig(
        sample_rate=48000,
        channels=2,
        hd_audio_codec="LC3",  # LC3 is optimized for Bluetooth 5.2
        hd_audio_quality="HIGH",
        enable_hd_processing=False,  # Focus on 5.2 features
        enable_bluetooth_5_2=True,
        enable_lag_correction=True,
        enable_spectrum_optimization=True,
        target_latency_ms=15.0,  # Very low latency for 5.2
        enable_frequency_hopping=True
    )
    
    processor = BluetoothDirectionalIntegrator(config)
    processor.optimize_for_bluetooth_5_2()
    
    return processor


# Windows driver integration functions
def initialize_windows_driver_interface(config: BluetoothDirectionalConfig) -> bool:
    """Initialize Windows HD Audio Bluetooth driver interface"""
    if not config.enable_windows_driver:
        return False
    
    try:
        # Here you would initialize the Windows driver interface
        # This would involve loading the driver and establishing communication
        logging.info(f"Initializing Windows driver interface: {config.driver_interface}")
        
        # Simulate driver initialization
        # In a real implementation, this would use the Windows driver APIs
        return True
    except Exception as e:
        logging.error(f"Failed to initialize Windows driver interface: {e}")
        return False


def send_position_to_windows_driver(x: float, y: float, avoid_center: bool) -> bool:
    """Send position data to Windows driver"""
    try:
        # Here you would send the position data to the Windows driver
        # This would use IOCTLs or other driver communication methods
        logging.debug(f"Sending position to Windows driver: X={x}, Y={y}, AvoidCenter={avoid_center}")
        
        # Simulate driver communication
        # In a real implementation, this would use the actual driver interface
        return True
    except Exception as e:
        logging.error(f"Failed to send position to Windows driver: {e}")
        return False


if __name__ == "__main__":
    # Test the integrated system
    logging.basicConfig(level=logging.INFO)
    
    # Create HD audio Bluetooth processor
    processor = create_hd_audio_bluetooth_processor()
    
    # Test audio processing
    test_audio = torch.randn(1, 2, 1024)  # Batch=1, Channels=2, Samples=1024
    
    # Process with different positions
    positions = [
        (0.0, 0.0),   # Center
        (1.0, 0.0),   # Right
        (-1.0, 0.0),  # Left
        (0.5, 0.5),   # Upper-right with avoidance
        (0.5, -0.5),  # Lower-right with avoidance
    ]
    
    for x, y in positions:
        processed_audio = processor.process_audio(test_audio, x, y)
        print(f"Position ({x}, {y}): Output shape={processed_audio.shape}")
    
    # Get status
    status = processor.get_integrated_status()
    print(f"System status: {status}")
