# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Enhanced Bluetooth Processor with Metallic Sound Preservation
Integrates metallic sound preservation into Bluetooth processing pipeline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import logging

from nemo2riva.metallic_sound_enhancement.metallic_preservation_processor import (
    MetallicSoundEnhancer, MetallicPreservationConfig, create_high_fidelity_metallic_enhancer
)
from nemo2riva.bluetooth_5_2_optimization.bluetooth_lag_correction import BluetoothLagCorrector, BluetoothLagConfig
from nemo2riva.bluetooth_5_2_optimization.spectrum_connectivity_optimizer import SpectrumOptimizer, SpectrumConfig
from nemo2riva.hd_audio_bluetooth.hd_audio_formats import HDAudioProcessor, HDAudioConfig


@dataclass
class EnhancedBluetoothConfig:
    """Configuration for enhanced Bluetooth processing with metallic preservation"""
    
    # Metallic preservation settings
    enable_metallic_preservation: bool = True
    metallic_preservation_strength: float = 0.8
    preserve_high_frequencies: bool = True
    high_freq_threshold: float = 4000.0
    
    # Bluetooth optimization settings
    enable_lag_correction: bool = True
    enable_spectrum_optimization: bool = True
    target_latency_ms: float = 20.0
    
    # HD audio settings
    enable_hd_audio: bool = True
    hd_audio_codec: str = "LDAC"
    hd_audio_quality: str = "HD"
    
    # Quality preservation settings
    preserve_audio_quality: bool = True
    quality_preservation_threshold: float = 0.7
    adaptive_quality_control: bool = True
    
    # Processing balance
    distortion_reduction_weight: float = 0.6
    quality_preservation_weight: float = 0.4


class EnhancedBluetoothProcessor:
    """
    Enhanced Bluetooth processor with metallic sound preservation
    """
    
    def __init__(self, config: EnhancedBluetoothConfig):
        self.config = config
        
        # Initialize components
        self.metallic_enhancer = None
        self.lag_corrector = None
        self.spectrum_optimizer = None
        self.hd_audio_processor = None
        
        # Processing state
        self.initialized = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Quality monitoring
        self.quality_metrics = {
            "original_quality": 0.0,
            "processed_quality": 0.0,
            "metallic_preservation": 0.0,
            "distortion_reduction": 0.0
        }
        
        logging.info(f"Enhanced Bluetooth processor initialized on device: {self.device}")
    
    def initialize(self):
        """Initialize all processing components"""
        try:
            # Initialize metallic sound enhancer
            if self.config.enable_metallic_preservation:
                metallic_config = MetallicPreservationConfig(
                    preserve_high_freq=self.config.preserve_high_frequencies,
                    high_freq_threshold=self.config.high_freq_threshold,
                    freq_preservation_strength=self.config.metallic_preservation_strength,
                    metallic_boost_db=4.0,  # Moderate boost
                    low_freq_attenuation_db=-0.5,  # Slight low freq attenuation
                    enable_spectral_shaping=True,
                    enable_adaptive_preservation=True
                )
                self.metallic_enhancer = MetallicSoundEnhancer(metallic_config)
                self.metallic_enhancer.initialize()
            
            # Initialize lag corrector
            if self.config.enable_lag_correction:
                lag_config = BluetoothLagConfig(
                    target_latency_ms=self.config.target_latency_ms,
                    jitter_buffer_size=4096,
                    correction_interval_ms=50,
                    enable_prediction=True,
                    enable_adaptive=True,
                    enable_distortion_correction=True,
                    max_correction_factor=1.5,  # Less aggressive to preserve quality
                    correction_threshold=3.0  # Lower threshold for better quality
                )
                self.lag_corrector = BluetoothLagCorrector(lag_config)
                self.lag_corrector.initialize()
            
            # Initialize spectrum optimizer
            if self.config.enable_spectrum_optimization:
                spectrum_config = SpectrumConfig(
                    center_frequency=2441,
                    bandwidth=4,
                    power_level=5,
                    optimization_interval_ms=75,
                    enable_adaptive=True,
                    enable_interference_detection=True,
                    enable_frequency_hopping=True,
                    # Adjust for metallic preservation
                    interference_threshold=0.25,  # Lower threshold
                    signal_quality_threshold=0.65  # Lower threshold for more aggressive optimization
                )
                self.spectrum_optimizer = SpectrumOptimizer(spectrum_config)
                self.spectrum_optimizer.initialize()
            
            # Initialize HD audio processor
            if self.config.enable_hd_audio:
                hd_config = HDAudioConfig(
                    codec=self.config.hd_audio_codec,
                    sample_rate=48000,
                    channels=2,
                    bitrate=660000 if self.config.hd_audio_codec == "LDAC" else 352000,
                    enable_hd=True,
                    enable_5_2=True,
                    enable_le_audio=True
                )
                self.hd_audio_processor = HDAudioProcessor(hd_config)
                self.hd_audio_processor.initialize()
            
            self.initialized = True
            logging.info("Enhanced Bluetooth processor fully initialized")
            
        except Exception as e:
            logging.error(f"Failed to initialize enhanced Bluetooth processor: {e}")
            raise
    
    def process_audio_with_metallic_preservation(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Process audio with enhanced Bluetooth processing and metallic preservation
        
        Args:
            audio: Input audio tensor [batch_size, sequence_length] or [sequence_length]
            
        Returns:
            Processed audio tensor with metallic characteristics preserved
        """
        if not self.initialized:
            raise RuntimeError("Processor not initialized. Call initialize() first.")
        
        # Ensure input is 2D
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Move to device
        audio = audio.to(self.device)
        
        # Analyze original quality
        original_quality = self._analyze_audio_quality(audio)
        self.quality_metrics["original_quality"] = original_quality
        
        processed_audio = audio.clone()
        
        # Step 1: Apply metallic sound preservation
        if self.metallic_enhancer:
            processed_audio = self.metallic_enhancer.enhance_metallic_sounds(processed_audio)
            metallic_analysis = self.metallic_enhancer.analyze_metallic_content(processed_audio)
            self.quality_metrics["metallic_preservation"] = metallic_analysis["overall_metallic_score"]
        
        # Step 2: Apply HD audio processing
        if self.hd_audio_processor:
            processed_audio = self.hd_audio_processor.process_audio_frame(processed_audio)
        
        # Step 3: Apply lag correction with quality preservation
        if self.lag_corrector:
            # Convert to bytes for lag correction
            audio_bytes = (processed_audio * 32767).short().cpu().numpy().tobytes()
            corrected_bytes = self.lag_corrector.correct_audio_lag(audio_bytes)
            
            # Convert back to tensor
            corrected_array = np.frombuffer(corrected_bytes, dtype=np.int16)
            processed_audio = torch.from_numpy(corrected_array.astype(np.float32) / 32767.0).to(self.device)
        
        # Step 4: Apply spectrum optimization with metallic preservation
        if self.spectrum_optimizer:
            # Convert to bytes for spectrum optimization
            audio_bytes = (processed_audio * 255).byte().cpu().numpy().tobytes()
            optimized_bytes = self.spectrum_optimizer.optimize_spectrum(audio_bytes)
            
            # Convert back to tensor
            optimized_array = np.frombuffer(optimized_bytes, dtype=np.uint8)
            processed_audio = torch.from_numpy(optimized_array.astype(np.float32) / 255.0).to(self.device)
        
        # Step 5: Apply quality preservation balancing
        if self.config.preserve_audio_quality:
            processed_audio = self._apply_quality_balancing(processed_audio, audio)
        
        # Analyze processed quality
        processed_quality = self._analyze_audio_quality(processed_audio)
        self.quality_metrics["processed_quality"] = processed_quality
        self.quality_metrics["distortion_reduction"] = original_quality - processed_quality
        
        # Return to original shape if input was 1D
        if audio.size(0) == 1:
            processed_audio = processed_audio.squeeze(0)
        
        return processed_audio.cpu()
    
    def _analyze_audio_quality(self, audio: torch.Tensor) -> float:
        """
        Analyze audio quality
        
        Args:
            audio: Input audio tensor
            
        Returns:
            Quality score (0-1, higher is better)
        """
        # Simple quality analysis based on multiple metrics
        
        # 1. Signal-to-noise ratio estimation
        signal_power = torch.mean(audio ** 2)
        noise_power = torch.var(audio - torch.mean(audio))
        snr = signal_power / (noise_power + 1e-8)
        snr_score = torch.tanh(snr / 10.0)  # Normalize to 0-1
        
        # 2. Dynamic range
        dynamic_range = torch.max(audio) - torch.min(audio)
        dynamic_score = torch.tanh(dynamic_range / 2.0)  # Normalize to 0-1
        
        # 3. High-frequency content (for metallic sounds)
        if audio.shape[-1] > 1024:
            # Simple high-pass filter
            diff_signal = torch.diff(audio, n=2)
            hf_content = torch.mean(torch.abs(diff_signal))
            hf_score = torch.tanh(hf_content * 10)  # Normalize to 0-1
        else:
            hf_score = torch.tensor(0.5)
        
        # Combine scores
        quality_score = (snr_score * 0.4 + dynamic_score * 0.3 + hf_score * 0.3).item()
        
        return max(0.0, min(1.0, quality_score))
    
    def _apply_quality_balancing(self, processed_audio: torch.Tensor, original_audio: torch.Tensor) -> torch.Tensor:
        """
        Apply quality balancing between distortion reduction and quality preservation
        
        Args:
            processed_audio: Processed audio
            original_audio: Original audio
            
        Returns:
            Balanced audio
        """
        # Calculate quality preservation factor
        quality_diff = self.quality_metrics["original_quality"] - self.quality_metrics["processed_quality"]
        
        if quality_diff > self.config.quality_preservation_threshold:
            # Too much quality loss, blend more with original
            blend_factor = self.config.quality_preservation_weight
        else:
            # Acceptable quality, use more processed audio
            blend_factor = 1.0 - self.config.distortion_reduction_weight
        
        # Blend processed and original audio
        balanced_audio = blend_factor * processed_audio + (1.0 - blend_factor) * original_audio
        
        return balanced_audio
    
    def batch_process_audio(self, audio_list: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Batch process multiple audio samples
        
        Args:
            audio_list: List of input audio tensors
            
        Returns:
            List of processed audio tensors
        """
        if not self.initialized:
            raise RuntimeError("Processor not initialized. Call initialize() first.")
        
        processed_audios = []
        
        for audio in audio_list:
            processed_audio = self.process_audio_with_metallic_preservation(audio)
            processed_audios.append(processed_audio)
        
        return processed_audios
    
    def get_processing_status(self) -> Dict[str, any]:
        """Get processing status and metrics"""
        status = {
            "initialized": self.initialized,
            "device": str(self.device),
            "config": {
                "enable_metallic_preservation": self.config.enable_metallic_preservation,
                "metallic_preservation_strength": self.config.metallic_preservation_strength,
                "preserve_high_frequencies": self.config.preserve_high_frequencies,
                "enable_lag_correction": self.config.enable_lag_correction,
                "enable_spectrum_optimization": self.config.enable_spectrum_optimization,
                "enable_hd_audio": self.config.enable_hd_audio,
                "preserve_audio_quality": self.config.preserve_audio_quality
            },
            "quality_metrics": self.quality_metrics.copy(),
            "component_status": {}
        }
        
        # Get individual component status
        if self.metallic_enhancer:
            status["component_status"]["metallic_enhancer"] = self.metallic_enhancer.get_enhancement_status()
        
        if self.lag_corrector:
            status["component_status"]["lag_corrector"] = self.lag_corrector.get_status()
        
        if self.spectrum_optimizer:
            status["component_status"]["spectrum_optimizer"] = self.spectrum_optimizer.get_status()
        
        if self.hd_audio_processor:
            status["component_status"]["hd_audio_processor"] = self.hd_audio_processor.get_status()
        
        return status
    
    def update_config(self, new_config: EnhancedBluetoothConfig):
        """Update configuration"""
        self.config = new_config
        
        # Reinitialize components with new config
        if self.initialized:
            self.initialize()
        
        logging.info("Enhanced Bluetooth processor configuration updated")
    
    def reset_quality_metrics(self):
        """Reset quality metrics"""
        self.quality_metrics = {
            "original_quality": 0.0,
            "processed_quality": 0.0,
            "metallic_preservation": 0.0,
            "distortion_reduction": 0.0
        }
    
    def cleanup(self):
        """Cleanup resources"""
        try:
            if self.metallic_enhancer:
                self.metallic_enhancer.cleanup()
            
            if self.lag_corrector:
                self.lag_corrector.cleanup()
            
            if self.spectrum_optimizer:
                self.spectrum_optimizer.cleanup()
            
            if self.hd_audio_processor:
                self.hd_audio_processor.cleanup()
            
            torch.cuda.empty_cache()
            logging.info("Enhanced Bluetooth processor cleanup completed")
            
        except Exception as e:
            logging.error(f"Error during cleanup: {e}")


def create_enhanced_bluetooth_processor(config: Optional[EnhancedBluetoothConfig] = None) -> EnhancedBluetoothProcessor:
    """
    Factory function to create enhanced Bluetooth processor
    
    Args:
        config: Enhanced Bluetooth configuration
        
    Returns:
        EnhancedBluetoothProcessor instance
    """
    if config is None:
        config = EnhancedBluetoothConfig()
    
    processor = EnhancedBluetoothProcessor(config)
    processor.initialize()
    
    return processor


def create_metallic_preserving_bluetooth_processor() -> EnhancedBluetoothProcessor:
    """
    Create Bluetooth processor optimized for metallic sound preservation
    
    Returns:
        Optimized EnhancedBluetoothProcessor instance
    """
    config = EnhancedBluetoothConfig(
        enable_metallic_preservation=True,
        metallic_preservation_strength=0.9,  # Strong preservation
        preserve_high_frequencies=True,
        high_freq_threshold=3000.0,  # Lower threshold for more preservation
        
        enable_lag_correction=True,
        enable_spectrum_optimization=True,
        target_latency_ms=25.0,  # Slightly higher latency for better quality
        
        enable_hd_audio=True,
        hd_audio_codec="LDAC",  # Best codec for metallic sounds
        hd_audio_quality="HD",
        
        preserve_audio_quality=True,
        quality_preservation_threshold=0.6,  # Lower threshold for more preservation
        adaptive_quality_control=True,
        
        distortion_reduction_weight=0.5,  # Less aggressive distortion reduction
        quality_preservation_weight=0.5   # More quality preservation
    )
    
    return create_enhanced_bluetooth_processor(config)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create enhanced processor
    processor = create_enhanced_bluetooth_processor()
    
    # Create sample metallic audio
    sample_rate = 22050
    duration = 2.0
    t = torch.linspace(0, duration, int(sample_rate * duration))
    
    # Create metallic sound with high-frequency content
    fundamental = 1000.0  # Hz
    metallic_audio = torch.sin(2 * torch.pi * fundamental * t)
    
    # Add harmonics for metallic character
    for harmonic in [2, 3, 4, 5, 6, 7, 8]:
        metallic_audio += 0.2 / harmonic * torch.sin(2 * torch.pi * fundamental * harmonic * t)
    
    # Add high-frequency metallic content
    metallic_audio += 0.15 * torch.sin(2 * torch.pi * 5000 * t)
    metallic_audio += 0.1 * torch.sin(2 * torch.pi * 8000 * t)
    metallic_audio += 0.05 * torch.sin(2 * torch.pi * 12000 * t)
    
    # Process with enhanced metallic preservation
    processed_audio = processor.process_audio_with_metallic_preservation(metallic_audio.unsqueeze(0))
    
    print(f"Original audio shape: {metallic_audio.shape}")
    print(f"Processed audio shape: {processed_audio.shape}")
    
    # Get processing status
    status = processor.get_processing_status()
    print(f"Quality metrics: {status['quality_metrics']}")
    
    # Cleanup
    processor.cleanup()
    
    print("Enhanced Bluetooth processor example completed")
