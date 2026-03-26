# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Rain Sound Enhancement Processor
Specialized processing to make rain sounds more light, smooth, and natural
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import math
from nemo.utils import logging


@dataclass
class RainSoundConfig:
    """Configuration for rain sound enhancement"""
    # Rain characteristics
    rain_type: str = "light"  # light, moderate, heavy, storm
    smoothness_factor: float = 0.8
    lightness_factor: float = 0.7
    
    # Frequency shaping
    high_freq_attenuation_db: float = -3.0  # Reduce harsh high frequencies
    mid_freq_boost_db: float = 2.0        # Gentle mid-frequency boost
    low_freq_rolloff_db: float = -2.0      # Slight low-frequency rolloff
    
    # Temporal smoothing
    temporal_smoothing_ms: float = 10.0    # Smoothing time window
    attack_smoothing: float = 0.3          # Smooth attack characteristics
    release_smoothing: float = 0.4          # Smooth release characteristics
    
    # Natural rain characteristics
    droplet_variation: float = 0.6         # Natural droplet variation
    spatial_spread: float = 0.7            # Spatial spread for natural sound
    organic_modulation: float = 0.5         # Organic modulation factor
    
    # Texture enhancement
    texture_enhancement: bool = True
    grain_size: float = 0.02               # Fine grain for natural texture
    randomization_factor: float = 0.3      # Natural randomization
    
    # Adaptive processing
    enable_adaptive_smoothing: bool = True
    adaptation_rate: float = 0.1


class RainFrequencyShaper(nn.Module):
    """Frequency shaper specialized for rain sounds"""
    
    def __init__(self, config: RainSoundConfig, sample_rate: int = 22050):
        super().__init__()
        self.config = config
        self.sample_rate = sample_rate
        
        # Create frequency bands for rain processing
        self.n_fft = 2048
        self.freq_bins = torch.fft.rfftfreq(self.n_fft, 1.0 / sample_rate)
        
        # Define rain-specific frequency bands
        self.high_freq_mask = self.freq_bins > 8000      # Harsh frequencies to reduce
        self.mid_freq_mask = (self.freq_bins >= 1000) & (self.freq_bins <= 8000)  # Natural rain frequencies
        self.low_freq_mask = self.freq_bins < 500        # Low frequencies to rolloff
        
        # Create shaping filter
        self.shaping_filter = self._create_rain_shaping_filter()
        
        # Learnable parameters for adaptive shaping
        self.adaptive_high_freq = nn.Parameter(torch.tensor(config.high_freq_attenuation_db))
        self.adaptive_mid_freq = nn.Parameter(torch.tensor(config.mid_freq_boost_db))
        self.adaptive_low_freq = nn.Parameter(torch.tensor(config.low_freq_rolloff_db))
        
    def _create_rain_shaping_filter(self) -> torch.Tensor:
        """Create frequency shaping filter for rain sounds"""
        filter_response = torch.ones_like(self.freq_bins)
        
        # Apply frequency-specific shaping
        for i, freq in enumerate(self.freq_bins):
            if freq > 8000:  # High frequencies - reduce harshness
                # Smooth rolloff for harsh frequencies
                rolloff_factor = torch.exp(-(freq - 8000) / 2000.0)
                attenuation_db = self.config.high_freq_attenuation_db * rolloff_factor
                filter_response[i] = 10.0 ** (attenuation_db / 20.0)
            elif 1000 <= freq <= 8000:  # Mid frequencies - gentle boost for natural rain
                boost_db = self.config.mid_freq_boost_db * torch.sin(math.pi * (freq - 1000) / 7000.0)
                filter_response[i] = 10.0 ** (boost_db / 20.0)
            elif freq < 500:  # Low frequencies - slight rolloff
                rolloff_db = self.config.low_freq_rolloff_db * (1.0 - freq / 500.0)
                filter_response[i] = 10.0 ** (rolloff_db / 20.0)
        
        return filter_response
    
    def shape_rain_frequencies(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply rain-specific frequency shaping"""
        # Convert to frequency domain
        audio_complex = torch.fft.rfft(audio, dim=-1)
        
        # Apply adaptive shaping filter
        current_filter = self.shaping_filter.clone()
        
        # Apply learnable adaptations
        for i, freq in enumerate(self.freq_bins):
            if self.high_freq_mask[i]:
                current_filter[i] *= 10.0 ** (self.adaptive_high_freq / 20.0)
            elif self.mid_freq_mask[i]:
                current_filter[i] *= 10.0 ** (self.adaptive_mid_freq / 20.0)
            elif self.low_freq_mask[i]:
                current_filter[i] *= 10.0 ** (self.adaptive_low_freq / 20.0)
        
        # Apply filter
        shaped_audio = audio_complex * current_filter.unsqueeze(0).to(audio.device)
        
        # Convert back to time domain
        shaped_audio_time = torch.fft.irfft(shaped_audio, dim=-1)
        
        return shaped_audio_time


class RainTextureGenerator(nn.Module):
    """Generator for natural rain texture"""
    
    def __init__(self, config: RainSoundConfig, sample_rate: int = 22050):
        super().__init__()
        self.config = config
        self.sample_rate = sample_rate
        
        # Texture generation parameters
        self.grain_size_samples = int(config.grain_size * sample_rate)
        
        # Droplet variation generator
        self.droplet_generator = nn.Sequential(
            nn.Linear(1, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Tanh()
        )
        
        # Spatial spread generator
        self.spatial_generator = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(8, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # Organic modulation
        self.organic_modulator = nn.Sequential(
            nn.Linear(1, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
    def generate_rain_texture(self, audio: torch.Tensor) -> torch.Tensor:
        """Generate natural rain texture"""
        batch_size, seq_len = audio.shape
        
        # Generate droplet variation
        time_vector = torch.linspace(0, 1, seq_len, device=audio.device).unsqueeze(0).unsqueeze(-1)
        droplet_variation = self.droplet_generator(time_vector).squeeze(-1)
        
        # Apply droplet variation
        textured_audio = audio * (1.0 + droplet_variation * self.config.droplet_variation)
        
        # Apply spatial spread
        spatial_weights = self.spatial_generator(audio.unsqueeze(1)).squeeze(1)
        textured_audio = textured_audio * spatial_weights
        
        # Apply organic modulation
        organic_mod = self.organic_modulator(torch.tensor([[self.config.organic_modulation]], device=audio.device))
        textured_audio = textured_audio * organic_mod + audio * (1.0 - organic_mod)
        
        return textured_audio


class RainTemporalSmoothing(nn.Module):
    """Temporal smoothing for natural rain characteristics"""
    
    def __init__(self, config: RainSoundConfig, sample_rate: int = 22050):
        super().__init__()
        self.config = config
        self.sample_rate = sample_rate
        
        # Calculate smoothing parameters
        self.smoothing_window_samples = int(config.temporal_smoothing_ms * sample_rate / 1000.0)
        
        # Attack and release smoothing filters
        self.attack_filter = self._create_attack_release_filter("attack")
        self.release_filter = self._create_attack_release_filter("release")
        
        # Adaptive smoothing parameters
        self.adaptive_attack = nn.Parameter(torch.tensor(config.attack_smoothing))
        self.adaptive_release = nn.Parameter(torch.tensor(config.release_smoothing))
        
    def _create_attack_release_filter(self, filter_type: str) -> torch.Tensor:
        """Create attack or release smoothing filter"""
        if filter_type == "attack":
            # Fast attack for responsive smoothing
            alpha = 0.3 if self.config.attack_smoothing < 0.5 else 0.1
        else:  # release
            # Slow release for smooth decay
            alpha = 0.7 if self.config.release_smoothing > 0.5 else 0.9
        
        # Create exponential smoothing filter
        filter_length = self.smoothing_window_samples
        filter_response = torch.zeros(filter_length)
        
        for i in range(filter_length):
            filter_response[i] = alpha * (1 - alpha) ** i
        
        # Normalize
        filter_response = filter_response / torch.sum(filter_response)
        
        return filter_response
    
    def apply_temporal_smoothing(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply temporal smoothing to rain audio"""
        # Pad audio for convolution
        pad_length = self.smoothing_window_samples // 2
        padded_audio = F.pad(audio, (pad_length, pad_length), mode='reflect')
        
        # Apply attack smoothing
        attack_smoothed = F.conv1d(
            padded_audio.unsqueeze(1),
            self.attack_filter.unsqueeze(0).unsqueeze(0).unsqueeze(0).to(audio.device),
            padding=0
        ).squeeze(1)
        
        # Apply release smoothing
        release_smoothed = F.conv1d(
            attack_smoothed,
            self.release_filter.unsqueeze(0).unsqueeze(0).unsqueeze(0).to(audio.device),
            padding=0
        )
        
        # Blend original and smoothed audio
        smoothed_audio = release_smoothed[:, pad_length:-pad_length]
        
        # Apply adaptive smoothing
        adaptive_blend = self.adaptive_attack * self.adaptive_release
        final_audio = adaptive_blend * smoothed_audio + (1 - adaptive_blend) * audio
        
        return final_audio


class RainSoundProcessor(nn.Module):
    """Main processor for rain sound enhancement"""
    
    def __init__(self, config: RainSoundConfig, sample_rate: int = 22050):
        super().__init__()
        self.config = config
        self.sample_rate = sample_rate
        
        # Initialize processing components
        self.frequency_shaper = RainFrequencyShaper(config, sample_rate)
        self.texture_generator = RainTextureGenerator(config, sample_rate)
        self.temporal_smoother = RainTemporalSmoothing(config, sample_rate)
        
        # Overall enhancement control
        self.enhancement_strength = nn.Parameter(torch.tensor(config.smoothness_factor))
        
        # Rain type specific parameters
        self.rain_type_params = self._get_rain_type_parameters()
        
    def _get_rain_type_parameters(self) -> Dict[str, float]:
        """Get parameters for different rain types"""
        return {
            "light": {
                "high_freq_attenuation": -2.0,
                "mid_freq_boost": 1.5,
                "smoothness": 0.9,
                "lightness": 0.8
            },
            "moderate": {
                "high_freq_attenuation": -3.0,
                "mid_freq_boost": 2.0,
                "smoothness": 0.8,
                "lightness": 0.7
            },
            "heavy": {
                "high_freq_attenuation": -4.0,
                "mid_freq_boost": 2.5,
                "smoothness": 0.7,
                "lightness": 0.6
            },
            "storm": {
                "high_freq_attenuation": -5.0,
                "mid_freq_boost": 3.0,
                "smoothness": 0.6,
                "lightness": 0.5
            }
        }
    
    def enhance_rain_sound(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Enhance rain sound to be more light and smooth
        
        Args:
            audio: Input audio tensor [batch_size, sequence_length]
            
        Returns:
            Enhanced rain audio tensor
        """
        # Get rain type parameters
        rain_params = self.rain_type_params.get(self.config.rain_type, self.rain_type_params["moderate"])
        
        # Step 1: Apply frequency shaping for natural rain characteristics
        shaped_audio = self.frequency_shaper.shape_rain_frequencies(audio)
        
        # Step 2: Generate natural rain texture
        if self.config.texture_enhancement:
            textured_audio = self.texture_generator.generate_rain_texture(shaped_audio)
        else:
            textured_audio = shaped_audio
        
        # Step 3: Apply temporal smoothing for light and smooth characteristics
        smoothed_audio = self.temporal_smoother.apply_temporal_smoothing(textured_audio)
        
        # Step 4: Apply enhancement strength
        enhanced_audio = audio + self.enhancement_strength * (smoothed_audio - audio)
        
        # Step 5: Apply rain type specific adjustments
        final_audio = self._apply_rain_type_adjustments(enhanced_audio, rain_params)
        
        return final_audio
    
    def _apply_rain_type_adjustments(self, audio: torch.Tensor, rain_params: Dict[str, float]) -> torch.Tensor:
        """Apply rain type specific adjustments"""
        # Apply smoothness adjustment
        smoothness_factor = rain_params["smoothness"]
        
        # Apply lightness adjustment
        lightness_factor = rain_params["lightness"]
        
        # Combine adjustments
        adjusted_audio = audio * smoothness_factor * lightness_factor
        
        return adjusted_audio


class RainSoundEnhancer:
    """
    High-level rain sound enhancement system
    """
    
    def __init__(self, config: Optional[RainSoundConfig] = None, sample_rate: int = 22050):
        if config is None:
            config = RainSoundConfig()
        
        self.config = config
        self.sample_rate = sample_rate
        self.processor = RainSoundProcessor(config, sample_rate)
        self.initialized = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Enhancement statistics
        self.enhancement_stats = {
            "total_processed": 0,
            "light_rain_processed": 0,
            "moderate_rain_processed": 0,
            "heavy_rain_processed": 0,
            "storm_rain_processed": 0
        }
        
        logging.info(f"Rain sound enhancer initialized on device: {self.device}")
    
    def initialize(self):
        """Initialize the enhancer"""
        self.processor.to(self.device)
        self.processor.eval()
        self.initialized = True
        logging.info("Rain sound enhancer fully initialized")
    
    def enhance_rain_audio(self, audio: torch.Tensor, rain_type: str = "moderate") -> torch.Tensor:
        """
        Enhance rain audio to be more light and smooth
        
        Args:
            audio: Input audio tensor [batch_size, sequence_length] or [sequence_length]
            rain_type: Type of rain (light, moderate, heavy, storm)
            
        Returns:
            Enhanced rain audio tensor
        """
        if not self.initialized:
            raise RuntimeError("Enhancer not initialized. Call initialize() first.")
        
        # Ensure input is 2D
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Move to device
        audio = audio.to(self.device)
        
        # Update rain type
        self.processor.config.rain_type = rain_type
        
        # Apply rain enhancement
        with torch.no_grad():
            enhanced_audio = self.processor.enhance_rain_sound(audio)
        
        # Update statistics
        self.enhancement_stats["total_processed"] += audio.size(0)
        self.enhancement_stats[f"{rain_type}_rain_processed"] += 1
        
        # Return to original shape if input was 1D
        if audio.size(0) == 1:
            enhanced_audio = enhanced_audio.squeeze(0)
        
        return enhanced_audio.cpu()
    
    def analyze_rain_characteristics(self, audio: torch.Tensor) -> Dict[str, float]:
        """
        Analyze rain characteristics in audio
        
        Args:
            audio: Input audio tensor
            
        Returns:
            Analysis results with rain characteristics
        """
        if not self.initialized:
            raise RuntimeError("Enhancer not initialized. Call initialize() first.")
        
        # Ensure input is 2D
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        audio = audio.to(self.device)
        
        # Analyze frequency content
        audio_complex = torch.fft.rfft(audio, dim=-1)
        magnitude = torch.abs(audio_complex)
        
        freq_bins = torch.fft.rfftfreq(audio.shape[-1], 1.0 / self.sample_rate, device=audio.device)
        
        # Calculate rain characteristics
        high_freq_energy = torch.mean(magnitude[:, freq_bins > 8000]).item()
        mid_freq_energy = torch.mean(magnitude[:, (freq_bins >= 1000) & (freq_bins <= 8000)]).item()
        low_freq_energy = torch.mean(magnitude[:, freq_bins < 500]).item()
        
        # Calculate smoothness (based on frequency distribution)
        total_energy = high_freq_energy + mid_freq_energy + low_freq_energy
        smoothness = mid_freq_energy / (total_energy + 1e-8)
        
        # Calculate lightness (based on high-frequency content)
        lightness = 1.0 - (high_freq_energy / (total_energy + 1e-8))
        
        return {
            "high_freq_energy": high_freq_energy,
            "mid_freq_energy": mid_freq_energy,
            "low_freq_energy": low_freq_energy,
            "smoothness_score": smoothness,
            "lightness_score": lightness,
            "natural_rain_score": (smoothness + lightness) / 2.0
        }
    
    def get_enhancement_status(self) -> Dict[str, any]:
        """Get enhancement status"""
        return {
            "initialized": self.initialized,
            "device": str(self.device),
            "sample_rate": self.sample_rate,
            "config": {
                "rain_type": self.config.rain_type,
                "smoothness_factor": self.config.smoothness_factor,
                "lightness_factor": self.config.lightness_factor,
                "high_freq_attenuation_db": self.config.high_freq_attenuation_db,
                "mid_freq_boost_db": self.config.mid_freq_boost_db,
                "texture_enhancement": self.config.texture_enhancement,
                "droplet_variation": self.config.droplet_variation,
                "spatial_spread": self.config.spatial_spread
            },
            "enhancement_stats": self.enhancement_stats.copy()
        }
    
    def update_config(self, new_config: RainSoundConfig):
        """Update configuration"""
        self.config = new_config
        
        # Reinitialize processor with new config
        self.processor = RainSoundProcessor(new_config, self.sample_rate)
        self.processor.to(self.device)
        self.processor.eval()
        
        logging.info("Rain sound enhancer configuration updated")
    
    def reset_statistics(self):
        """Reset enhancement statistics"""
        self.enhancement_stats = {
            "total_processed": 0,
            "light_rain_processed": 0,
            "moderate_rain_processed": 0,
            "heavy_rain_processed": 0,
            "storm_rain_processed": 0
        }
    
    def cleanup(self):
        """Cleanup resources"""
        if hasattr(self, 'processor'):
            del self.processor
        torch.cuda.empty_cache()
        logging.info("Rain sound enhancer cleanup completed")


def create_rain_enhancer(config: Optional[RainSoundConfig] = None, sample_rate: int = 22050) -> RainSoundEnhancer:
    """
    Factory function to create rain sound enhancer
    
    Args:
        config: Rain sound configuration
        sample_rate: Audio sample rate
        
    Returns:
        RainSoundEnhancer instance
    """
    enhancer = RainSoundEnhancer(config, sample_rate)
    enhancer.initialize()
    
    return enhancer


def create_light_smooth_rain_enhancer(sample_rate: int = 22050) -> RainSoundEnhancer:
    """
    Create enhancer optimized for light and smooth rain sounds
    
    Returns:
        Optimized RainSoundEnhancer instance
    """
    config = RainSoundConfig(
        rain_type="light",
        smoothness_factor=0.9,  # Very smooth
        lightness_factor=0.8,   # Very light
        high_freq_attenuation_db=-2.0,  # Gentle high freq reduction
        mid_freq_boost_db=1.5,         # Gentle mid freq boost
        low_freq_rolloff_db=-1.5,       # Slight low freq rolloff
        temporal_smoothing_ms=15.0,      # Longer smoothing for smoothness
        attack_smoothing=0.2,            # Very smooth attack
        release_smoothing=0.5,           # Smooth release
        droplet_variation=0.7,            # Natural droplet variation
        spatial_spread=0.8,              # Wide spatial spread
        organic_modulation=0.6,           # Organic modulation
        texture_enhancement=True,        # Enable texture enhancement
        grain_size=0.01,                  # Very fine grain
        randomization_factor=0.4,        # Natural randomization
        enable_adaptive_smoothing=True,
        adaptation_rate=0.15
    )
    
    return create_rain_enhancer(config, sample_rate)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create enhancer
    enhancer = create_light_smooth_rain_enhancer()
    
    # Create sample rain audio (simulating plastic-like harsh rain)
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
    
    # Enhance rain sound
    enhanced_rain = enhancer.enhance_rain_audio(harsh_rain.unsqueeze(0), rain_type="light")
    
    # Analyze characteristics
    original_analysis = enhancer.analyze_rain_characteristics(harsh_rain)
    enhanced_analysis = enhancer.analyze_rain_characteristics(enhanced_rain)
    
    print(f"Original rain characteristics:")
    print(f"  Smoothness: {original_analysis['smoothness_score']:.3f}")
    print(f"  Lightness: {original_analysis['lightness_score']:.3f}")
    print(f"  Natural rain: {original_analysis['natural_rain_score']:.3f}")
    
    print(f"\nEnhanced rain characteristics:")
    print(f"  Smoothness: {enhanced_analysis['smoothness_score']:.3f}")
    print(f"  Lightness: {enhanced_analysis['lightness_score']:.3f}")
    print(f"  Natural rain: {enhanced_analysis['natural_rain_score']:.3f}")
    
    # Get status
    status = enhancer.get_enhancement_status()
    print(f"\nEnhancement status: {status}")
    
    # Cleanup
    enhancer.cleanup()
    
    print("Rain sound enhancer example completed")
