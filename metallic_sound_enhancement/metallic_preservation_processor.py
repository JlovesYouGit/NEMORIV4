# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Metallic Sound Preservation Processor
Enhanced processing to preserve metallic sound characteristics while reducing distortion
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
class MetallicPreservationConfig:
    """Configuration for metallic sound preservation"""
    # Frequency preservation parameters
    preserve_high_freq: bool = True
    high_freq_threshold: float = 4000.0  # Hz
    metallic_freq_range: Tuple[float, float] = (2000.0, 8000.0)  # Metallic frequency range
    freq_preservation_strength: float = 0.8
    
    # Transient preservation
    preserve_transients: bool = True
    transient_threshold: float = 0.1
    transient_preservation_strength: float = 0.9
    
    # Harmonic preservation
    preserve_harmonics: bool = True
    harmonic_detection_threshold: float = 0.05
    harmonic_preservation_strength: float = 0.85
    
    # Dynamic range control
    enable_dynamic_range: bool = True
    min_dynamic_range: float = 0.3
    max_dynamic_range: float = 1.0
    
    # Spectral shaping
    enable_spectral_shaping: bool = True
    metallic_boost_db: float = 3.0  # Boost metallic frequencies
    low_freq_attenuation_db: float = -1.0  # Slight low freq attenuation
    
    # Adaptive processing
    enable_adaptive_preservation: bool = True
    adaptation_rate: float = 0.1
    metallic_content_threshold: float = 0.3


class SpectralAnalyzer(nn.Module):
    """Advanced spectral analyzer for metallic sound detection"""
    
    def __init__(self, config: MetallicPreservationConfig):
        super().__init__()
        self.config = config
        self.sample_rate = 22050  # Default, will be updated
        
        # Frequency analysis parameters
        self.n_fft = 2048
        self.hop_length = 512
        self.win_length = 2048
        
        # Metallic frequency bands
        self.metallic_freq_low = config.metallic_freq_range[0]
        self.metallic_freq_high = config.metallic_freq_range[1]
        
        # High-pass filter for metallic preservation
        self.high_pass_filter = self._create_high_pass_filter()
        
        # Spectral enhancement layers
        self.spectral_enhancer = nn.Sequential(
            nn.Linear(self.n_fft // 2 + 1, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, self.n_fft // 2 + 1),
            nn.Sigmoid()
        )
        
    def _create_high_pass_filter(self) -> torch.Tensor:
        """Create high-pass filter for metallic frequency preservation"""
        n_fft = self.n_fft
        freq_bins = torch.fft.rfftfreq(n_fft, 1.0 / self.sample_rate)
        
        # Create high-pass filter response
        filter_response = torch.zeros_like(freq_bins)
        for i, freq in enumerate(freq_bins):
            if freq >= self.config.high_freq_threshold:
                # Smooth transition
                transition_width = 500.0  # Hz
                if freq < self.config.high_freq_threshold + transition_width:
                    filter_response[i] = (freq - self.config.high_freq_threshold) / transition_width
                else:
                    filter_response[i] = 1.0
        
        return filter_response
    
    def analyze_metallic_content(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Analyze metallic content in audio
        
        Args:
            audio: Input audio tensor [batch_size, sequence_length]
            
        Returns:
            Dictionary with metallic analysis results
        """
        batch_size, seq_len = audio.shape
        
        # Compute STFT
        stft = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.n_fft, device=audio.device),
            return_complex=True
        )
        
        # Get magnitude and phase
        magnitude = torch.abs(stft)  # [batch_size, n_fft//2+1, time_frames]
        phase = torch.angle(stft)
        
        # Detect metallic frequency content
        freq_bins = torch.fft.rfftfreq(self.n_fft, 1.0 / self.sample_rate, device=audio.device)
        metallic_mask = (freq_bins >= self.metallic_freq_low) & (freq_bins <= self.metallic_freq_high)
        
        metallic_magnitude = magnitude[:, metallic_mask, :]
        metallic_content = torch.mean(metallic_magnitude, dim=1)  # [batch_size, time_frames]
        
        # Detect transients
        spectral_flux = torch.diff(magnitude, dim=-1)
        transient_content = torch.relu(spectral_flux)
        transient_strength = torch.mean(transient_content, dim=1)
        
        # Detect harmonics
        harmonic_content = self._detect_harmonics(magnitude, phase)
        
        return {
            "magnitude": magnitude,
            "phase": phase,
            "metallic_content": metallic_content,
            "transient_strength": transient_strength,
            "harmonic_content": harmonic_content,
            "metallic_mask": metallic_mask
        }
    
    def _detect_harmonics(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        """Detect harmonic content"""
        # Simple harmonic detection based on phase coherence
        phase_diff = torch.diff(phase, dim=-1)
        phase_coherence = 1.0 - torch.std(phase_diff, dim=-1, keepdim=True)
        
        # Combine with magnitude for harmonic detection
        harmonic_content = magnitude * phase_coherence
        
        return harmonic_content


class MetallicPreservationProcessor(nn.Module):
    """Main processor for metallic sound preservation"""
    
    def __init__(self, config: MetallicPreservationConfig):
        super().__init__()
        self.config = config
        
        # Spectral analyzer
        self.spectral_analyzer = SpectralAnalyzer(config)
        
        # Frequency preservation network
        self.freq_preservation_net = nn.Sequential(
            nn.Linear(config.metallic_freq_range[1] - config.metallic_freq_range[0], 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Transient preservation network
        self.transient_preservation_net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(8, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # Harmonic preservation network
        self.harmonic_preservation_net = nn.Sequential(
            nn.Linear(1024, 512),  # Assuming 1024 frequency bins
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 1024),
            nn.Sigmoid()
        )
        
        # Spectral shaping filter
        if config.enable_spectral_shaping:
            self.spectral_shaper = self._create_spectral_shaping_filter()
        
        # Adaptive preservation parameters
        if config.enable_adaptive_preservation:
            self.adaptive_weight = nn.Parameter(torch.tensor(config.freq_preservation_strength))
            self.adaptation_rate = config.adaptation_rate
    
    def _create_spectral_shaping_filter(self) -> torch.Tensor:
        """Create spectral shaping filter for metallic enhancement"""
        n_fft = 2048
        freq_bins = torch.fft.rfftfreq(n_fft, 1.0 / 22050)  # Assuming 22.05kHz sample rate
        
        # Create shaping filter
        shaping_filter = torch.ones_like(freq_bins)
        
        # Boost metallic frequencies
        for i, freq in enumerate(freq_bins):
            if self.config.metallic_freq_range[0] <= freq <= self.config.metallic_freq_range[1]:
                # Apply boost
                boost_db = self.config.metallic_boost_db
                boost_linear = 10.0 ** (boost_db / 20.0)
                shaping_filter[i] = boost_linear
            elif freq < 1000:  # Slight low freq attenuation
                atten_db = self.config.low_freq_attenuation_db
                atten_linear = 10.0 ** (atten_db / 20.0)
                shaping_filter[i] = atten_linear
        
        return shaping_filter
    
    def preserve_metallic_characteristics(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Preserve metallic characteristics while reducing distortion
        
        Args:
            audio: Input audio tensor [batch_size, sequence_length]
            
        Returns:
            Audio with preserved metallic characteristics
        """
        # Analyze spectral content
        analysis = self.spectral_analyzer.analyze_metallic_content(audio)
        
        # Apply frequency preservation
        if self.config.preserve_high_freq:
            preserved_audio = self._apply_frequency_preservation(audio, analysis)
        else:
            preserved_audio = audio
        
        # Apply transient preservation
        if self.config.preserve_transients:
            preserved_audio = self._apply_transient_preservation(preserved_audio, analysis)
        
        # Apply harmonic preservation
        if self.config.preserve_harmonics:
            preserved_audio = self._apply_harmonic_preservation(preserved_audio, analysis)
        
        # Apply spectral shaping
        if self.config.enable_spectral_shaping:
            preserved_audio = self._apply_spectral_shaping(preserved_audio, analysis)
        
        # Apply dynamic range control
        if self.config.enable_dynamic_range:
            preserved_audio = self._apply_dynamic_range_control(preserved_audio)
        
        return preserved_audio
    
    def _apply_frequency_preservation(self, audio: torch.Tensor, analysis: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Apply frequency preservation for metallic sounds"""
        magnitude = analysis["magnitude"]
        metallic_mask = analysis["metallic_mask"]
        
        # Calculate preservation weights
        metallic_magnitude = magnitude[:, metallic_mask, :]
        avg_metallic_content = torch.mean(metallic_magnitude, dim=1, keepdim=True)
        
        # Generate preservation weights
        preservation_weights = self.freq_preservation_net(avg_metallic_content)
        
        # Apply preservation to high frequencies
        preserved_audio = audio.clone()
        
        # Boost metallic frequencies
        if torch.mean(preservation_weights) > self.config.metallic_content_threshold:
            # Apply high-frequency boost
            preserved_audio = self._apply_high_frequency_boost(preserved_audio, preservation_weights)
        
        return preserved_audio
    
    def _apply_transient_preservation(self, audio: torch.Tensor, analysis: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Apply transient preservation"""
        transient_strength = analysis["transient_strength"]
        
        # Calculate transient preservation weights
        transient_weights = self.transient_preservation_net(audio.unsqueeze(1)).squeeze(1)
        
        # Apply transient preservation
        preserved_audio = audio * transient_weights + audio * (1 - transient_weights) * 0.5
        
        return preserved_audio
    
    def _apply_harmonic_preservation(self, audio: torch.Tensor, analysis: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Apply harmonic preservation"""
        harmonic_content = analysis["harmonic_content"]
        
        # Calculate harmonic preservation weights
        harmonic_weights = self.harmonic_preservation_net(harmonic_content.mean(dim=-1))
        
        # Apply harmonic preservation
        preserved_audio = audio * harmonic_weights + audio * (1 - harmonic_weights) * 0.7
        
        return preserved_audio
    
    def _apply_spectral_shaping(self, audio: torch.Tensor, analysis: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Apply spectral shaping for metallic enhancement"""
        # Apply spectral shaping in frequency domain
        audio_complex = torch.fft.rfft(audio, dim=-1)
        
        # Apply shaping filter
        shaped_audio = audio_complex * self.spectral_shaper.unsqueeze(0).to(audio.device)
        
        # Convert back to time domain
        shaped_audio_time = torch.fft.irfft(shaped_audio, dim=-1)
        
        # Blend with original
        blend_factor = 0.3  # 30% shaping, 70% original
        preserved_audio = blend_factor * shaped_audio_time + (1 - blend_factor) * audio
        
        return preserved_audio
    
    def _apply_high_frequency_boost(self, audio: torch.Tensor, preservation_weights: torch.Tensor) -> torch.Tensor:
        """Apply high-frequency boost"""
        # Simple high-frequency boost using convolution
        high_freq_kernel = torch.tensor([1, -2, 1], dtype=torch.float32, device=audio.device).view(1, 1, -1)
        
        # Apply high-pass filtering
        high_freq_component = F.conv1d(audio.unsqueeze(1), high_freq_kernel, padding=1)
        
        # Boost high frequencies
        boosted_audio = audio + high_freq_component.squeeze(1) * preservation_weights
        
        return boosted_audio
    
    def _apply_dynamic_range_control(self, audio: torch.Tensor) -> torch.Tensor:
        """Apply dynamic range control to preserve metallic character"""
        # Calculate current dynamic range
        audio_mean = torch.mean(audio, dim=-1, keepdim=True)
        audio_std = torch.std(audio, dim=-1, keepdim=True)
        
        # Normalize to preserve dynamic range
        normalized_audio = (audio - audio_mean) / (audio_std + 1e-8)
        
        # Apply dynamic range limits
        dynamic_range = torch.clamp(audio_std, 
                                  self.config.min_dynamic_range, 
                                  self.config.max_dynamic_range)
        
        # Reconstruct audio with preserved dynamic range
        preserved_audio = normalized_audio * dynamic_range + audio_mean
        
        return preserved_audio


class MetallicSoundEnhancer:
    """
    High-level metallic sound enhancement system
    """
    
    def __init__(self, config: MetallicPreservationConfig):
        self.config = config
        self.processor = MetallicPreservationProcessor(config)
        self.initialized = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Enhancement statistics
        self.enhancement_stats = {
            "total_processed": 0,
            "metallic_content_preserved": 0,
            "transients_preserved": 0,
            "harmonics_preserved": 0
        }
        
        logging.info(f"Metallic sound enhancer initialized on device: {self.device}")
    
    def initialize(self):
        """Initialize the enhancer"""
        self.processor.to(self.device)
        self.processor.eval()
        self.initialized = True
        logging.info("Metallic sound enhancer fully initialized")
    
    def enhance_metallic_sounds(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Enhance metallic sounds while preserving characteristics
        
        Args:
            audio: Input audio tensor [batch_size, sequence_length] or [sequence_length]
            
        Returns:
            Enhanced audio tensor with preserved metallic characteristics
        """
        if not self.initialized:
            raise RuntimeError("Enhancer not initialized. Call initialize() first.")
        
        # Ensure input is 2D
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        # Move to device
        audio = audio.to(self.device)
        
        # Apply metallic preservation
        with torch.no_grad():
            enhanced_audio = self.processor.preserve_metallic_characteristics(audio)
        
        # Update statistics
        self.enhancement_stats["total_processed"] += audio.size(0)
        self.enhancement_stats["metallic_content_preserved"] += 1
        self.enhancement_stats["transients_preserved"] += 1
        self.enhancement_stats["harmonics_preserved"] += 1
        
        # Return to original shape if input was 1D
        if audio.size(0) == 1:
            enhanced_audio = enhanced_audio.squeeze(0)
        
        return enhanced_audio.cpu()
    
    def analyze_metallic_content(self, audio: torch.Tensor) -> Dict[str, float]:
        """
        Analyze metallic content in audio
        
        Args:
            audio: Input audio tensor
            
        Returns:
            Analysis results with metallic content metrics
        """
        if not self.initialized:
            raise RuntimeError("Enhancer not initialized. Call initialize() first.")
        
        # Ensure input is 2D
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        
        audio = audio.to(self.device)
        
        # Analyze metallic content
        with torch.no_grad():
            analysis = self.processor.spectral_analyzer.analyze_metallic_content(audio)
        
        # Calculate metrics
        metallic_content = torch.mean(analysis["metallic_content"]).item()
        transient_strength = torch.mean(analysis["transient_strength"]).item()
        harmonic_content = torch.mean(analysis["harmonic_content"]).item()
        
        return {
            "metallic_content_score": metallic_content,
            "transient_strength_score": transient_strength,
            "harmonic_content_score": harmonic_content,
            "overall_metallic_score": (metallic_content + transient_strength + harmonic_content) / 3.0
        }
    
    def get_enhancement_status(self) -> Dict[str, any]:
        """Get enhancement status"""
        return {
            "initialized": self.initialized,
            "device": str(self.device),
            "config": {
                "preserve_high_freq": self.config.preserve_high_freq,
                "high_freq_threshold": self.config.high_freq_threshold,
                "metallic_freq_range": self.config.metallic_freq_range,
                "preserve_transients": self.config.preserve_transients,
                "preserve_harmonics": self.config.preserve_harmonics,
                "enable_spectral_shaping": self.config.enable_spectral_shaping,
                "metallic_boost_db": self.config.metallic_boost_db
            },
            "enhancement_stats": self.enhancement_stats.copy()
        }
    
    def update_config(self, new_config: MetallicPreservationConfig):
        """Update configuration"""
        self.config = new_config
        
        # Reinitialize processor with new config
        self.processor = MetallicPreservationProcessor(new_config)
        self.processor.to(self.device)
        self.processor.eval()
        
        logging.info("Metallic sound enhancer configuration updated")
    
    def reset_statistics(self):
        """Reset enhancement statistics"""
        self.enhancement_stats = {
            "total_processed": 0,
            "metallic_content_preserved": 0,
            "transients_preserved": 0,
            "harmonics_preserved": 0
        }
    
    def cleanup(self):
        """Cleanup resources"""
        if hasattr(self, 'processor'):
            del self.processor
        torch.cuda.empty_cache()
        logging.info("Metallic sound enhancer cleanup completed")


def create_metallic_enhancer(config: Optional[MetallicPreservationConfig] = None) -> MetallicSoundEnhancer:
    """
    Factory function to create metallic sound enhancer
    
    Args:
        config: Metallic preservation configuration
        
    Returns:
        MetallicSoundEnhancer instance
    """
    if config is None:
        config = MetallicPreservationConfig()
    
    enhancer = MetallicSoundEnhancer(config)
    enhancer.initialize()
    
    return enhancer


def create_high_fidelity_metallic_enhancer() -> MetallicSoundEnhancer:
    """
    Create enhancer optimized for high-fidelity metallic sound preservation
    
    Returns:
        Optimized MetallicSoundEnhancer instance
    """
    config = MetallicPreservationConfig(
        preserve_high_freq=True,
        high_freq_threshold=3000.0,  # Lower threshold for more preservation
        metallic_freq_range=(1500.0, 10000.0),  # Wider range
        freq_preservation_strength=0.9,  # Stronger preservation
        
        preserve_transients=True,
        transient_threshold=0.05,  # More sensitive
        transient_preservation_strength=0.95,  # Stronger preservation
        
        preserve_harmonics=True,
        harmonic_detection_threshold=0.03,  # More sensitive
        harmonic_preservation_strength=0.9,  # Stronger preservation
        
        enable_dynamic_range=True,
        min_dynamic_range=0.4,  # Higher minimum for more dynamics
        max_dynamic_range=1.2,  # Higher maximum for more dynamics
        
        enable_spectral_shaping=True,
        metallic_boost_db=5.0,  # More boost for metallic frequencies
        low_freq_attenuation_db=0.0,  # No low freq attenuation
        
        enable_adaptive_preservation=True,
        adaptation_rate=0.15,  # Faster adaptation
        metallic_content_threshold=0.2  # Lower threshold for more preservation
    )
    
    return create_metallic_enhancer(config)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create enhancer
    enhancer = create_metallic_enhancer()
    
    # Create sample metallic audio
    sample_rate = 22050
    duration = 2.0
    t = torch.linspace(0, duration, int(sample_rate * duration))
    
    # Create metallic sound (bell-like)
    fundamental = 800.0  # Hz
    metallic_audio = torch.sin(2 * torch.pi * fundamental * t)
    
    # Add harmonics for metallic character
    for harmonic in [2, 3, 4, 5, 6]:
        metallic_audio += 0.3 / harmonic * torch.sin(2 * torch.pi * fundamental * harmonic * t)
    
    # Add some high-frequency content
    metallic_audio += 0.1 * torch.sin(2 * torch.pi * 4000 * t)
    metallic_audio += 0.05 * torch.sin(2 * torch.pi * 6000 * t)
    
    # Enhance metallic sounds
    enhanced_audio = enhancer.enhance_metallic_sounds(metallic_audio.unsqueeze(0))
    
    # Analyze metallic content
    analysis = enhancer.analyze_metallic_content(metallic_audio)
    enhanced_analysis = enhancer.analyze_metallic_content(enhanced_audio)
    
    print(f"Original metallic content: {analysis['overall_metallic_score']:.3f}")
    print(f"Enhanced metallic content: {enhanced_analysis['overall_metallic_score']:.3f}")
    
    # Get status
    status = enhancer.get_enhancement_status()
    print(f"Enhancement status: {status}")
    
    # Cleanup
    enhancer.cleanup()
    
    print("Metallic sound enhancer example completed")
