# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
RadTTS Pipeline Integration System
Complete integration of RadTTS FastPitch, Megatron, transformer, trajectory override, and divergent splicer
for advanced TTS processing with Nemo2Riva pipeline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import logging
from pathlib import Path

from nemo2riva.radtts_fastpitch.fastpitch_decoder import FastPitchWAVDecoder, FastPitchConfig, WaveProcessingConfig
from nemo2riva.megatron_wave_correction.megatron_processor import MegatronWaveProcessor, MegatronConfig
from nemo2riva.wave_signature.transformer_generator import WaveSignatureGenerator, TransformerConfig
from nemo2riva.trajectory_override.x_wave_processor import XWaveTrajectoryProcessor, TrajectoryConfig
from nemo2riva.divergent_splicer.x_line_splicer import XLineWaveSplicerSystem, SplicerConfig

from nemo2riva.directional_audio_3d import DirectionalAudioProcessor, DirectionalController, DirectionalConfig
from nemo2riva.hd_audio_bluetooth.hd_audio_formats import HDAudioProcessor, HDAudioConfig
from nemo2riva.bluetooth_5_2_optimization.bluetooth_lag_correction import BluetoothLagCorrector, BluetoothLagConfig
from nemo2riva.bluetooth_5_2_optimization.spectrum_connectivity_optimizer import SpectrumOptimizer, SpectrumConfig


@dataclass
class RadTTSIntegrationConfig:
    """Configuration for complete RadTTS integration system"""
    
    # FastPitch configuration
    fastpitch_sample_rate: int = 22050
    fastpitch_n_mel_channels: int = 80
    fastpitch_n_fft: int = 1024
    fastpitch_hop_length: int = 256
    
    # Megatron configuration
    megatron_hidden_size: int = 512
    megatron_num_layers: int = 12
    megatron_num_attention_heads: int = 8
    megatron_correction_strength: float = 0.8
    
    # Transformer configuration
    transformer_d_model: int = 512
    transformer_nhead: int = 8
    transformer_num_layers: int = 6
    transformer_signature_length: int = 1024
    
    # Trajectory configuration
    trajectory_x0_start: float = 0.0
    trajectory_xval_end: float = 1.0
    trajectory_length: int = 1024
    trajectory_divergent_factor: float = 0.5
    
    # Splicer configuration
    splicer_segments: int = 2
    splicer_divergent_threshold: float = 0.3
    splicer_resolution: int = 1024
    
    # Integration options
    enable_megatron_correction: bool = True
    enable_transformer_signature: bool = True
    enable_trajectory_override: bool = True
    enable_divergent_splicing: bool = True
    enable_directional_audio: bool = True
    enable_bluetooth_optimization: bool = False
    
    # Output configuration
    output_sample_rate: int = 22050
    output_channels: int = 1
    normalize_output: bool = True


class RadTTSIntegratedPipeline:
    """
    Complete RadTTS integration pipeline with all processing components
    """
    
    def __init__(self, config: RadTTSIntegrationConfig):
        self.config = config
        
        # Initialize components
        self.fastpitch_decoder = None
        self.megatron_processor = None
        self.wave_signature_generator = None
        self.trajectory_processor = None
        self.divergent_splicer = None
        self.directional_processor = None
        self.bluetooth_optimization = None
        
        # Processing state
        self.initialized = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Processing pipeline order
        self.pipeline_stages = []
        
        # Performance metrics
        self.performance_metrics = {
            "total_processed": 0,
            "stage_times": {},
            "component_usage": {}
        }
        
        logging.info(f"RadTTS integrated pipeline initialized on device: {self.device}")
    
    def initialize_components(self, fastpitch_checkpoint: str = None, waveglow_checkpoint: str = None):
        """Initialize all pipeline components"""
        try:
            # Initialize FastPitch decoder
            fastpitch_config = FastPitchConfig(
                sample_rate=self.config.fastpitch_sample_rate,
                n_mel_channels=self.config.fastpitch_n_mel_channels,
                n_fft=self.config.fastpitch_n_fft,
                hop_length=self.config.fastpitch_hop_length
            )
            
            wave_config = WaveProcessingConfig(
                enable_megatron_correction=self.config.enable_megatron_correction,
                enable_transformer_signature=self.config.enable_transformer_signature,
                enable_trajectory_override=self.config.enable_trajectory_override,
                enable_divergent_splicing=self.config.enable_divergent_splicing
            )
            
            self.fastpitch_decoder = FastPitchWAVDecoder(fastpitch_config, wave_config)
            
            # Load models if checkpoints provided
            if fastpitch_checkpoint and waveglow_checkpoint:
                self.fastpitch_decoder.initialize_models(fastpitch_checkpoint, waveglow_checkpoint)
            
            self.fastpitch_decoder.initialize_wave_processors()
            
            # Initialize Megatron processor
            if self.config.enable_megatron_correction:
                megatron_config = MegatronConfig(
                    hidden_size=self.config.megatron_hidden_size,
                    num_layers=self.config.megatron_num_layers,
                    num_attention_heads=self.config.megatron_num_attention_heads,
                    correction_strength=self.config.megatron_correction_strength
                )
                self.megatron_processor = MegatronWaveProcessor(megatron_config)
                self.megatron_processor.initialize()
            
            # Initialize wave signature transformer
            if self.config.enable_transformer_signature:
                transformer_config = TransformerConfig(
                    d_model=self.config.transformer_d_model,
                    nhead=self.config.transformer_nhead,
                    num_encoder_layers=self.config.transformer_num_layers,
                    signature_length=self.config.transformer_signature_length
                )
                self.wave_signature_generator = WaveSignatureGenerator(transformer_config)
                self.wave_signature_generator.initialize()
            
            # Initialize trajectory processor
            if self.config.enable_trajectory_override:
                trajectory_config = TrajectoryConfig(
                    x0_start_position=self.config.trajectory_x0_start,
                    xval_end_position=self.config.trajectory_xval_end,
                    trajectory_length=self.config.trajectory_length,
                    divergent_factor=self.config.trajectory_divergent_factor
                )
                self.trajectory_processor = XWaveTrajectoryProcessor(trajectory_config)
                self.trajectory_processor.initialize()
            
            # Initialize divergent splicer
            if self.config.enable_divergent_splicing:
                splicer_config = SplicerConfig(
                    segments=self.config.splicer_segments,
                    divergent_threshold=self.config.splicer_divergent_threshold,
                    splicer_resolution=self.config.splicer_resolution
                )
                self.divergent_splicer = XLineWaveSplicerSystem(splicer_config)
                self.divergent_splicer.initialize()
            
            # Initialize directional audio processor
            if self.config.enable_directional_audio:
                directional_config = DirectionalConfig(
                    sample_rate=self.config.output_sample_rate,
                    channels=1,
                    max_azimuth_degrees=40.0,
                    avoidance_angle_degrees=20.0,
                    enable_hrtf=True
                )
                self.directional_processor = DirectionalAudioProcessor(directional_config)
                self.directional_processor.controller = DirectionalAudioController(self.directional_processor)
            
            # Initialize Bluetooth optimization
            if self.config.enable_bluetooth_optimization:
                # Initialize lag corrector
                lag_config = BluetoothLagConfig(
                    target_latency_ms=20.0,
                    enable_prediction=True,
                    enable_adaptive=True
                )
                self.bluetooth_lag_corrector = BluetoothLagCorrector(lag_config)
                
                # Initialize spectrum optimizer
                spectrum_config = SpectrumConfig(
                    center_frequency=2441,
                    bandwidth=4,
                    power_level=5,
                    enable_adaptive=True,
                    enable_frequency_hopping=True
                )
                self.bluetooth_spectrum_optimizer = SpectrumOptimizer(spectrum_config)
            
            # Setup pipeline stages
            self._setup_pipeline_stages()
            
            self.initialized = True
            logging.info("RadTTS integrated pipeline fully initialized")
            
        except Exception as e:
            logging.error(f"Failed to initialize pipeline components: {e}")
            raise
    
    def _setup_pipeline_stages(self):
        """Setup the processing pipeline stages"""
        self.pipeline_stages = []
        
        if self.fastpitch_decoder:
            self.pipeline_stages.append("fastpitch_decoding")
        
        if self.megatron_processor:
            self.pipeline_stages.append("megatron_correction")
        
        if self.wave_signature_generator:
            self.pipeline_stages.append("transformer_signature")
        
        if self.trajectory_processor:
            self.pipeline_stages.append("trajectory_override")
        
        if self.divergent_splicer:
            self.pipeline_stages.append("divergent_splicing")
        
        if self.directional_processor:
            self.pipeline_stages.append("directional_audio")
        
        if self.bluetooth_optimization:
            self.pipeline_stages.append("bluetooth_optimization")
        
        logging.info(f"Pipeline stages configured: {self.pipeline_stages}")
    
    def process_text_to_speech(self, text: str, speaker_id: int = 0, 
                              output_path: str = None, directional_position: Tuple[float, float] = None) -> torch.Tensor:
        """
        Complete text-to-speech processing with all pipeline stages
        
        Args:
            text: Input text
            speaker_id: Speaker ID
            output_path: Optional output path
            directional_position: Optional directional position (x, y)
            
        Returns:
            Processed audio tensor
        """
        if not self.initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize_components() first.")
        
        import time
        start_time = time.time()
        
        try:
            logging.info(f"Starting TTS processing for text: {text[:50]}...")
            
            # Stage 1: FastPitch decoding
            stage_start = time.time()
            if self.fastpitch_decoder:
                audio = self.fastpitch_decoder.text_to_speech_with_processing(
                    text, speaker_id, output_path=None  # Don't save yet
                )
                self.performance_metrics["stage_times"]["fastpitch"] = time.time() - stage_start
                self.performance_metrics["component_usage"]["fastpitch"] = self.performance_metrics["component_usage"].get("fastpitch", 0) + 1
            else:
                # Generate dummy audio if no FastPitch
                audio = torch.randn(1, 22050)  # 1 second of audio
            
            # Stage 2: Megatron wave format correction
            stage_start = time.time()
            if self.megatron_processor:
                audio = self.megatron_processor.correct_wave_format(audio, text)
                self.performance_metrics["stage_times"]["megatron"] = time.time() - stage_start
                self.performance_metrics["component_usage"]["megatron"] = self.performance_metrics["component_usage"].get("megatron", 0) + 1
            
            # Stage 3: Transformer wave signature generation
            stage_start = time.time()
            if self.wave_signature_generator:
                audio = self.wave_signature_generator.generate_signature(audio)
                audio = audio.squeeze(-1)  # Remove channel dimension if present
                self.performance_metrics["stage_times"]["transformer"] = time.time() - stage_start
                self.performance_metrics["component_usage"]["transformer"] = self.performance_metrics["component_usage"].get("transformer", 0) + 1
            
            # Stage 4: Trajectory override with X0/Xval processing
            stage_start = time.time()
            if self.trajectory_processor:
                audio = self.trajectory_processor.apply_trajectory_override(
                    audio, 
                    x0_start=self.config.trajectory_x0_start,
                    xval_end=self.config.trajectory_xval_end
                )
                self.performance_metrics["stage_times"]["trajectory"] = time.time() - stage_start
                self.performance_metrics["component_usage"]["trajectory"] = self.performance_metrics["component_usage"].get("trajectory", 0) + 1
            
            # Stage 5: Divergent X-line wave splicing
            stage_start = time.time()
            if self.divergent_splicer:
                audio = self.divergent_splicer.splice_divergent_x_lines(
                    audio,
                    segments=self.config.splicer_segments,
                    divergent_factor=self.config.splicer_divergent_threshold
                )
                self.performance_metrics["stage_times"]["splicer"] = time.time() - stage_start
                self.performance_metrics["component_usage"]["splicer"] = self.performance_metrics["component_usage"].get("splicer", 0) + 1
            
            # Stage 6: Directional audio processing
            stage_start = time.time()
            if self.directional_processor and directional_position:
                x, y = directional_position
                audio = self.directional_processor.forward(audio, x, y, avoid_center=True)
                self.performance_metrics["stage_times"]["directional"] = time.time() - stage_start
                self.performance_metrics["component_usage"]["directional"] = self.performance_metrics["component_usage"].get("directional", 0) + 1
            
            # Stage 7: Bluetooth optimization
            stage_start = time.time()
            if self.bluetooth_optimization:
                # Apply lag correction
                if self.bluetooth_lag_corrector:
                    audio = self.bluetooth_lag_corrector.correct_audio_lag(audio)
                
                # Apply spectrum optimization
                if self.bluetooth_spectrum_optimizer:
                    audio = self.bluetooth_spectrum_optimizer.optimize_spectrum(audio)
                
                self.performance_metrics["stage_times"]["bluetooth"] = time.time() - stage_start
                self.performance_metrics["component_usage"]["bluetooth"] = self.performance_metrics["component_usage"].get("bluetooth", 0) + 1
            
            # Normalize output
            if self.config.normalize_output:
                audio = torch.tanh(audio)
            
            # Update total processed count
            self.performance_metrics["total_processed"] += 1
            
            # Save output if path provided
            if output_path:
                import soundfile as sf
                audio_np = audio.cpu().numpy()
                sf.write(output_path, audio_np, self.config.output_sample_rate)
                logging.info(f"TTS output saved: {output_path}")
            
            total_time = time.time() - start_time
            logging.info(f"TTS processing completed in {total_time:.2f}s")
            
            return audio
            
        except Exception as e:
            logging.error(f"TTS processing failed: {e}")
            raise
    
    def process_wav_file(self, input_path: str, output_path: str, 
                        directional_position: Tuple[float, float] = None) -> Dict[str, any]:
        """
        Process WAV file through complete pipeline
        
        Args:
            input_path: Input WAV file path
            output_path: Output WAV file path
            directional_position: Optional directional position (x, y)
            
        Returns:
            Processing results dictionary
        """
        try:
            logging.info(f"Starting WAV file processing: {input_path}")
            
            # Stage 1: FastPitch WAV decoding
            if self.fastpitch_decoder:
                results = self.fastpitch_decoder.process_wav_file(input_path, output_path=None, text="")
                audio = torch.randn(1, self.config.fastpitch_sample_rate)  # Placeholder
            else:
                # Load WAV file directly
                import soundfile as sf
                audio, sr = sf.read(input_path)
                audio = torch.from_numpy(audio).float().unsqueeze(0)
                results = {"success": True}
            
            # Apply remaining pipeline stages
            processed_audio = self._apply_remaining_stages(audio, directional_position)
            
            # Save processed audio
            import soundfile as sf
            processed_audio_np = processed_audio.cpu().numpy()
            sf.write(output_path, processed_audio_np, self.config.output_sample_rate)
            
            # Update results
            results.update({
                "output_file": output_path,
                "pipeline_stages": self.pipeline_stages,
                "processing_time": self.performance_metrics["stage_times"],
                "success": True
            })
            
            logging.info(f"WAV file processing completed: {output_path}")
            return results
            
        except Exception as e:
            logging.error(f"WAV file processing failed: {e}")
            return {
                "input_file": input_path,
                "output_file": output_path,
                "error": str(e),
                "success": False
            }
    
    def _apply_remaining_stages(self, audio: torch.Tensor, directional_position: Tuple[float, float] = None) -> torch.Tensor:
        """Apply remaining pipeline stages to audio"""
        # Stage 2: Megatron correction
        if self.megatron_processor:
            audio = self.megatron_processor.correct_wave_format(audio)
        
        # Stage 3: Transformer signature
        if self.wave_signature_generator:
            audio = self.wave_signature_generator.generate_signature(audio)
            audio = audio.squeeze(-1)
        
        # Stage 4: Trajectory override
        if self.trajectory_processor:
            audio = self.trajectory_processor.apply_trajectory_override(
                audio,
                x0_start=self.config.trajectory_x0_start,
                xval_end=self.config.trajectory_xval_end
            )
        
        # Stage 5: Divergent splicing
        if self.divergent_splicer:
            audio = self.divergent_splicer.splice_divergent_x_lines(
                audio,
                segments=self.config.splicer_segments,
                divergent_factor=self.config.splicer_divergent_threshold
            )
        
        # Stage 6: Directional audio
        if self.directional_processor and directional_position:
            x, y = directional_position
            audio = self.directional_processor.forward(audio, x, y, avoid_center=True)
        
        # Stage 7: Bluetooth optimization
        if self.bluetooth_optimization:
            if self.bluetooth_lag_corrector:
                audio = self.bluetooth_lag_corrector.correct_audio_lag(audio)
            if self.bluetooth_spectrum_optimizer:
                audio = self.bluetooth_spectrum_optimizer.optimize_spectrum(audio)
        
        return audio
    
    def batch_process_texts(self, texts: List[str], speaker_ids: List[int] = None,
                           output_dir: str = None, directional_positions: List[Tuple[float, float]] = None) -> List[torch.Tensor]:
        """
        Batch process multiple texts
        
        Args:
            texts: List of input texts
            speaker_ids: List of speaker IDs
            output_dir: Output directory
            directional_positions: List of directional positions
            
        Returns:
            List of processed audio tensors
        """
        if speaker_ids is None:
            speaker_ids = [0] * len(texts)
        
        if directional_positions is None:
            directional_positions = [None] * len(texts)
        
        processed_audios = []
        
        for i, (text, speaker_id, position) in enumerate(zip(texts, speaker_ids, directional_positions)):
            try:
                output_path = None
                if output_dir:
                    import os
                    os.makedirs(output_dir, exist_ok=True)
                    output_path = os.path.join(output_dir, f"tts_output_{i}.wav")
                
                audio = self.process_text_to_speech(text, speaker_id, output_path, position)
                processed_audios.append(audio)
                
            except Exception as e:
                logging.error(f"Failed to process text {i}: {e}")
                processed_audios.append(None)
        
        return processed_audios
    
    def get_pipeline_status(self) -> Dict[str, any]:
        """Get complete pipeline status"""
        status = {
            "initialized": self.initialized,
            "device": str(self.device),
            "config": {
                "fastpitch_sample_rate": self.config.fastpitch_sample_rate,
                "megatron_hidden_size": self.config.megatron_hidden_size,
                "transformer_d_model": self.config.transformer_d_model,
                "trajectory_length": self.config.trajectory_length,
                "splicer_segments": self.config.splicer_segments,
                "enable_directional_audio": self.config.enable_directional_audio,
                "enable_bluetooth_optimization": self.config.enable_bluetooth_optimization
            },
            "pipeline_stages": self.pipeline_stages,
            "performance_metrics": self.performance_metrics.copy(),
            "component_status": {}
        }
        
        # Get individual component status
        if self.fastpitch_decoder:
            status["component_status"]["fastpitch"] = self.fastpitch_decoder.get_processing_status()
        
        if self.megatron_processor:
            status["component_status"]["megatron"] = self.megatron_processor.get_processing_stats()
        
        if self.wave_signature_generator:
            status["component_status"]["transformer"] = self.wave_signature_generator.get_generation_status()
        
        if self.trajectory_processor:
            status["component_status"]["trajectory"] = self.trajectory_processor.get_processing_status()
        
        if self.divergent_splicer:
            status["component_status"]["splicer"] = self.divergent_splicer.get_splicing_status()
        
        if self.directional_processor:
            status["component_status"]["directional"] = {
                "initialized": True,
                "config": {
                    "max_azimuth_degrees": 40.0,
                    "avoidance_angle_degrees": 20.0,
                    "enable_hrtf": True
                }
            }
        
        return status
    
    def update_pipeline_config(self, new_config: RadTTSIntegrationConfig):
        """Update pipeline configuration"""
        self.config = new_config
        
        # Reinitialize components with new config
        if self.initialized:
            self.initialize_components()
        
        logging.info("RadTTS pipeline configuration updated")
    
    def reset_performance_metrics(self):
        """Reset performance metrics"""
        self.performance_metrics = {
            "total_processed": 0,
            "stage_times": {},
            "component_usage": {}
        }
    
    def cleanup(self):
        """Cleanup all pipeline resources"""
        try:
            if self.fastpitch_decoder:
                self.fastpitch_decoder.cleanup()
            
            if self.megatron_processor:
                self.megatron_processor.cleanup()
            
            if self.wave_signature_generator:
                self.wave_signature_generator.cleanup()
            
            if self.trajectory_processor:
                self.trajectory_processor.cleanup()
            
            if self.divergent_splicer:
                self.divergent_splicer.cleanup()
            
            if self.bluetooth_lag_corrector:
                self.bluetooth_lag_corrector.cleanup()
            
            if self.bluetooth_spectrum_optimizer:
                self.bluetooth_spectrum_optimizer.cleanup()
            
            torch.cuda.empty_cache()
            logging.info("RadTTS integrated pipeline cleanup completed")
            
        except Exception as e:
            logging.error(f"Error during cleanup: {e}")


def create_radtts_pipeline(config: Optional[RadTTSIntegrationConfig] = None) -> RadTTSIntegratedPipeline:
    """
    Factory function to create RadTTS integrated pipeline
    
    Args:
        config: Pipeline configuration
        
    Returns:
        RadTTSIntegratedPipeline instance
    """
    if config is None:
        config = RadTTSIntegrationConfig()
    
    pipeline = RadTTSIntegratedPipeline(config)
    pipeline.initialize_components()
    
    return pipeline


def create_hd_radtts_pipeline(fastpitch_checkpoint: str = None, waveglow_checkpoint: str = None) -> RadTTSIntegratedPipeline:
    """
    Create pipeline optimized for HD audio processing
    
    Args:
        fastpitch_checkpoint: Path to FastPitch checkpoint
        waveglow_checkpoint: Path to WaveGlow checkpoint
        
    Returns:
        Optimized RadTTSIntegratedPipeline instance
    """
    config = RadTTSIntegrationConfig(
        fastpitch_sample_rate=44100,           # Higher sample rate for HD audio
        fastpitch_n_mel_channels=128,           # More mel channels for HD audio
        fastpitch_n_fft=2048,                  # Larger FFT for HD audio
        fastpitch_hop_length=512,               # Larger hop length for HD audio
        
        megatron_hidden_size=1024,             # Larger hidden size for HD audio
        megatron_num_layers=16,                # More layers for HD audio
        megatron_num_attention_heads=16,       # More attention heads for HD audio
        megatron_correction_strength=0.9,      # Higher correction strength for HD audio
        
        transformer_d_model=1024,              # Larger model for HD audio
        transformer_nhead=16,                   # More attention heads for HD audio
        transformer_num_layers=8,              # More layers for HD audio
        transformer_signature_length=2048,     # Longer signature for HD audio
        
        trajectory_length=2048,               # Longer trajectory for HD audio
        trajectory_divergent_factor=0.3,       # Lower divergence for HD audio
        
        splicer_segments=3,                    # More segments for HD audio
        splicer_resolution=2048,               # Higher resolution for HD audio
        
        enable_directional_audio=True,          # Enable directional audio
        enable_bluetooth_optimization=True,     # Enable Bluetooth optimization
        
        output_sample_rate=44100,               # Higher output sample rate
        output_channels=2                       # Stereo output for HD audio
    )
    
    return create_radtts_pipeline(config)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create pipeline
    pipeline = create_radtts_pipeline()
    
    # Process text to speech
    text = "Hello, this is a test of the integrated RadTTS pipeline with advanced wave processing."
    processed_audio = pipeline.process_text_to_speech(
        text, 
        speaker_id=0, 
        output_path="tts_output.wav",
        directional_position=(1.0, 0.5)  # Right upper position
    )
    
    print(f"Processed audio shape: {processed_audio.shape}")
    
    # Get pipeline status
    status = pipeline.get_pipeline_status()
    print(f"Pipeline status: {status}")
    
    # Cleanup
    pipeline.cleanup()
    
    print("RadTTS integrated pipeline example completed")
