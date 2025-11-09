"""
Adaptive Microphone Noise Filtering for Voice Recognition
Main application with real-time audio processing
"""

import numpy as np
import sounddevice as sd
import soundfile as sf
from quietwave_api import QuietWaveAPI
import time
from datetime import datetime
import queue
import threading


class AdaptiveNoiseFilter:
    """
    Real-time adaptive noise filtering system
    """
    
    def __init__(self, sample_rate=16000, block_size=1024):
        """
        Initialize the adaptive noise filter
        
        Args:
            sample_rate: Audio sampling rate
            block_size: Size of audio blocks for processing
        """
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.quietwave = QuietWaveAPI(sample_rate=sample_rate)
        self.audio_queue = queue.Queue()
        self.output_queue = queue.Queue()
        self.recording = False
        self.processing = False
        
    def list_audio_devices(self):
        """List available audio input devices"""
        print("\n=== Available Audio Devices ===")
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                print(f"{i}: {device['name']} (Input channels: {device['max_input_channels']})")
        print("=" * 50)
    
    def capture_noise_profile(self, duration=3):
        """
        Capture background noise for profile building
        
        Args:
            duration: Duration in seconds to capture noise
        """
        print(f"\n🎤 Capturing noise profile for {duration} seconds...")
        print("Please remain silent and let the microphone capture background noise.")
        
        noise_sample = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        
        noise_sample = noise_sample.flatten()
        self.quietwave.build_noise_profile(noise_sample)
        print("✓ Noise profile captured successfully!\n")
        
    def audio_callback(self, indata, frames, time_info, status):
        """Callback for audio input stream"""
        if status:
            print(f"Status: {status}")
        
        # Add audio to processing queue
        self.audio_queue.put(indata.copy())
    
    def process_audio_thread(self):
        """Thread for processing audio in real-time"""
        print("🔄 Processing thread started")
        
        while self.processing:
            try:
                # Get audio chunk from queue
                audio_chunk = self.audio_queue.get(timeout=0.1)
                audio_chunk = audio_chunk.flatten()
                
                # Apply QuietWave filtering
                filtered_chunk = self.quietwave.real_time_filter(audio_chunk)
                
                # Add to output queue
                self.output_queue.put(filtered_chunk)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Processing error: {e}")
    
    def playback_audio_thread(self):
        """Thread for playing back filtered audio"""
        print("🔊 Playback thread started")
        
        with sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32',
            blocksize=self.block_size
        ) as stream:
            while self.processing:
                try:
                    # Get filtered audio from queue
                    filtered_chunk = self.output_queue.get(timeout=0.1)
                    
                    # Play filtered audio
                    stream.write(filtered_chunk.astype('float32'))
                    
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"Playback error: {e}")
    
    def start_real_time_filtering(self, device=None, duration=None):
        """
        Start real-time audio filtering with live playback
        
        Args:
            device: Input device index (None for default)
            duration: Duration in seconds (None for indefinite)
        """
        print("\n" + "=" * 60)
        print("🎙️  ADAPTIVE NOISE FILTERING - REAL-TIME MODE")
        print("=" * 60)
        print("Starting real-time noise filtering...")
        print("Speak into the microphone - you'll hear the filtered audio!")
        if duration:
            print(f"Recording for {duration} seconds...")
        else:
            print("Press Ctrl+C to stop...")
        print("=" * 60 + "\n")
        
        self.processing = True
        self.recording = True
        
        # Start processing thread
        process_thread = threading.Thread(target=self.process_audio_thread)
        process_thread.start()
        
        # Start playback thread
        playback_thread = threading.Thread(target=self.playback_audio_thread)
        playback_thread.start()
        
        try:
            # Start audio input stream
            with sd.InputStream(
                device=device,
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32',
                blocksize=self.block_size,
                callback=self.audio_callback
            ):
                if duration:
                    time.sleep(duration)
                else:
                    # Run indefinitely until interrupted
                    while self.recording:
                        time.sleep(0.1)
                        
        except KeyboardInterrupt:
            print("\n\n⏹️  Stopping real-time filtering...")
        finally:
            self.recording = False
            self.processing = False
            process_thread.join()
            playback_thread.join()
            print("✓ Real-time filtering stopped\n")
    
    def record_and_save(self, duration=10, output_file='filtered_audio.wav'):
        """
        Record audio, apply filtering, and save to file
        
        Args:
            duration: Recording duration in seconds
            output_file: Output filename
        """
        print(f"\n🎤 Recording for {duration} seconds...")
        print("Speak into the microphone!")
        
        # Record audio
        audio_data = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        audio_data = audio_data.flatten()
        
        print("🔄 Applying noise filtering...")
        
        # Apply filtering
        filtered_audio = self.quietwave.enhance_voice(
            audio_data,
            use_spectral=True,
            use_bandpass=True,
            use_wiener=False
        )
        
        # Save to file
        sf.write(output_file, filtered_audio, self.sample_rate)
        print(f"✓ Filtered audio saved to: {output_file}\n")
        
        return filtered_audio


def main():
    """Main application"""
    print("\n" + "=" * 70)
    print("   ADAPTIVE MICROPHONE NOISE FILTERING FOR VOICE RECOGNITION")
    print("   Powered by QuietWave API")
    print("=" * 70)
    
    # Initialize filter
    filter_system = AdaptiveNoiseFilter(sample_rate=16000, block_size=1024)
    
    # List available devices
    filter_system.list_audio_devices()
    
    print("\n📋 MENU:")
    print("1. Real-time filtering with live playback (recommended)")
    print("2. Record, filter, and save to file")
    print("3. Real-time filtering with noise profile calibration")
    
    try:
        choice = input("\nSelect option (1-3): ").strip()
        
        if choice == '1':
            # Real-time filtering without calibration
            duration = input("\nDuration in seconds (press Enter for continuous): ").strip()
            duration = int(duration) if duration else None
            filter_system.start_real_time_filtering(duration=duration)
            
        elif choice == '2':
            # Record and save
            duration = int(input("\nRecording duration (seconds): ").strip() or "10")
            output_file = input("Output filename (default: filtered_audio.wav): ").strip() or "filtered_audio.wav"
            
            # Optional noise profile
            use_profile = input("Capture noise profile first? (y/n): ").strip().lower()
            if use_profile == 'y':
                filter_system.capture_noise_profile(duration=3)
            
            filtered = filter_system.record_and_save(duration=duration, output_file=output_file)
            
            # Play back filtered audio
            play = input("Play filtered audio? (y/n): ").strip().lower()
            if play == 'y':
                print("▶️  Playing filtered audio...")
                sd.play(filtered, filter_system.sample_rate)
                sd.wait()
                print("✓ Playback complete")
                
        elif choice == '3':
            # Real-time with noise profile
            filter_system.capture_noise_profile(duration=3)
            duration = input("\nDuration in seconds (press Enter for continuous): ").strip()
            duration = int(duration) if duration else None
            filter_system.start_real_time_filtering(duration=duration)
            
        else:
            print("Invalid option selected.")
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Application interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    
    print("\n" + "=" * 70)
    print("Thank you for using Adaptive Noise Filter!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
