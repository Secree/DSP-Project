"""
QuietWave API Demo - Demonstrates various filtering capabilities
"""

import numpy as np
import sounddevice as sd
import soundfile as sf
from quietwave_api import QuietWaveAPI
import matplotlib.pyplot as plt


def generate_test_signal(duration=5, sample_rate=16000):
    """
    Generate a test signal: voice-like signal + noise
    
    Returns:
        clean_signal, noisy_signal, noise
    """
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Simulate voice with multiple harmonics
    fundamental = 150  # Hz (typical male voice)
    voice_signal = (
        np.sin(2 * np.pi * fundamental * t) +
        0.5 * np.sin(2 * np.pi * 2 * fundamental * t) +
        0.3 * np.sin(2 * np.pi * 3 * fundamental * t) +
        0.2 * np.sin(2 * np.pi * 4 * fundamental * t)
    )
    
    # Add amplitude modulation (speech-like)
    modulation = 1 + 0.5 * np.sin(2 * np.pi * 3 * t)
    voice_signal = voice_signal * modulation
    
    # Generate various types of noise
    white_noise = np.random.normal(0, 0.3, len(t))
    
    # Low frequency noise (AC hum at 60 Hz)
    low_freq_noise = 0.2 * np.sin(2 * np.pi * 60 * t)
    
    # High frequency noise
    high_freq_noise = 0.15 * np.sin(2 * np.pi * 5000 * t)
    
    # Combined noise
    noise = white_noise + low_freq_noise + high_freq_noise
    
    # Noisy signal
    noisy_signal = voice_signal + noise
    
    # Normalize
    voice_signal = voice_signal / np.max(np.abs(voice_signal)) * 0.8
    noisy_signal = noisy_signal / np.max(np.abs(noisy_signal)) * 0.8
    noise = noise / np.max(np.abs(noise)) * 0.3
    
    return voice_signal, noisy_signal, noise


def demo_filters():
    """Demonstrate different filtering techniques"""
    print("\n" + "=" * 70)
    print("   QUIETWAVE API - FILTERING DEMONSTRATION")
    print("=" * 70 + "\n")
    
    sample_rate = 16000
    duration = 5
    
    # Generate test signal
    print("📊 Generating test signals...")
    clean_signal, noisy_signal, noise = generate_test_signal(duration, sample_rate)
    
    # Initialize QuietWave API
    quietwave = QuietWaveAPI(sample_rate=sample_rate)
    
    # Build noise profile
    print("🔍 Building noise profile...")
    quietwave.build_noise_profile(noise)
    
    print("\n🎵 Demonstration sequence:")
    print("1. Original clean signal (what we want)")
    print("2. Noisy signal (with background noise)")
    print("3. Bandpass filtered")
    print("4. Spectral subtraction filtered")
    print("5. Full enhancement (combined filters)")
    print("\nPress Ctrl+C to skip to next...\n")
    
    try:
        # 1. Play clean signal
        print("\n▶️  1. Playing CLEAN signal (reference)...")
        sd.play(clean_signal, sample_rate)
        sd.wait()
        
        # 2. Play noisy signal
        print("▶️  2. Playing NOISY signal (before filtering)...")
        sd.play(noisy_signal, sample_rate)
        sd.wait()
        
        # 3. Bandpass filter
        print("▶️  3. Playing BANDPASS filtered signal...")
        bandpass_filtered = quietwave.bandpass_filter(noisy_signal)
        sd.play(bandpass_filtered, sample_rate)
        sd.wait()
        
        # 4. Spectral subtraction
        print("▶️  4. Playing SPECTRAL SUBTRACTION filtered signal...")
        spectral_filtered = quietwave.spectral_subtraction(noisy_signal)
        sd.play(spectral_filtered, sample_rate)
        sd.wait()
        
        # 5. Full enhancement
        print("▶️  5. Playing FULLY ENHANCED signal...")
        enhanced = quietwave.enhance_voice(noisy_signal, use_spectral=True, use_bandpass=True)
        sd.play(enhanced, sample_rate)
        sd.wait()
        
        print("\n✓ Demonstration complete!")
        
        # Save results
        save = input("\n💾 Save filtered audio files? (y/n): ").strip().lower()
        if save == 'y':
            sf.write('demo_clean.wav', clean_signal, sample_rate)
            sf.write('demo_noisy.wav', noisy_signal, sample_rate)
            sf.write('demo_filtered.wav', enhanced, sample_rate)
            print("✓ Files saved: demo_clean.wav, demo_noisy.wav, demo_filtered.wav")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Demonstration interrupted")
    
    print("\n" + "=" * 70 + "\n")


def visualize_filtering():
    """Create visualization of filtering effects"""
    print("\n📊 Creating visualization...")
    
    sample_rate = 16000
    duration = 2
    
    # Generate test signal
    clean_signal, noisy_signal, noise = generate_test_signal(duration, sample_rate)
    
    # Initialize and filter
    quietwave = QuietWaveAPI(sample_rate=sample_rate)
    quietwave.build_noise_profile(noise)
    filtered_signal = quietwave.enhance_voice(noisy_signal)
    
    # Create figure
    fig, axes = plt.subplots(3, 2, figsize=(15, 10))
    
    time = np.linspace(0, duration, len(clean_signal))
    
    # Time domain plots
    axes[0, 0].plot(time[:1000], clean_signal[:1000])
    axes[0, 0].set_title('Clean Signal (Time Domain)')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')
    
    axes[1, 0].plot(time[:1000], noisy_signal[:1000])
    axes[1, 0].set_title('Noisy Signal (Time Domain)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Amplitude')
    
    axes[2, 0].plot(time[:1000], filtered_signal[:1000])
    axes[2, 0].set_title('Filtered Signal (Time Domain)')
    axes[2, 0].set_xlabel('Time (s)')
    axes[2, 0].set_ylabel('Amplitude')
    
    # Frequency domain plots
    from scipy import signal as sp_signal
    
    f1, psd1 = sp_signal.welch(clean_signal, sample_rate, nperseg=1024)
    axes[0, 1].semilogy(f1, psd1)
    axes[0, 1].set_title('Clean Signal (Frequency Domain)')
    axes[0, 1].set_xlabel('Frequency (Hz)')
    axes[0, 1].set_ylabel('PSD')
    axes[0, 1].set_xlim([0, 8000])
    
    f2, psd2 = sp_signal.welch(noisy_signal, sample_rate, nperseg=1024)
    axes[1, 1].semilogy(f2, psd2)
    axes[1, 1].set_title('Noisy Signal (Frequency Domain)')
    axes[1, 1].set_xlabel('Frequency (Hz)')
    axes[1, 1].set_ylabel('PSD')
    axes[1, 1].set_xlim([0, 8000])
    
    f3, psd3 = sp_signal.welch(filtered_signal, sample_rate, nperseg=1024)
    axes[2, 1].semilogy(f3, psd3)
    axes[2, 1].set_title('Filtered Signal (Frequency Domain)')
    axes[2, 1].set_xlabel('Frequency (Hz)')
    axes[2, 1].set_ylabel('PSD')
    axes[2, 1].set_xlim([0, 8000])
    
    plt.tight_layout()
    plt.savefig('filtering_analysis.png', dpi=150)
    print("✓ Visualization saved to: filtering_analysis.png")
    plt.show()


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("   QUIETWAVE API - DEMO")
    print("=" * 70)
    print("\n1. Audio demonstration (play filtered audio)")
    print("2. Visual demonstration (create plots)")
    print("3. Both")
    
    choice = input("\nSelect option (1-3): ").strip()
    
    if choice == '1':
        demo_filters()
    elif choice == '2':
        visualize_filtering()
    elif choice == '3':
        demo_filters()
        visualize_filtering()
    else:
        print("Invalid option")
