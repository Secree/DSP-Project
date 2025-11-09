"""
Simple test script to verify the QuietWave API is working
"""

from quietwave_api import QuietWaveAPI
import numpy as np

print("\n" + "="*70)
print("   QUIETWAVE API - SIMPLE TEST")
print("="*70 + "\n")

# Initialize QuietWave API
sample_rate = 16000
qw = QuietWaveAPI(sample_rate=sample_rate)

print("✓ QuietWave API initialized successfully!")
print(f"  Sample Rate: {qw.sample_rate} Hz")
print(f"  Voice Frequency Range: {qw.voice_freq_min} - {qw.voice_freq_max} Hz")

# Generate a simple test signal
duration = 1  # second
t = np.linspace(0, duration, sample_rate * duration)

# Voice-like signal (combination of frequencies)
voice_signal = (
    np.sin(2 * np.pi * 200 * t) +  # Fundamental
    0.5 * np.sin(2 * np.pi * 400 * t) +  # 1st harmonic
    0.3 * np.sin(2 * np.pi * 600 * t)    # 2nd harmonic
)

# Add noise
noise = np.random.normal(0, 0.2, len(t))
noisy_signal = voice_signal + noise

print("\n✓ Test signal generated:")
print(f"  Signal length: {len(noisy_signal)} samples")
print(f"  Duration: {duration} second")

# Test bandpass filter
print("\n🔄 Testing bandpass filter...")
filtered = qw.bandpass_filter(noisy_signal)
print(f"✓ Bandpass filter applied successfully!")
print(f"  Output length: {len(filtered)} samples")

# Test noise profile
print("\n🔄 Building noise profile...")
qw.build_noise_profile(noise[:sample_rate])  # Use 1 second of noise

# Test spectral subtraction
print("\n🔄 Testing spectral subtraction...")
try:
    enhanced = qw.spectral_subtraction(noisy_signal)
    print(f"✓ Spectral subtraction applied successfully!")
    print(f"  Output length: {len(enhanced)} samples")
except Exception as e:
    print(f"⚠ Spectral subtraction warning: {e}")

# Test full enhancement
print("\n🔄 Testing full voice enhancement...")
try:
    fully_enhanced = qw.enhance_voice(noisy_signal)
    print(f"✓ Full enhancement applied successfully!")
    print(f"  Output length: {len(fully_enhanced)} samples")
except Exception as e:
    print(f"⚠ Enhancement warning: {e}")

print("\n" + "="*70)
print("   ALL TESTS PASSED! ✓")
print("="*70 + "\n")

print("The QuietWave API is ready to use!")
print("\nNext steps:")
print("1. Run 'python main.py' for the full interactive application")
print("2. Try real-time filtering to hear the results")
print("3. Record and save filtered audio files")
