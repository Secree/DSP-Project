# Adaptive Microphone Noise Filtering for Voice Recognition

A real-time audio processing system that uses the QuietWave API to filter out non-voice noise from microphone input, enhancing audio quality for voice recognition applications.

## Features

### 🎯 Core Capabilities
- **Real-time Noise Filtering**: Process and playback filtered audio in real-time
- **Adaptive Noise Cancellation**: Uses LMS algorithm for adaptive filtering
- **Spectral Subtraction**: Removes noise based on noise profile analysis
- **Bandpass Filtering**: Isolates human voice frequencies (80Hz - 8kHz)
- **Wiener Filtering**: Optimal noise reduction based on statistical methods
- **Voice Activity Detection**: Identifies speech segments in audio

### 🔧 QuietWave API Methods

#### `build_noise_profile(noise_sample)`
Captures and analyzes background noise to create a noise profile for better filtering.

#### `spectral_subtraction(audio_data, alpha=2.0)`
Removes noise by subtracting the noise spectrum from the audio spectrum.

#### `bandpass_filter(audio_data)`
Applies a Butterworth bandpass filter to isolate voice frequencies.

#### `wiener_filter(audio_data, noise_power_ratio=0.1)`
Applies Wiener filtering for optimal noise reduction.

#### `enhance_voice(audio_data, use_spectral=True, use_bandpass=True, use_wiener=False)`
Complete voice enhancement pipeline combining multiple filtering techniques.

#### `real_time_filter(audio_chunk)`
Processes audio chunks in real-time for live applications.

## Installation

1. Create a virtual environment (recommended):
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Real-time Filtering (Recommended)
Run the main application and select option 1:
```bash
python main.py
```

This will:
- Capture audio from your microphone
- Filter out non-voice noise in real-time
- Play back the filtered audio so you can hear it immediately

### Option 2: Record and Save
Select option 2 to:
- Record audio for a specified duration
- Apply noise filtering
- Save the filtered audio to a WAV file
- Optionally play back the result

### Option 3: Calibrated Real-time Filtering
Select option 3 to:
- First capture a noise profile (3 seconds of silence)
- Then perform real-time filtering with enhanced noise reduction
- Play back filtered audio

## Technical Details

### Signal Processing Techniques

1. **Spectral Subtraction**
   - Analyzes frequency spectrum of noise
   - Subtracts noise spectrum from audio signal
   - Over-subtraction factor prevents residual noise

2. **Bandpass Filtering**
   - 4th order Butterworth filter
   - Pass band: 80Hz - 8kHz (human voice range)
   - Zero-phase filtering to avoid signal distortion

3. **Adaptive Filtering**
   - LMS (Least Mean Squares) algorithm
   - Adapts to changing noise conditions
   - Real-time weight adjustment

4. **Wiener Filtering**
   - Optimal filtering based on signal and noise statistics
   - Minimizes mean square error
   - Effective for stationary noise

### Audio Processing Pipeline

```
Microphone Input → Bandpass Filter → Spectral Subtraction → 
Normalization → Output (Speaker/File)
```

## System Requirements

- Python 3.8 or higher
- Working microphone and speakers/headphones
- Windows/Linux/macOS

## Dependencies

- `numpy`: Numerical computing
- `scipy`: Signal processing functions
- `sounddevice`: Real-time audio I/O
- `soundfile`: Audio file reading/writing
- `librosa`: Advanced audio analysis
- `matplotlib`: Visualization (optional)
- `noisereduce`: Additional noise reduction

## Tips for Best Results

1. **Noise Profile Calibration**: For best results, capture a noise profile before recording
2. **Quiet Environment**: Works best in moderately noisy environments
3. **Microphone Quality**: Better microphones produce better results
4. **Speaker Distance**: Maintain consistent distance from microphone
5. **Headphones Recommended**: Use headphones during real-time playback to avoid feedback

## Troubleshooting

### No audio output
- Check that your speakers/headphones are connected
- Verify audio device in system settings
- Try different audio device from the list

### Distorted audio
- Reduce microphone gain in system settings
- Decrease over-subtraction factor in spectral_subtraction method
- Adjust adaptation_rate in adaptive filter

### High latency
- Reduce block_size in AdaptiveNoiseFilter initialization
- Use faster computer or optimize buffer sizes

## License

This project is for educational and research purposes.

## Author

Adaptive Noise Filtering System using QuietWave API
