"""
QuietWave API - Advanced Noise Filtering for Voice Recognition
Implements adaptive filtering techniques for real-time voice enhancement
"""

import numpy as np
from scipy import signal
from scipy.fft import fft, ifft


class QuietWaveAPI:
    """
    QuietWave API for adaptive noise filtering and voice enhancement
    """
    
    def __init__(self, sample_rate=16000):
        """
        Initialize QuietWave API
        
        Args:
            sample_rate: Audio sampling rate (default: 16000 Hz)
        """
        self.sample_rate = sample_rate
        self.noise_profile = None
        
        # Voice frequency range (typical human speech: 85-255 Hz fundamental, harmonics up to 8kHz)
        self.voice_freq_min = 80
        self.voice_freq_max = 8000
        
        # Adaptive filter parameters
        self.filter_order = 64
        self.adaptation_rate = 0.01
        
        # Adaptive noise learning
        self.noise_samples = []
        self.voice_samples = []
        self.learned_noise_spectrum = None
        
    def build_noise_profile(self, noise_sample):
        """
        Build a noise profile from a sample of background noise
        
        Args:
            noise_sample: Audio sample containing only noise (numpy array)
        """
        # Compute power spectral density of noise
        freqs, psd = signal.welch(noise_sample, self.sample_rate, nperseg=1024)
        self.noise_profile = {'freqs': freqs, 'psd': psd}
        print("Noise profile captured successfully")
        
    def stft(self, audio_data, n_fft=2048, hop_length=512):
        """
        Compute Short-Time Fourier Transform (STFT)
        
        Args:
            audio_data: Input audio signal
            n_fft: FFT size
            hop_length: Number of samples between successive frames
            
        Returns:
            STFT matrix
        """
        # Adjust n_fft if audio is too short
        if len(audio_data) < n_fft:
            n_fft = max(256, 2 ** int(np.log2(len(audio_data))))
            hop_length = n_fft // 4
        
        # Window function
        window = signal.windows.hann(n_fft)
        
        # Calculate number of frames
        n_frames = max(1, 1 + (len(audio_data) - n_fft) // hop_length)
        
        # Initialize STFT matrix
        stft_matrix = np.zeros((n_fft // 2 + 1, n_frames), dtype=complex)
        
        # Compute STFT
        for i in range(n_frames):
            start = i * hop_length
            frame = audio_data[start:start + n_fft]
            
            # Zero-pad if necessary
            if len(frame) < n_fft:
                frame = np.pad(frame, (0, n_fft - len(frame)))
            
            frame = frame * window
            
            # Compute FFT
            fft_frame = fft(frame)
            stft_matrix[:, i] = fft_frame[:n_fft // 2 + 1]
        
        return stft_matrix
    
    def istft(self, stft_matrix, hop_length=512):
        """
        Compute Inverse Short-Time Fourier Transform (ISTFT)
        
        Args:
            stft_matrix: STFT matrix
            hop_length: Number of samples between successive frames
            
        Returns:
            Time-domain signal
        """
        n_fft = (stft_matrix.shape[0] - 1) * 2
        n_frames = stft_matrix.shape[1]
        window = signal.windows.hann(n_fft)
        
        # Calculate output length
        output_length = n_fft + (n_frames - 1) * hop_length
        output = np.zeros(output_length)
        window_sum = np.zeros(output_length)
        
        # Reconstruct signal
        for i in range(n_frames):
            # Reconstruct full FFT from half
            full_fft = np.concatenate([stft_matrix[:, i], np.conj(stft_matrix[-2:0:-1, i])])
            
            # Inverse FFT
            frame = np.real(ifft(full_fft))
            
            # Overlap-add
            start = i * hop_length
            output[start:start + n_fft] += frame * window
            window_sum[start:start + n_fft] += window ** 2
        
        # Normalize
        output = np.divide(output, window_sum, where=window_sum > 1e-10)
        
        return output
    
    def spectral_subtraction(self, audio_data, alpha=2.0):
        """
        Perform spectral subtraction to remove noise
        
        Args:
            audio_data: Input audio signal
            alpha: Over-subtraction factor (default: 2.0)
            
        Returns:
            Cleaned audio signal
        """
        if self.noise_profile is None:
            print("Warning: No noise profile available. Using basic filtering.")
            return self.bandpass_filter(audio_data)
        
        # Adjust STFT parameters based on audio length
        if len(audio_data) < 2048:
            n_fft = max(256, 2 ** int(np.log2(len(audio_data))))
        else:
            n_fft = 2048
        hop_length = n_fft // 4
        
        # Perform STFT
        stft_result = self.stft(audio_data, n_fft=n_fft, hop_length=hop_length)
        magnitude = np.abs(stft_result)
        phase = np.angle(stft_result)
        
        # Calculate STFT frequencies
        stft_freqs = np.fft.rfftfreq(n_fft, 1/self.sample_rate)
        
        # Interpolate noise PSD to match STFT frequencies
        noise_psd_interp = np.interp(stft_freqs, self.noise_profile['freqs'], self.noise_profile['psd'])
        noise_magnitude = np.sqrt(noise_psd_interp)
        
        # Spectral subtraction
        cleaned_magnitude = magnitude - alpha * noise_magnitude[:, np.newaxis]
        cleaned_magnitude = np.maximum(cleaned_magnitude, 0.1 * magnitude)  # Floor to avoid artifacts
        
        # Reconstruct signal
        cleaned_stft = cleaned_magnitude * np.exp(1j * phase)
        cleaned_audio = self.istft(cleaned_stft, hop_length=hop_length)
        
        # Trim to original length
        cleaned_audio = cleaned_audio[:len(audio_data)]
        
        return cleaned_audio
    
    def bandpass_filter(self, audio_data):
        """
        Apply bandpass filter to isolate voice frequencies
        
        Args:
            audio_data: Input audio signal
            
        Returns:
            Filtered audio signal
        """
        nyquist = self.sample_rate / 2
        low = max(self.voice_freq_min / nyquist, 0.001)  # Ensure > 0
        high = min(self.voice_freq_max / nyquist, 0.999)  # Ensure < 1
        
        # Design Butterworth bandpass filter
        b, a = signal.butter(4, [low, high], btype='band')
        filtered = signal.filtfilt(b, a, audio_data)
        
        return filtered
    
    def wiener_filter(self, audio_data, noise_power_ratio=0.1):
        """
        Apply Wiener filter for optimal noise reduction
        
        Args:
            audio_data: Input audio signal
            noise_power_ratio: Estimated noise-to-signal power ratio
            
        Returns:
            Filtered audio signal
        """
        # Compute FFT
        audio_fft = fft(audio_data)
        power_spectrum = np.abs(audio_fft) ** 2
        
        # Estimate signal power
        signal_power = power_spectrum - noise_power_ratio * np.mean(power_spectrum)
        signal_power = np.maximum(signal_power, 0)
        
        # Wiener filter
        wiener_gain = signal_power / (signal_power + noise_power_ratio * np.mean(power_spectrum))
        filtered_fft = audio_fft * wiener_gain
        
        # Inverse FFT
        filtered_audio = np.real(ifft(filtered_fft))
        
        return filtered_audio
    
    def adaptive_filter(self, audio_data):
        """
        Apply adaptive noise cancellation using LMS algorithm
        
        Args:
            audio_data: Input audio signal
            
        Returns:
            Filtered audio signal
        """
        n = len(audio_data)
        output = np.zeros(n)
        weights = np.zeros(self.filter_order)
        
        for i in range(self.filter_order, n):
            # Get input segment
            x = audio_data[i-self.filter_order:i][::-1]
            
            # Prediction
            y = np.dot(weights, x)
            
            # Error
            error = audio_data[i] - y
            
            # Update weights (LMS algorithm)
            weights += 2 * self.adaptation_rate * error * x
            
            output[i] = error
        
        return output
    
    def voice_activity_detection(self, audio_data, frame_length=0.025, threshold=0.02):
        """
        Detect voice activity in audio signal
        
        Args:
            audio_data: Input audio signal
            frame_length: Frame length in seconds
            threshold: Energy threshold for voice detection
            
        Returns:
            Boolean array indicating voice activity
        """
        frame_size = int(frame_length * self.sample_rate)
        n_frames = len(audio_data) // frame_size
        
        vad = np.zeros(len(audio_data), dtype=bool)
        
        for i in range(n_frames):
            start = i * frame_size
            end = start + frame_size
            frame = audio_data[start:end]
            
            # Calculate frame energy
            energy = np.sum(frame ** 2) / frame_size
            
            # Apply voice detection
            if energy > threshold:
                vad[start:end] = True
        
        return vad
    
    def adaptive_noise_learning(self, audio_chunk):
        """
        Learn noise patterns from non-voice segments in real-time
        
        Args:
            audio_chunk: Input audio chunk
            
        Returns:
            is_voice: Boolean indicating if this chunk contains voice
        """
        # Calculate energy and spectral characteristics
        energy = np.sum(audio_chunk ** 2) / len(audio_chunk)
        
        # Voice detection with multiple criteria
        spectrum = np.abs(fft(audio_chunk))
        
        # Check for voice-like characteristics:
        # 1. Higher energy
        # 2. Energy concentrated in voice frequencies (80-8000 Hz)
        voice_freq_bins = int(len(spectrum) * self.voice_freq_max / self.sample_rate)
        voice_energy = np.sum(spectrum[:voice_freq_bins] ** 2)
        total_energy = np.sum(spectrum ** 2)
        voice_ratio = voice_energy / (total_energy + 1e-10)
        
        # 3. Spectral variability (voice changes more than steady noise)
        spectral_std = np.std(spectrum)
        
        # Determine if this is voice or noise
        is_voice = (energy > 0.005 and voice_ratio > 0.6 and spectral_std > 100)
        
        # Learn from this chunk - Always update noise learning
        if is_voice:
            self.voice_samples.append(audio_chunk.copy())
            # Keep only recent samples
            if len(self.voice_samples) > 30:  # Increased from 20
                self.voice_samples.pop(0)
        else:
            # This is noise - learn from it and store MORE
            self.noise_samples.append(audio_chunk.copy())
            if len(self.noise_samples) > 200:
                self.noise_samples.pop(0)
            
            # AGGRESSIVE continuous noise learning - update EVERY time
            if len(self.noise_samples) >= 3:  # Start learning very quickly (was 5)
                # Use more samples for better noise profile (50 samples for maximum accuracy)
                num_samples = min(50, len(self.noise_samples))
                combined_noise = np.concatenate(self.noise_samples[-num_samples:])
                freqs, psd = signal.welch(combined_noise, self.sample_rate, nperseg=512)
                self.learned_noise_spectrum = {'freqs': freqs, 'psd': psd}
        
        return is_voice
    
    def intelligent_noise_removal(self, audio_chunk):
        """
        Intelligently remove noise while preserving voice
        
        Args:
            audio_chunk: Input audio chunk
            
        Returns:
            Cleaned audio with only voice
        """
        # First, determine if this chunk has voice
        is_voice = self.adaptive_noise_learning(audio_chunk)
        
        # If no voice detected, return complete silence (DELETE the noise)
        if not is_voice:
            return np.zeros_like(audio_chunk)  # Complete silence instead of repeating noise
        
        # If voice is present, remove learned noise AGGRESSIVELY
        if self.learned_noise_spectrum is not None:
            # Use learned noise spectrum for subtraction
            old_profile = self.noise_profile
            self.noise_profile = self.learned_noise_spectrum
            
            # Apply AGGRESSIVE filtering to remove ALL noise
            filtered = self.bandpass_filter(audio_chunk)
            filtered = self.spectral_subtraction(filtered, alpha=2.5)  # Increased from 1.2 to 2.5
            
            # Apply noise gate - cut out low-level noise completely
            threshold = 0.02
            mask = np.abs(filtered) > threshold
            filtered = filtered * mask
            
            # Restore original noise profile
            self.noise_profile = old_profile
            
            return filtered
        else:
            # No noise learned yet, just use bandpass
            return self.bandpass_filter(audio_chunk)
    
    def enhance_voice(self, audio_data, use_spectral=True, use_bandpass=True, use_wiener=False):
        """
        Complete voice enhancement pipeline with intelligent noise removal
        
        Args:
            audio_data: Input audio signal
            use_spectral: Apply spectral subtraction
            use_bandpass: Apply bandpass filter
            use_wiener: Apply Wiener filter
            
        Returns:
            Enhanced audio signal
        """
        enhanced = audio_data.copy()
        
        # Use intelligent noise removal if we've learned enough
        if len(self.noise_samples) > 5:
            enhanced = self.intelligent_noise_removal(enhanced)
        else:
            # Standard processing
            if use_bandpass:
                enhanced = self.bandpass_filter(enhanced)
            
            if use_spectral and self.noise_profile is not None:
                enhanced = self.spectral_subtraction(enhanced)
            
            if use_wiener:
                enhanced = self.wiener_filter(enhanced)
        
        # Gentle normalization
        max_val = np.max(np.abs(enhanced))
        if max_val > 0:
            enhanced = enhanced / max_val * 0.8
        
        return enhanced
    
    def real_time_filter(self, audio_chunk):
        """
        Process audio chunk in real-time with intelligent noise removal
        
        Args:
            audio_chunk: Small audio segment for real-time processing
            
        Returns:
            Filtered audio chunk with ALL noise removed
        """
        # Use intelligent noise removal that learns and deletes noise
        return self.intelligent_noise_removal(audio_chunk)
