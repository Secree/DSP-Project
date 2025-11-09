"""
Adaptive Microphone Noise Filtering - Graphical User Interface
Modern UI with real-time visualization and controls
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import sounddevice as sd
import soundfile as sf
from quietwave_api import QuietWaveAPI
import threading
import queue
import time
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.animation as animation


class NoiseFilterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Adaptive Noise Filter - QuietWave")
        self.root.geometry("1000x700")
        self.root.configure(bg='#1e1e1e')
        
        # Initialize variables
        self.sample_rate = 16000
        self.block_size = 1024
        self.quietwave = QuietWaveAPI(sample_rate=self.sample_rate)
        self.audio_queue = queue.Queue()
        self.output_queue = queue.Queue()
        self.processing = False
        self.recording = False
        self.noise_profile_captured = False
        
        # Audio visualization data (use 2048 samples for better visualization)
        self.time_data = np.zeros(2048)
        self.filtered_data = np.zeros(2048)
        
        # Setup UI
        self.setup_ui()
        
        # Get audio devices
        self.update_device_list()
        
    def setup_ui(self):
        """Setup the user interface"""
        # Title Frame
        title_frame = tk.Frame(self.root, bg='#2d2d30', height=80)
        title_frame.pack(fill='x', padx=10, pady=10)
        title_frame.pack_propagate(False)
        
        title_label = tk.Label(
            title_frame,
            text="🎙️ Adaptive Noise Filter",
            font=('Segoe UI', 24, 'bold'),
            bg='#2d2d30',
            fg='#00ff88'
        )
        title_label.pack(pady=10)
        
        subtitle_label = tk.Label(
            title_frame,
            text="Powered by QuietWave API",
            font=('Segoe UI', 10),
            bg='#2d2d30',
            fg='#888888'
        )
        subtitle_label.pack()
        
        # Main container
        main_container = tk.Frame(self.root, bg='#1e1e1e')
        main_container.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Left Panel - Controls
        left_panel = tk.Frame(main_container, bg='#2d2d30', width=350)
        left_panel.pack(side='left', fill='y', padx=(0, 5))
        left_panel.pack_propagate(False)
        
        self.setup_controls(left_panel)
        
        # Right Panel - Visualization
        right_panel = tk.Frame(main_container, bg='#2d2d30')
        right_panel.pack(side='right', fill='both', expand=True)
        
        self.setup_visualization(right_panel)
        
        # Status Bar
        self.setup_status_bar()
        
    def setup_controls(self, parent):
        """Setup control panel"""
        # Device Selection
        device_frame = tk.LabelFrame(
            parent,
            text="Audio Device",
            bg='#2d2d30',
            fg='#ffffff',
            font=('Segoe UI', 10, 'bold'),
            padx=10,
            pady=10
        )
        device_frame.pack(fill='x', padx=10, pady=10)
        
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(
            device_frame,
            textvariable=self.device_var,
            state='readonly',
            width=30
        )
        self.device_combo.pack(fill='x', pady=5)
        
        refresh_btn = tk.Button(
            device_frame,
            text="🔄 Refresh Devices",
            command=self.update_device_list,
            bg='#3c3c3c',
            fg='#ffffff',
            relief='flat',
            cursor='hand2'
        )
        refresh_btn.pack(fill='x', pady=5)
        
        # Filter Settings
        filter_frame = tk.LabelFrame(
            parent,
            text="Filter Settings",
            bg='#2d2d30',
            fg='#ffffff',
            font=('Segoe UI', 10, 'bold'),
            padx=10,
            pady=10
        )
        filter_frame.pack(fill='x', padx=10, pady=10)
        
        # Bandpass filter toggle
        self.use_bandpass = tk.BooleanVar(value=True)
        tk.Checkbutton(
            filter_frame,
            text="Bandpass Filter (80-8000 Hz)",
            variable=self.use_bandpass,
            bg='#2d2d30',
            fg='#ffffff',
            selectcolor='#3c3c3c',
            activebackground='#2d2d30',
            activeforeground='#ffffff'
        ).pack(anchor='w', pady=3)
        
        # Spectral subtraction toggle
        self.use_spectral = tk.BooleanVar(value=True)
        tk.Checkbutton(
            filter_frame,
            text="Spectral Subtraction",
            variable=self.use_spectral,
            bg='#2d2d30',
            fg='#ffffff',
            selectcolor='#3c3c3c',
            activebackground='#2d2d30',
            activeforeground='#ffffff'
        ).pack(anchor='w', pady=3)
        
        # Wiener filter toggle
        self.use_wiener = tk.BooleanVar(value=False)
        tk.Checkbutton(
            filter_frame,
            text="Wiener Filter",
            variable=self.use_wiener,
            bg='#2d2d30',
            fg='#ffffff',
            selectcolor='#3c3c3c',
            activebackground='#2d2d30',
            activeforeground='#ffffff'
        ).pack(anchor='w', pady=3)
        
        # Noise Profile
        noise_frame = tk.LabelFrame(
            parent,
            text="Noise Profile",
            bg='#2d2d30',
            fg='#ffffff',
            font=('Segoe UI', 10, 'bold'),
            padx=10,
            pady=10
        )
        noise_frame.pack(fill='x', padx=10, pady=10)
        
        self.noise_status_label = tk.Label(
            noise_frame,
            text="❌ Not Captured",
            bg='#2d2d30',
            fg='#ff5555',
            font=('Segoe UI', 9)
        )
        self.noise_status_label.pack(pady=5)
        
        capture_noise_btn = tk.Button(
            noise_frame,
            text="🎤 Capture Noise Profile (3s)",
            command=self.capture_noise_profile,
            bg='#007acc',
            fg='#ffffff',
            relief='flat',
            cursor='hand2',
            height=2
        )
        capture_noise_btn.pack(fill='x', pady=5)
        
        # Control Buttons
        control_frame = tk.LabelFrame(
            parent,
            text="Controls",
            bg='#2d2d30',
            fg='#ffffff',
            font=('Segoe UI', 10, 'bold'),
            padx=10,
            pady=10
        )
        control_frame.pack(fill='x', padx=10, pady=10)
        
        self.start_btn = tk.Button(
            control_frame,
            text="▶️ Start Real-Time Filtering",
            command=self.start_filtering,
            bg='#00aa00',
            fg='#ffffff',
            relief='flat',
            cursor='hand2',
            height=2,
            font=('Segoe UI', 10, 'bold')
        )
        self.start_btn.pack(fill='x', pady=5)
        
        self.stop_btn = tk.Button(
            control_frame,
            text="⏹️ Stop Filtering",
            command=self.stop_filtering,
            bg='#aa0000',
            fg='#ffffff',
            relief='flat',
            cursor='hand2',
            height=2,
            state='disabled'
        )
        self.stop_btn.pack(fill='x', pady=5)
        
        # Record Button
        record_frame = tk.LabelFrame(
            parent,
            text="Record & Save",
            bg='#2d2d30',
            fg='#ffffff',
            font=('Segoe UI', 10, 'bold'),
            padx=10,
            pady=10
        )
        record_frame.pack(fill='x', padx=10, pady=10)
        
        tk.Label(
            record_frame,
            text="Duration (seconds):",
            bg='#2d2d30',
            fg='#ffffff'
        ).pack(anchor='w', pady=3)
        
        self.duration_var = tk.StringVar(value="10")
        tk.Entry(
            record_frame,
            textvariable=self.duration_var,
            width=10
        ).pack(anchor='w', pady=3)
        
        tk.Button(
            record_frame,
            text="🔴 Record & Save",
            command=self.record_and_save,
            bg='#cc3333',
            fg='#ffffff',
            relief='flat',
            cursor='hand2',
            height=2
        ).pack(fill='x', pady=5)
        
    def setup_visualization(self, parent):
        """Setup visualization panel"""
        viz_label = tk.Label(
            parent,
            text="Real-Time Audio Visualization",
            font=('Segoe UI', 12, 'bold'),
            bg='#2d2d30',
            fg='#ffffff'
        )
        viz_label.pack(pady=10)
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(8, 6), facecolor='#2d2d30')
        
        # Input signal plot
        self.ax1 = self.fig.add_subplot(211)
        self.ax1.set_facecolor('#1e1e1e')
        self.ax1.set_title('Input Signal (with noise)', color='#ffffff', fontsize=10)
        self.ax1.set_ylabel('Amplitude', color='#ffffff')
        self.ax1.tick_params(colors='#ffffff')
        self.line1, = self.ax1.plot([], [], color='#ff5555', linewidth=0.5)
        self.ax1.set_ylim(-1, 1)
        self.ax1.grid(True, alpha=0.2, color='#ffffff')
        
        # Filtered signal plot
        self.ax2 = self.fig.add_subplot(212)
        self.ax2.set_facecolor('#1e1e1e')
        self.ax2.set_title('Filtered Signal (noise removed)', color='#ffffff', fontsize=10)
        self.ax2.set_xlabel('Samples', color='#ffffff')
        self.ax2.set_ylabel('Amplitude', color='#ffffff')
        self.ax2.tick_params(colors='#ffffff')
        self.line2, = self.ax2.plot([], [], color='#00ff88', linewidth=0.5)
        self.ax2.set_ylim(-1, 1)
        self.ax2.grid(True, alpha=0.2, color='#ffffff')
        
        self.fig.tight_layout()
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)
        
    def setup_status_bar(self):
        """Setup status bar"""
        status_frame = tk.Frame(self.root, bg='#007acc', height=30)
        status_frame.pack(fill='x', side='bottom')
        status_frame.pack_propagate(False)
        
        self.status_label = tk.Label(
            status_frame,
            text="Ready",
            bg='#007acc',
            fg='#ffffff',
            font=('Segoe UI', 9),
            anchor='w'
        )
        self.status_label.pack(side='left', padx=10)
        
    def update_status(self, message):
        """Update status bar message"""
        self.status_label.config(text=message)
        self.root.update()
        
    def update_device_list(self):
        """Update audio device list"""
        devices = sd.query_devices()
        input_devices = []
        
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                input_devices.append(f"{i}: {device['name']}")
        
        self.device_combo['values'] = input_devices
        if input_devices:
            self.device_combo.current(0)
        
    def capture_noise_profile(self):
        """Capture background noise profile"""
        self.update_status("Capturing noise profile... Stay quiet!")
        
        def capture():
            try:
                noise_sample = sd.rec(
                    int(3 * self.sample_rate),
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype='float32'
                )
                sd.wait()
                
                noise_sample = noise_sample.flatten()
                self.quietwave.build_noise_profile(noise_sample)
                
                self.noise_profile_captured = True
                self.noise_status_label.config(text="✅ Captured", fg='#00ff88')
                self.update_status("Noise profile captured successfully!")
                
                messagebox.showinfo("Success", "Noise profile captured successfully!")
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to capture noise profile:\n{e}")
                self.update_status("Error capturing noise profile")
        
        thread = threading.Thread(target=capture)
        thread.start()
        
    def audio_callback(self, indata, frames, time_info, status):
        """Callback for audio input stream"""
        if status:
            print(f"Status: {status}")
        
        self.audio_queue.put(indata.copy())
        
    def process_audio_thread(self):
        """Thread for processing audio"""
        while self.processing:
            try:
                audio_chunk = self.audio_queue.get(timeout=0.1)
                audio_chunk = audio_chunk.flatten()
                
                # Store original for visualization
                chunk_len = min(len(audio_chunk), len(self.time_data))
                self.time_data = np.roll(self.time_data, -chunk_len)
                self.time_data[-chunk_len:] = audio_chunk[:chunk_len]
                
                # Apply filtering based on settings
                filtered_chunk = self.quietwave.enhance_voice(
                    audio_chunk,
                    use_spectral=self.use_spectral.get(),
                    use_bandpass=self.use_bandpass.get(),
                    use_wiener=self.use_wiener.get()
                )
                
                # Store filtered for visualization
                filtered_len = min(len(filtered_chunk), len(self.filtered_data))
                self.filtered_data = np.roll(self.filtered_data, -filtered_len)
                self.filtered_data[-filtered_len:] = filtered_chunk[:filtered_len]
                
                # Use original chunk length for playback
                if len(filtered_chunk) != len(audio_chunk):
                    if len(filtered_chunk) > len(audio_chunk):
                        filtered_chunk = filtered_chunk[:len(audio_chunk)]
                    else:
                        # Pad if shorter
                        filtered_chunk = np.pad(filtered_chunk, (0, len(audio_chunk) - len(filtered_chunk)))
                
                self.output_queue.put(filtered_chunk)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Processing error: {e}")
                import traceback
                traceback.print_exc()
                
    def playback_audio_thread(self):
        """Thread for playing back filtered audio"""
        with sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype='float32',
            blocksize=self.block_size
        ) as stream:
            while self.processing:
                try:
                    filtered_chunk = self.output_queue.get(timeout=0.1)
                    stream.write(filtered_chunk.astype('float32'))
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"Playback error: {e}")
                    
    def update_visualization(self):
        """Update visualization plots"""
        if self.processing:
            self.line1.set_data(range(len(self.time_data)), self.time_data)
            self.ax1.set_xlim(0, len(self.time_data))
            
            self.line2.set_data(range(len(self.filtered_data)), self.filtered_data)
            self.ax2.set_xlim(0, len(self.filtered_data))
            
            self.canvas.draw()
            
        self.root.after(100, self.update_visualization)
        
    def start_filtering(self):
        """Start real-time filtering"""
        if self.processing:
            return
        
        try:
            # Get selected device
            device_str = self.device_var.get()
            if not device_str:
                messagebox.showwarning("Warning", "Please select an audio device")
                return
            
            device_id = int(device_str.split(':')[0])
            
            self.processing = True
            self.recording = True
            
            # Update UI
            self.start_btn.config(state='disabled')
            self.stop_btn.config(state='normal')
            self.update_status("🎙️ Real-time filtering active...")
            
            # Start processing thread
            self.process_thread = threading.Thread(target=self.process_audio_thread)
            self.process_thread.start()
            
            # Start playback thread
            self.playback_thread = threading.Thread(target=self.playback_audio_thread)
            self.playback_thread.start()
            
            # Start audio stream
            self.stream = sd.InputStream(
                device=device_id,
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32',
                blocksize=self.block_size,
                callback=self.audio_callback
            )
            self.stream.start()
            
            # Start visualization updates
            self.update_visualization()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start filtering:\n{e}")
            self.stop_filtering()
            
    def stop_filtering(self):
        """Stop real-time filtering"""
        self.processing = False
        self.recording = False
        
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        
        # Update UI
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.update_status("Ready")
        
    def record_and_save(self):
        """Record audio, filter it, and save to file"""
        try:
            duration = int(self.duration_var.get())
            
            if duration <= 0:
                messagebox.showwarning("Warning", "Duration must be greater than 0")
                return
            
            self.update_status(f"Recording for {duration} seconds...")
            
            def record():
                try:
                    # Record
                    audio_data = sd.rec(
                        int(duration * self.sample_rate),
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype='float32'
                    )
                    sd.wait()
                    audio_data = audio_data.flatten()
                    
                    self.update_status("Applying filters...")
                    
                    # Filter
                    filtered_audio = self.quietwave.enhance_voice(
                        audio_data,
                        use_spectral=self.use_spectral.get(),
                        use_bandpass=self.use_bandpass.get(),
                        use_wiener=self.use_wiener.get()
                    )
                    
                    # Save
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"filtered_audio_{timestamp}.wav"
                    
                    file_path = filedialog.asksaveasfilename(
                        defaultextension=".wav",
                        initialfile=filename,
                        filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
                    )
                    
                    if file_path:
                        sf.write(file_path, filtered_audio, self.sample_rate)
                        self.update_status(f"Saved to {file_path}")
                        messagebox.showinfo("Success", f"Audio saved to:\n{file_path}")
                    else:
                        self.update_status("Save cancelled")
                        
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to record:\n{e}")
                    self.update_status("Error during recording")
            
            thread = threading.Thread(target=record)
            thread.start()
            
        except ValueError:
            messagebox.showwarning("Warning", "Please enter a valid duration")
            
    def on_closing(self):
        """Handle window closing"""
        if self.processing:
            self.stop_filtering()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = NoiseFilterGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
