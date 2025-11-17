import os
import sys

# Add project root to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../.."))
sys.path.append(project_root)

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from evaluation.post_process import _calculate_fft_hr, _calculate_peak_hr, _calculate_SNR
import seaborn as sns

def plot_time_freq_comparison(ppg_signal, fs=30):
    """Plot time domain and frequency domain comparison of FFT and peak detection methods."""
    # Time domain plot
    plt.figure(figsize=(15, 10))
    
    # Plot original signal and detected peaks
    plt.subplot(2, 1, 1)
    plt.plot(ppg_signal, label='PPG Signal')
    peaks, _ = signal.find_peaks(ppg_signal)
    plt.plot(peaks, ppg_signal[peaks], "x", label='Detected Peaks')
    plt.title('Time Domain Analysis')
    plt.xlabel('Sample')
    plt.ylabel('Amplitude')
    plt.legend()
    
    # Frequency domain plot
    plt.subplot(2, 1, 2)
    N = len(ppg_signal)
    f_ppg, pxx_ppg = signal.periodogram(ppg_signal, fs=fs, nfft=N, detrend=False)
    plt.plot(f_ppg * 60, pxx_ppg, label='FFT Spectrum')  # Convert Hz to BPM
    
    # Calculate HR using both methods
    hr_fft = _calculate_fft_hr(ppg_signal, fs=fs)
    hr_peak = _calculate_peak_hr(ppg_signal, fs)
    
    # Plot vertical lines at estimated heart rates
    plt.axvline(x=hr_fft, color='r', linestyle='--', label=f'FFT HR: {hr_fft:.1f} BPM')
    plt.axvline(x=hr_peak, color='g', linestyle='--', label=f'Peak HR: {hr_peak:.1f} BPM')
    
    plt.title('Frequency Domain Analysis')
    plt.xlabel('Frequency (BPM)')
    plt.ylabel('Power')
    plt.legend()
    plt.tight_layout()
    
def plot_snr_comparison(predictions, labels, fs=30):
    """Plot SNR vs estimation error for both methods."""
    snr_values = []
    fft_errors = []
    peak_errors = []
    
    for pred, label in zip(predictions, labels):
        # Calculate SNR
        hr_label = _calculate_fft_hr(label, fs=fs)  # Using FFT HR as ground truth
        snr = _calculate_SNR(pred, hr_label, fs=fs)
        
        # Calculate HR using both methods
        hr_fft = _calculate_fft_hr(pred, fs=fs)
        hr_peak = _calculate_peak_hr(pred, fs)
        
        # Store results
        snr_values.append(snr)
        fft_errors.append(abs(hr_fft - hr_label))
        peak_errors.append(abs(hr_peak - hr_label))
    
    plt.figure(figsize=(10, 6))
    plt.scatter(snr_values, fft_errors, alpha=0.5, label='FFT Method')
    plt.scatter(snr_values, peak_errors, alpha=0.5, label='Peak Detection')
    
    # Add trend lines
    z_fft = np.polyfit(snr_values, fft_errors, 1)
    z_peak = np.polyfit(snr_values, peak_errors, 1)
    p_fft = np.poly1d(z_fft)
    p_peak = np.poly1d(z_peak)
    
    plt.plot(snr_values, p_fft(snr_values), "--", color='blue')
    plt.plot(snr_values, p_peak(snr_values), "--", color='orange')
    
    plt.title('SNR vs Estimation Error')
    plt.xlabel('SNR (dB)')
    plt.ylabel('Absolute Error (BPM)')
    plt.legend()
    
def plot_temporal_comparison(predictions, labels, fs=30, window_size=300):
    """Plot temporal comparison of HR estimation methods."""
    times = np.arange(len(predictions)) / fs  # Convert to seconds
    
    # Calculate HR in sliding windows
    fft_hrs = []
    peak_hrs = []
    gt_hrs = []
    
    for i in range(0, len(predictions), window_size):
        pred_window = predictions[i:i+window_size]
        label_window = labels[i:i+window_size]
        
        if len(pred_window) < window_size:
            continue
            
        fft_hrs.append(_calculate_fft_hr(pred_window, fs=fs))
        peak_hrs.append(_calculate_peak_hr(pred_window, fs))
        gt_hrs.append(_calculate_fft_hr(label_window, fs=fs))
    
    window_times = np.arange(len(fft_hrs)) * window_size / fs
    
    plt.figure(figsize=(12, 6))
    plt.plot(window_times, gt_hrs, 'k-', label='Ground Truth')
    plt.plot(window_times, fft_hrs, 'b-', label='FFT Method')
    plt.plot(window_times, peak_hrs, 'r-', label='Peak Detection')
    
    plt.title('Temporal Comparison of HR Estimation Methods')
    plt.xlabel('Time (s)')
    plt.ylabel('Heart Rate (BPM)')
    plt.legend()
    plt.grid(True) 