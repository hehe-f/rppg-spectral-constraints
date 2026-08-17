"""The post processing files for caluclating heart rate using FFT or peak detection.
The file also  includes helper funcs such as detrend, power2db etc.
"""

import numpy as np
import scipy
import scipy.io
from scipy.signal import butter
from scipy.sparse import spdiags
from copy import deepcopy


def _bandpass_filter(sig, fs, low_hz=0.7, high_hz=3.0, order=1):
    """Bandpass filter for physiological band (default ~42-180 bpm)."""
    if sig is None:
        return sig
    sig = np.asarray(sig).reshape(-1)
    if sig.size < 10:
        return sig
    nyq = fs / 2.0
    low = max(1e-6, float(low_hz) / nyq)
    high = min(0.999, float(high_hz) / nyq)
    if not (0 < low < high < 1):
        return sig
    b, a = butter(order, [low, high], btype='bandpass')
    return scipy.signal.filtfilt(b, a, np.double(sig))


def _detect_ppg_peaks(ppg_signal, fs, min_bpm=40, max_bpm=200):
    """Detect peaks in a (preprocessed) PPG-like waveform."""
    x = np.asarray(ppg_signal).reshape(-1)
    if x.size < 10:
        return np.array([], dtype=int)
    x = x - np.mean(x)
    std = float(np.std(x))
    if std > 0:
        x = x / std

    # distance in samples (max_bpm -> min distance)
    min_dist = int(max(1, (60.0 / float(max_bpm)) * fs))
    # mild prominence threshold; adaptive to signal
    prom = 0.25
    peaks, _ = scipy.signal.find_peaks(x, distance=min_dist, prominence=prom)
    # Remove obviously too-frequent peaks if any
    if peaks.size >= 2:
        rr = np.diff(peaks) / float(fs)
        rr_min = 60.0 / float(max_bpm)
        rr_max = 60.0 / float(min_bpm)
        mask = (rr >= rr_min) & (rr <= rr_max)
        if np.any(mask):
            keep = np.zeros(peaks.size, dtype=bool)
            keep[0] = True
            keep[1:] = mask
            peaks = peaks[keep]
    return peaks.astype(int)


def extract_ibi_series(ppg_signal, fs, diff_flag=True, band_low=0.7, band_high=3.0):
    """Extract an IBI time series from a predicted/GT PPG signal.

    Returns:
      t_mid (N,): time (s) at interval midpoints
      ibi (N,): inter-beat intervals in seconds
      peaks (N+1,): peak sample indices
    """
    x = np.asarray(ppg_signal).reshape(-1)
    if x.size < 10:
        return np.array([]), np.array([]), np.array([], dtype=int)

    if diff_flag:
        x = _detrend(np.cumsum(x), 100)
    else:
        x = _detrend(x, 100)

    x = _bandpass_filter(x, fs=fs, low_hz=band_low, high_hz=band_high, order=1)
    peaks = _detect_ppg_peaks(x, fs=fs)
    if peaks.size < 2:
        return np.array([]), np.array([]), peaks

    ibi = np.diff(peaks).astype(np.float32) / float(fs)
    t_mid = (peaks[:-1].astype(np.float32) + peaks[1:].astype(np.float32)) / (2.0 * float(fs))
    return t_mid, ibi, peaks


def ibi_error_metrics(pred_signal, gt_signal, fs, diff_flag=True, band_low=0.7, band_high=3.0, grid_step_sec=0.25):
    """Compute IBI MAE/RMSE by interpolating IBI series onto a shared time grid."""
    t_p, ibi_p, _ = extract_ibi_series(pred_signal, fs=fs, diff_flag=diff_flag, band_low=band_low, band_high=band_high)
    t_g, ibi_g, _ = extract_ibi_series(gt_signal, fs=fs, diff_flag=diff_flag, band_low=band_low, band_high=band_high)
    if t_p.size < 2 or t_g.size < 2:
        return {"ibi_mae": np.nan, "ibi_rmse": np.nan, "n": 0}

    t0 = max(float(t_p[0]), float(t_g[0]))
    t1 = min(float(t_p[-1]), float(t_g[-1]))
    if t1 <= t0:
        return {"ibi_mae": np.nan, "ibi_rmse": np.nan, "n": 0}

    step = float(grid_step_sec)
    if step <= 0:
        step = 0.25
    grid = np.arange(t0, t1 + 1e-6, step, dtype=np.float32)
    if grid.size < 2:
        return {"ibi_mae": np.nan, "ibi_rmse": np.nan, "n": 0}

    ibi_p_i = np.interp(grid, t_p.astype(np.float32), ibi_p.astype(np.float32))
    ibi_g_i = np.interp(grid, t_g.astype(np.float32), ibi_g.astype(np.float32))
    err = ibi_p_i - ibi_g_i
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {"ibi_mae": mae, "ibi_rmse": rmse, "n": int(grid.size)}


def reliability_band_energy(pred_signal, fs, diff_flag=True, band_low=0.7, band_high=3.0):
    """Simple reliability score in [0,1] based on fraction of energy inside the physiological band."""
    x = np.asarray(pred_signal).reshape(-1)
    if x.size < 10:
        return np.nan
    if diff_flag:
        x = _detrend(np.cumsum(x), 100)
    else:
        x = _detrend(x, 100)

    x = x - np.mean(x)
    n = x.size
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    spec = np.fft.rfft(x)
    pxx = (np.abs(spec) ** 2).astype(np.float64)
    total = float(np.sum(pxx)) + 1e-12
    mask = (freqs >= float(band_low)) & (freqs <= float(band_high))
    inside = float(np.sum(pxx[mask]))
    score = inside / total
    return float(np.clip(score, 0.0, 1.0))

def _next_power_of_2(x):
    """Calculate the nearest power of 2."""
    return 1 if x == 0 else 2 ** (x - 1).bit_length()

def _detrend(input_signal, lambda_value):
    """Detrend PPG signal."""
    signal_length = input_signal.shape[0]
    # observation matrix
    H = np.identity(signal_length)
    ones = np.ones(signal_length)
    minus_twos = -2 * np.ones(signal_length)
    diags_data = np.array([ones, minus_twos, ones])
    diags_index = np.array([0, 1, 2])
    D = spdiags(diags_data, diags_index,
                (signal_length - 2), signal_length).toarray()
    detrended_signal = np.dot(
        (H - np.linalg.inv(H + (lambda_value ** 2) * np.dot(D.T, D))), input_signal)
    return detrended_signal

def power2db(mag):
    """Convert power to db."""
    return 10 * np.log10(mag)

def _calculate_fft_hr(ppg_signal, fs=60, low_pass=0.75, high_pass=2.5):
    """Calculate heart rate based on PPG using Fast Fourier transform (FFT)."""
    ppg_signal = np.expand_dims(ppg_signal, 0)
    N = _next_power_of_2(ppg_signal.shape[1])
    f_ppg, pxx_ppg = scipy.signal.periodogram(ppg_signal, fs=fs, nfft=N, detrend=False)
    fmask_ppg = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass))
    mask_ppg = np.take(f_ppg, fmask_ppg)
    mask_pxx = np.take(pxx_ppg, fmask_ppg)
    fft_hr = np.take(mask_ppg, np.argmax(mask_pxx, 0))[0] * 60
    return fft_hr

def _calculate_peak_hr(ppg_signal, fs):
    """Calculate heart rate based on PPG using peak detection."""
    ppg_peaks, _ = scipy.signal.find_peaks(ppg_signal)
    hr_peak = 60 / (np.mean(np.diff(ppg_peaks)) / fs)
    return hr_peak

def _compute_macc(pred_signal, gt_signal):
    """Calculate maximum amplitude of cross correlation (MACC) by computing correlation at all time lags.
        Args:
            pred_ppg_signal(np.array): predicted PPG signal 
            label_ppg_signal(np.array): ground truth, label PPG signal
        Returns:
            MACC(float): Maximum Amplitude of Cross-Correlation
    """
    pred = deepcopy(pred_signal)
    gt = deepcopy(gt_signal)
    pred = np.squeeze(pred)
    gt = np.squeeze(gt)
    min_len = np.min((len(pred), len(gt)))
    pred = pred[:min_len]
    gt = gt[:min_len]
    lags = np.arange(0, len(pred)-1, 1)
    tlcc_list = []
    for lag in lags:
        cross_corr = np.abs(np.corrcoef(
            pred, np.roll(gt, lag))[0][1])
        tlcc_list.append(cross_corr)
    macc = max(tlcc_list)
    return macc

def _calculate_SNR(pred_ppg_signal, hr_label, fs=30, low_pass=0.75, high_pass=2.5):
    """Calculate SNR as the ratio of the area under the curve of the frequency spectrum around the first and second harmonics 
        of the ground truth HR frequency to the area under the curve of the remainder of the frequency spectrum, from 0.75 Hz
        to 2.5 Hz. 

        Args:
            pred_ppg_signal(np.array): predicted PPG signal 
            label_ppg_signal(np.array): ground truth, label PPG signal
            fs(int or float): sampling rate of the video
        Returns:
            SNR(float): Signal-to-Noise Ratio
    """
    # Get the first and second harmonics of the ground truth HR in Hz
    first_harmonic_freq = hr_label / 60
    second_harmonic_freq = 2 * first_harmonic_freq
    deviation = 6 / 60  # 6 beats/min converted to Hz (1 Hz = 60 beats/min)

    # Calculate FFT
    pred_ppg_signal = np.expand_dims(pred_ppg_signal, 0)
    N = _next_power_of_2(pred_ppg_signal.shape[1])
    f_ppg, pxx_ppg = scipy.signal.periodogram(pred_ppg_signal, fs=fs, nfft=N, detrend=False)

    # Calculate the indices corresponding to the frequency ranges
    idx_harmonic1 = np.argwhere((f_ppg >= (first_harmonic_freq - deviation)) & (f_ppg <= (first_harmonic_freq + deviation)))
    idx_harmonic2 = np.argwhere((f_ppg >= (second_harmonic_freq - deviation)) & (f_ppg <= (second_harmonic_freq + deviation)))
    idx_remainder = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass) \
     & ~((f_ppg >= (first_harmonic_freq - deviation)) & (f_ppg <= (first_harmonic_freq + deviation))) \
     & ~((f_ppg >= (second_harmonic_freq - deviation)) & (f_ppg <= (second_harmonic_freq + deviation))))

    # Select the corresponding values from the periodogram
    pxx_ppg = np.squeeze(pxx_ppg)
    pxx_harmonic1 = pxx_ppg[idx_harmonic1]
    pxx_harmonic2 = pxx_ppg[idx_harmonic2]
    pxx_remainder = pxx_ppg[idx_remainder]

    # Calculate the signal power
    signal_power_hm1 = np.sum(pxx_harmonic1**2)
    signal_power_hm2 = np.sum(pxx_harmonic2**2)
    signal_power_rem = np.sum(pxx_remainder**2)

    # Calculate the SNR as the ratio of the areas
    if not signal_power_rem == 0: # catches divide by 0 runtime warning 
        SNR = power2db((signal_power_hm1 + signal_power_hm2) / signal_power_rem)
    else:
        SNR = 0
    return SNR

def calculate_metric_per_video(predictions, labels, fs=30, diff_flag=True, use_bandpass=True, hr_method='FFT'):
    """Calculate video-level HR and SNR"""
    if diff_flag:  # if the predictions and labels are 1st derivative of PPG signal.
        predictions = _detrend(np.cumsum(predictions), 100)
        labels = _detrend(np.cumsum(labels), 100)
    else:
        predictions = _detrend(predictions, 100)
        labels = _detrend(labels, 100)
    if use_bandpass:
        # bandpass filter between [0.75, 2.5] Hz
        # equals [45, 150] beats per min
        [b, a] = butter(1, [0.75 / fs * 2, 2.5 / fs * 2], btype='bandpass')
        predictions = scipy.signal.filtfilt(b, a, np.double(predictions))
        labels = scipy.signal.filtfilt(b, a, np.double(labels))
    
    macc = _compute_macc(predictions, labels)

    if hr_method == 'FFT':
        hr_pred = _calculate_fft_hr(predictions, fs=fs)
        hr_label = _calculate_fft_hr(labels, fs=fs)
    elif hr_method == 'Peak':
        hr_pred = _calculate_peak_hr(predictions, fs=fs)
        hr_label = _calculate_peak_hr(labels, fs=fs)
    else:
        raise ValueError('Please use FFT or Peak to calculate your HR.')
    SNR = _calculate_SNR(predictions, hr_label, fs=fs)
    return hr_label, hr_pred, SNR, macc


def calculate_hr_per_video(predictions, labels, fs=30, diff_flag=True,
                           use_bandpass=True, hr_method='FFT'):
    """Calculate only GT/predicted HR with the standard evaluation protocol.

    This intentionally mirrors ``calculate_metric_per_video`` while skipping
    MACC and SNR, which are unnecessary and expensive during validation model
    selection.
    """
    predictions = np.asarray(predictions).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if diff_flag:
        predictions = _detrend(np.cumsum(predictions), 100)
        labels = _detrend(np.cumsum(labels), 100)
    else:
        predictions = _detrend(predictions, 100)
        labels = _detrend(labels, 100)
    if use_bandpass:
        [b, a] = butter(1, [0.75 / fs * 2, 2.5 / fs * 2], btype='bandpass')
        predictions = scipy.signal.filtfilt(b, a, np.double(predictions))
        labels = scipy.signal.filtfilt(b, a, np.double(labels))

    if hr_method == 'FFT':
        hr_pred = _calculate_fft_hr(predictions, fs=fs)
        hr_label = _calculate_fft_hr(labels, fs=fs)
    elif hr_method == 'Peak':
        hr_pred = _calculate_peak_hr(predictions, fs=fs)
        hr_label = _calculate_peak_hr(labels, fs=fs)
    else:
        raise ValueError('Please use FFT or Peak to calculate your HR.')
    return hr_label, hr_pred
