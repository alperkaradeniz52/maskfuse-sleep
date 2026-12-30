"""Turn the BOAS headband recordings into one .npz file per night.

Arrays (N = number of 30 s epochs):
    E   (N, 3, 3000)  EEG: HB_1, HB_2 and their difference, 0.3-35 Hz, 100 Hz
    M   (N, 6, 960)   IMU: high-pass 0.1 Hz, 32 Hz, log-compressed
    H   (N, 960)      pulse: 0.4-8 Hz, 32 Hz
    FE  (N, 22)       hand-made features (0-12 motion, 13-21 pulse)
    y   (N,)          expert consensus (0-4 = W, N1, N2, N3, REM; -1 = no valid stage)
    ai  (N,)          stage predicted by the published headband model (negative = artifact)
    hm, hp            1 if the night has motion / pulse
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

FS = 256
EPOCH = 30 * FS


def robust_scale(x):
    iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.349 + 1e-6
    return (x - np.median(x)) / iqr


def read_edf(path):
    """Read the headband (HB*) channels of an EDF file.

    Some BOAS headers have broken scaling fields. Digital values are used for those
    channels, because every signal is standardized within the night anyway.
    """
    with open(path, "rb") as f:
        head = f.read(256)
        header_bytes, n_signals = int(head[184:192]), int(head[252:256])
        raw = f.read(n_signals * 256)
        fields, offset = [], 0
        for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
            fields.append([raw[offset + i * width: offset + (i + 1) * width].decode("latin1").strip()
                           for i in range(n_signals)])
            offset += n_signals * width
        f.seek(header_bytes)
        data = np.frombuffer(f.read(), "<i2")
    per_record = [int(v) for v in fields[8]]
    n_records = len(data) // sum(per_record)
    data = data[: n_records * sum(per_record)].reshape(n_records, -1)
    start = np.r_[0, np.cumsum(per_record)]

    def number(v):
        try:
            return float(v)
        except ValueError:
            return np.nan

    out = {}
    for i, label in enumerate(fields[0]):
        if not label.startswith("HB"):
            continue
        phys_min, phys_max, dig_min, dig_max = (number(fields[k][i]) for k in (3, 4, 5, 6))
        gain = (phys_max - phys_min) / (dig_max - dig_min) if dig_max != dig_min else np.nan
        if not np.isfinite(gain) or gain == 0:
            gain, phys_min, dig_min = 1.0, 0.0, 0.0
        x = data[:, start[i]: start[i + 1]].ravel().astype(np.float64)
        out[label] = (x - dig_min) * gain + phys_min
    return out


def _fit(x, n_epochs):
    n = n_epochs * EPOCH
    return np.pad(x[:n], (0, max(0, n - len(x))))


def _breathing(spectrum, freqs):
    """Dominant frequency and prominence of the 0.13-0.5 Hz band."""
    band = (freqs >= 0.13) & (freqs <= 0.5)
    s = spectrum[:, band]
    return freqs[band][s.argmax(1)] * 5, s.max(1) / (s.mean(1) + 1e-12)


def prepare_eeg(ch1, ch2):
    x = np.stack([ch1, ch2])
    n = x.shape[1] // EPOCH
    x = np.r_[x, x[:1] - x[1:2]]
    x = sosfiltfilt(butter(4, [0.3, 35], "band", fs=FS, output="sos"), x, axis=1)
    x = resample_poly(x, 25, 64, axis=1)[:, : n * 3000]
    x = np.stack([np.clip(robust_scale(c), -20, 20) for c in x])
    return x.reshape(3, n, 3000).transpose(1, 0, 2).astype(np.float16)


def prepare_imu(imu, feats):
    """imu: (6, samples) at 256 Hz. Fills feats[:, 0:13] and returns the network input."""
    n = imu.shape[1] // EPOCH
    x32 = resample_poly(imu, 1, 8, axis=1)[:, : n * 960]
    gravity = x32[:3].reshape(3, n, 960).mean(2).T
    w = sosfiltfilt(butter(2, 0.1, "high", fs=32, output="sos"), x32, axis=1)
    net = np.stack([np.clip(robust_scale(c), -30, 30) for c in w])
    net = (np.sign(net) * np.log1p(np.abs(net))).reshape(6, n, 960).transpose(1, 0, 2).astype(np.float16)

    w = w.reshape(6, n, 960)
    activity = np.log(w.std(2).T + 1e-5)
    feats[:, :6] = activity - np.median(activity, 0)            # activity per axis
    feats[:, 6:9] = gravity - np.median(gravity, 0)             # head orientation
    large = activity.mean(1) > np.median(activity.mean(1)) + 1.5
    since, count = np.zeros(n), 0
    for i in range(n):
        count = 0 if large[i] else count + 1
        since[i] = count
    feats[:, 9] = np.log1p(since) / 3                           # time since last large movement
    feats[:, 10] = np.r_[0, np.linalg.norm(np.diff(gravity, axis=0), axis=1)]  # change of orientation
    freqs = np.fft.rfftfreq(960, 1 / 32)
    spec = (np.abs(np.fft.rfft(w * np.hanning(960), axis=2)) ** 2).sum(0)
    feats[:, 11], prominence = _breathing(spec, freqs)
    feats[:, 12] = np.log(prominence)
    return net


def prepare_pulse(pulse, feats):
    """pulse: (samples,) at 256 Hz. Fills feats[:, 13:22] and returns the network input."""
    n = len(pulse) // EPOCH
    x = resample_poly(pulse, 1, 8)[: n * 960]
    q = np.clip(robust_scale(sosfiltfilt(butter(2, [0.4, 8], "band", fs=32, output="sos"), x)), -10, 10)
    z = q.reshape(n, 960)

    freqs = np.fft.rfftfreq(3840, 1 / 32)
    spec = np.abs(np.fft.rfft(z * np.hanning(960), 3840, axis=1)) ** 2
    band = (freqs >= 0.65) & (freqs <= 1.9)
    rate = freqs[band][spec[:, band].argmax(1)]
    clarity = spec[:, band].max(1) / (spec[:, band].sum(1) + 1e-9)

    peaks, _ = find_peaks(q, distance=14, prominence=0.5)
    ibi, epoch_of = np.diff(peaks) / 32, peaks[1:] // 960
    median_ibi = np.median(ibi) if len(ibi) else 1
    for i in range(n):
        v = ibi[epoch_of == i]
        v = v[(v > 0.45) & (v < 1.7)]
        if len(v) > 8:                                          # interval, two HRV measures, beat count
            feats[i, 13:17] = [(v.mean() - median_ibi) * 5, np.log(v.std() + 1e-3) + 3,
                               np.log(np.sqrt((np.diff(v) ** 2).mean()) + 1e-3) + 3, len(v) / 30]
    feats[:, 17] = (rate - np.median(rate)) * 5
    feats[:, 18] = clarity * 5
    amplitude = np.log(z.std(1) + 1e-3)
    feats[:, 19] = amplitude - np.median(amplitude)

    slow = resample_poly(pulse, 1, 64)[: n * 120].reshape(n, 120)
    slow = slow - slow.mean(1, keepdims=True)
    spec = np.abs(np.fft.rfft(slow * np.hanning(120), axis=1)) ** 2
    feats[:, 20], prominence = _breathing(spec, np.fft.rfftfreq(120, 1 / 4))
    feats[:, 21] = np.log(prominence + 1e-9)
    return z.astype(np.float16)


def load_labels(root, sub):
    """Expert consensus (invalid = -1) and stages of the published headband model."""
    base = os.path.join(root, sub, "eeg", f"{sub}_task-Sleep_acq-")
    y = pd.read_csv(base + "psg_events.tsv", sep="\t").stage_hum.values.copy()
    y[(y < 0) | (y > 4)] = -1
    return y, pd.read_csv(base + "headband_events.tsv", sep="\t").stage_ai.values


def process_night(root, sub, out_dir):
    y, ai = load_labels(root, sub)
    signals = read_edf(os.path.join(root, sub, "eeg", f"{sub}_task-Sleep_acq-headband_eeg.edf"))
    n = len(y)

    def get(name):
        return _fit(np.nan_to_num(signals[name]), n)

    feats = np.zeros((n, 22), np.float32)
    imu, pulse = np.zeros((n, 6, 960), np.float16), np.zeros((n, 960), np.float16)
    has_imu, has_pulse = int("HB_IMU_1" in signals), int("HB_PULSE" in signals)
    eeg = prepare_eeg(get("HB_1"), get("HB_2"))
    if has_imu:
        imu = prepare_imu(np.stack([get(f"HB_IMU_{k}") for k in range(1, 7)]), feats)
    if has_pulse:
        pulse = prepare_pulse(get("HB_PULSE"), feats)
    np.savez(os.path.join(out_dir, f"{sub}.npz"), E=eeg, M=imu, H=pulse,
             FE=np.clip(np.nan_to_num(feats), -10, 10), hm=has_imu, hp=has_pulse, y=y, ai=ai)
    return sub, n, has_imu, has_pulse
