# Computes the features of a 1 s clip, the same way the Arduino will do it.
# 32 features: the average log energy in 32 mel bands, minus their mean (so volume does not matter).

import numpy as np

# Settings (keep the same values in the Arduino code)
FS = 16000  # sample rate
N_FFT = 512  # samples per frame (32 ms)
HOP = 256  # step between frames, so frames overlap by half
N_BINS = N_FFT // 2 + 1  # 257 frequencies out of the FFT
N_MEL = 32  # number of bands = number of features
F_MIN, F_MAX = 40, 8000  # Hz


def mel(f):
    return 2595 * np.log10(1 + f / 700)


def hz(m):
    return 700 * (10 ** (m / 2595) - 1)


def mel_filters():
    # 32 triangles, evenly spaced on the mel scale (narrow at low pitch, wide at high pitch)
    edges = hz(np.linspace(mel(F_MIN), mel(F_MAX), N_MEL + 2))
    freqs = np.arange(N_BINS) * FS / N_FFT  # frequency of each FFT bin, 31.25 Hz apart
    filters = np.zeros((N_MEL, N_BINS))
    for m in range(N_MEL):
        low, mid, high = edges[m], edges[m + 1], edges[m + 2]
        rise = (freqs - low) / (mid - low)
        fall = (high - freqs) / (high - mid)
        filters[m] = np.maximum(0, np.minimum(rise, fall))
    return filters


FILTERS = mel_filters()  # shape (32, 257)
WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # Hann window


def features(clip, with_std=False):
    x = clip.astype(np.float32) / 32768  # int16 -> values between -1 and 1

    # Cut into 61 overlapping frames and get the power of each frequency
    n_frames = 1 + (len(x) - N_FFT) // HOP
    frames = np.stack([x[i * HOP : i * HOP + N_FFT] for i in range(n_frames)]) * WINDOW
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2  # shape (61, 257)

    # Energy in each mel band, on a log scale like our hearing
    log_mel = np.log(power @ FILTERS.T + 1e-6)  # shape (61, 32)

    mean = log_mel.mean(axis=0)  # average over time: one value per band
    out = (
        mean - mean.mean()
    )  # louder sound adds the same amount to every band, so remove it
    if with_std:
        out = np.concatenate(
            [out, log_mel.std(axis=0)]
        )  # how much each band changes over time
    return out
