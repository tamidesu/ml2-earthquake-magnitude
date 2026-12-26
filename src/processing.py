from scipy.signal import butter, sosfilt

from select_stead import SAMPLES_BEFORE_P

SAMPLE_RATE = 100
BAND_HZ = (1, 15)
NOISE_SAMPLES = SAMPLES_BEFORE_P - 50


def causal_bandpass(signal):
    return sosfilt(butter(4, BAND_HZ, 'bandpass', fs=SAMPLE_RATE, output='sos'), signal)


def ground_velocity(counts, sensitivity, seconds_after_p):
    """Counts start 4 s before P, one record per row. Returns band-limited velocity in m/s."""
    counts = counts[:, :SAMPLES_BEFORE_P + round(seconds_after_p * SAMPLE_RATE)].astype(float)
    noise_mean = counts[:, :NOISE_SAMPLES].mean(axis=1, keepdims=True)
    return causal_bandpass((counts - noise_mean) / sensitivity[:, None])
