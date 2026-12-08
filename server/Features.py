"""
Features.py  -  feature lists and the spectrum band features used for training and live prediction

The ESP32 already computes 7 time-domain features plus 3 FFT / waveform-shape scalars every second.
On top of those, the PC turns the 0-500 Hz current spectrum (from /api/pcfeed) into a few band
features. Everything is relative to the 60 Hz line component, so it does not depend on load size
or calibration.

    sb_sub    10-40 Hz   non-harmonic energy below the line (shaft-rate / lower sidebands, f - fr)
    sb_near   40-80 Hz   non-harmonic energy next to the line (close sidebands, eccentricity)
    sb_mid    80-170 Hz  non-harmonic energy between 1st and 3rd harmonic (f + fr, 2f +/- fr)
    hf_noise  170-500 Hz non-harmonic broadband (bearing / airflow turbulence)
    h2, h3, h5            2nd / 3rd / 5th harmonic amplitude

Pure Python (no numpy), so MotorLogger.py works without extra packages.
"""
import math

# Time-domain + Goertzel features computed on the ESP32 (the original set)
BASE_FEATURES = ["irms_A", "power_W", "pf", "crest", "thd", "sideband", "ripple"]
# FFT / waveform-shape scalars computed on the ESP32 (new firmware)
#   spk_Hz is logged but not used: when there is no clear peak its value jumps around at random.
#   ipk_A is logged but not used: it is just irms_A * crest.
FFT_SCALARS = ["asym", "noise_rel", "spk_rel"]
# Band features computed on the PC from the logged spectrum
SPEC_FEATURES = ["sb_sub", "sb_near", "sb_mid", "hf_noise", "h2", "h3", "h5"]

FEATURE_SETS = {
    "base": BASE_FEATURES,
    "base+fft": BASE_FEATURES + FFT_SCALARS,
    "all": BASE_FEATURES + FFT_SCALARS + SPEC_FEATURES,
}
DEFAULT_SET = "all"

# Same settings as the ESP32's analyzeSpectrum()
EXCL_BINS = 4            # bins ignored either side of each mains harmonic (Hann leakage)
MIN_FUND_A = 0.02        # below this the spectrum is not meaningful (motor off)
HANN_NBW = 1.5           # Hann window noise bandwidth in bins

BANDS = {                # name: (low Hz, high Hz)
    "sb_sub": (10.0, 40.0),
    "sb_near": (40.0, 80.0),
    "sb_mid": (80.0, 170.0),
    "hf_noise": (170.0, 500.0),
}
HARMONICS = {"h2": 2, "h3": 3, "h5": 5}


def spectrum_features(amp, df, fund, fund_hz):
    """amp: A rms per bin (bin k at k*df Hz). Returns {feature: value}, NaN if the spectrum is not usable."""
    out = {k: float("nan") for k in SPEC_FEATURES}
    if not amp or not df or df <= 0 or not fund or fund < MIN_FUND_A:
        return out
    f1 = fund_hz if fund_hz and 40.0 <= fund_hz <= 70.0 else 60.0
    n = len(amp)

    def near_harmonic(f):
        h = int(f / f1 + 0.5)
        return h >= 1 and abs(f - h * f1) <= EXCL_BINS * df

    for name, (lo, hi) in BANDS.items():
        acc = 0.0
        for k in range(max(1, math.ceil(lo / df)), n):
            f = k * df
            if f > hi:
                break
            if not near_harmonic(f):
                acc += amp[k] * amp[k]
        out[name] = math.sqrt(acc / HANN_NBW) / fund

    for name, h in HARMONICS.items():
        kc = int(round(h * f1 / df))
        win = [amp[k] for k in range(kc - 2, kc + 3) if 1 <= k < n]
        out[name] = (max(win) / fund) if win else float("nan")
    return out
