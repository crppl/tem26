##
# fourier transform module
##

import numpy as np 
from .inout import import_sound

def stft(signal, n_fft:int = 2048, hop:int = 256, center=True):
    win = np.hanning(n_fft)
    if center:
        x = np.pad(signal, n_fft // 2, mode="reflect")
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return np.abs(np.fft.rfft(x[idx] * win, axis=1))   

#transf częst <=> skala melodyczna
def hz2mel(freq):
    return 2595 * np.log10(1 + freq/700)

def mel2hz(mel):
    return 700 * (10 ** (mel/2595) -1)

def mel_filterbank(sr, n_fft, n_mels=40, fmin=30.0):
    """Trojkatne filtry mel, kazdy znormalizowany do sumy 1 (srednia wazona amplitud)."""
    
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(sr / 2), n_mels + 2))
    
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)

    fb = np.zeros((n_mels, len(freqs)))
    
    for i in range(n_mels):
        lo, c, hi = pts[i:i + 3]
        fb[i] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
    
    fb /= np.maximum(fb.sum(axis=1, keepdims=True), 1e-9)
    return fb, pts[1:-1]


