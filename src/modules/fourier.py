##
# fourier transform module
##

import numpy as np 
from .inout import import_sound

def stft(signal, n_fft=2048, hop=256, center=True, complex_output=False):
    x = np.asarray(signal)
    if center:
        x = np.pad(x, n_fft//2, mode="reflect" if len(x)>1 else "constant")
    if len(x)<n_fft:
        x=np.pad(x,(0,n_fft-len(x)))
    frames=np.lib.stride_tricks.sliding_window_view(x,n_fft)[::hop]
    out=np.empty((len(frames),n_fft//2+1),dtype=np.complex64 if complex_output else np.float32)
    win=np.hanning(n_fft)
    for i in range(0,len(frames),256):
        z=np.fft.rfft(frames[i:i+256]*win,axis=1)
        out[i:i+256]=z if complex_output else abs(z)
    return out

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


