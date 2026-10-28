##
# fourier transform module
##

import numpy as np 
from inout import import_sound

def stft(signal, n_fft:int = 2048, hop:int = 256):
    win = np.hanning(n_fft)
    n_frames = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return np.abs(np.fft.rfft(x[idx] * win, axis=1))   


