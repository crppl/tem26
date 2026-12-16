import numpy as np
import wave
import soundfile as sf
from os import path as ospath
from pathlib import Path
from typing import overload, List


@overload
def import_sound(path:Path) -> List:
    spath = path.absolute();
    return import_sound(spath)

def import_sound(path:str) -> List:
    
    if not ospath.exists(path):
        raise FileNotFoundError("Specified file has not been found.")

    if ospath.isdir(path):
        raise IsADirectoryError("Provided path leads to directory.")

    ext = ospath.splitext(path)[1].lower().lstrip(".")

    if not ext  in ('wav', 'mp3'):
        raise FileExistsError("Provided file has the wrong extension.")
    
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    
    return x - x.mean(), sr

def write_wav(path, x, sr):
    y = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((y * 32767).astype("<i2").tobytes())



def resample(x, sr, target):
    """Filtr dolnoprzepustowy (okno sinc*Hamming) + interpolacja liniowa."""
    if sr == target:
        return x
    if target < sr:
        fc = 0.45 * target / sr
        m = np.arange(-128, 129)
        h = 2 * fc * np.sinc(2 * fc * m) * np.hamming(257)
        x = fft_convolve_same(x, h / h.sum())
    n = int(len(x) * target / sr)
    return np.interp(np.arange(n) * sr / target, np.arange(len(x)), x)



def fft_convolve_same(x, h):
    n = len(x) + len(h) - 1
    nfft = 1 << (n - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)[:n]
    s = (len(h) - 1) // 2
    return y[s:s + len(x)]


def import_channels(path):
    if ospath.splitext(path)[1].lower() not in ('.wav','.mp3'):
        raise ValueError('Obsługiwane formaty: WAV i MP3')
    x,sr=sf.read(path,dtype='float64',always_2d=True)
    if len(x)<2: raise ValueError('Za krótki plik audio')
    return x-x.mean(axis=0),sr
