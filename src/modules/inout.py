##
#
# Input reader & output saver
# 
## 

import numpy as np
import wave
from os import path as ospath
from pathlib import Path
from typing import overload, List

@overload
def import_sound(path:Path) -> List:
    spath = path.absolute();
    return import_sound(spath)

def import_sound(path:str) -> List:
    
    if not ospath.exists(path = path):
        raise FileNotFoundError("Specified file has not been found.")

    if ospath.isdir(path=path):
        raise IsADirectoryError("Provided path leads to directory.")

    if not path.rsplit(".", 1)[1] in ('wav', 'mp3'):
        raise FileExistsError("Provided file has the wrong extension.")

    with wave.open(path) as wv:
        sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if sw == 1: x -= 128
    x /= np.iinfo(dtype).max if sw > 1 else 128
    x = x.reshape(-1, ch).mean(axis=1)
    return x - x.mean(), sr


