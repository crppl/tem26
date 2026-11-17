import numpy as np

def moving_average(x, n):
    """Srednia krocząca (n nieparzyste) z dopełnieniem odbiciem - bez efektów brzegowych."""
    n = max(1, int(n) | 1)
    pad = min(n // 2, len(x) - 1)
    if pad < 1:
        return x.copy()
    xp = np.pad(x, pad, mode="reflect")
    k = 2 * pad + 1
    return np.convolve(xp, np.ones(k) / k, mode="valid")


def onset_envelope(X, fb, n_fft, fps, gamma=100.0, avg_s=0.5):
    """
    mag -> pasma mel -> log1p(gamma*.) -> roznica w czasie -> prostowanie -> srednia po pasmach
        -> odjecie lokalnej sredniej -> normalizacja std.
    Zwraca: env (M,), D (M, B) - flux per pasmo (przydatny do cech basu).
    """
    mag = np.abs(X) / (n_fft / 4)               # sinusoida o amplitudzie 1 -> ~1
    S = np.log1p(gamma * (mag @ fb.T))           # (M, B)
    D = np.maximum(0, np.diff(S, axis=0))
    D = np.vstack([np.zeros((1, D.shape[1])), D])
    flux = D.mean(axis=1)
    env = np.maximum(0, flux - moving_average(flux, int(avg_s * fps)))
    return env / (env.std() + 1e-9), D




def pick_peaks(env, fps, min_gap_s=0.03, delta=0.3, avg_s=0.5, pre_max_s=0.03):
    """Maksimum lokalne + prog adaptacyjny (lokalna srednia + delta) + minimalny odstep."""
    n = len(env)
    w = max(1, int(round(pre_max_s * fps)))
    win = np.lib.stride_tricks.sliding_window_view(np.pad(env, w), 2 * w + 1)
    is_max = env >= win.max(axis=1)
    thr = moving_average(env, int(avg_s * fps)) + delta
    cand = np.flatnonzero(is_max & (env > thr))
    wait = max(1, int(round(min_gap_s * fps)))
    picked = []
    for i in cand:
        if picked and i - picked[-1] < wait:
            if env[i] > env[picked[-1]]:
                picked[-1] = i
        else:
            picked.append(i)
    picked = np.array(picked, dtype=int)
    # interpolacja paraboliczna -> dokladnosc ponizej rozdzielczosci ramki
    frac = np.zeros(len(picked))
    for j, i in enumerate(picked):
        if 0 < i < n - 1:
            a, b, c = env[i - 1], env[i], env[i + 1]
            den = a - 2 * b + c
            if den < 0:
                frac[j] = np.clip(0.5 * (a - c) / den, -0.5, 0.5)
    return (picked + frac) / fps, env[picked]





def refine_onsets(x, sr, onset_t, back_s=0.005, fwd_s=0.040, win_s=0.004, hop_s=0.001):
    """
    STFT z dlugim oknem wykrywa atak z wyprzedzeniem (~N/8..N/4). Korekta: w oknie
    [t-back, t+fwd] szukamy najwiekszego skoku log-energii (okno 4 ms, krok 1 ms).
    """
    w, h = int(win_s * sr), max(1, int(hop_s * sr))
    cs = np.concatenate([[0.0], np.cumsum(x ** 2)])
    starts = np.arange(0, len(x) - w, h)
    L = np.log(cs[starts + w] - cs[starts] + 1e-9)
    dL = np.diff(L)
    out = np.empty(len(onset_t))
    for j, t in enumerate(onset_t):
        a = max(0, int((t - back_s) * sr / h))
        b = min(len(dL), int((t + fwd_s) * sr / h) + 1)
        if b <= a:
            out[j] = t
            continue
        k = a + int(dL[a:b].argmax())
        out[j] = ((k + 1) * h + 0.5 * w) / sr
    return out


def track_beats(env, fps, bpm, tightness=100.0, trim=True):
    """
    cum[i] = local[i] + max_prev( cum[prev] - tightness * ln((i-prev)/P)^2 ),
    prev z [i-2P, i-P/2]. Potem backtrace od najlepszego beatu w ostatnim okresie.
    Zwraca indeksy ramek beatow.
    """
    P = 60 * fps / bpm
    sd = max(1.0, P / 32)
    half = int(round(3 * sd))
    g = np.exp(-0.5 * (np.arange(-half, half + 1) / sd) ** 2)
    local = np.convolve(env, g, mode="same")

    lo, hi = max(1, int(round(P / 2))), max(2, int(round(2 * P)))
    pen = -tightness * np.log(np.arange(lo, hi + 1) / P) ** 2

    n = len(local)
    cum = local.copy()
    back = -np.ones(n, dtype=int)
    for i in range(lo, n):
        a, b = max(0, i - hi), i - lo
        prevs = np.arange(a, b + 1)
        vals = cum[a:b + 1] + pen[i - prevs - lo]
        j = vals.argmax()
        if vals[j] > 0:                       # w przeciwnym razie zaczynamy nowy lancuch
            cum[i] = local[i] + vals[j]
            back[i] = prevs[j]

    tail = max(1, int(P))
    last = n - tail + cum[n - tail:].argmax() if n > tail else cum.argmax()
    beats = [last]
    while back[beats[-1]] >= 0:
        beats.append(back[beats[-1]])
    beats = np.array(beats[::-1], dtype=int)

    if trim and len(beats) > 4:
        sm = np.convolve(local[beats], np.hanning(5) / np.hanning(5).sum(), mode="same")
        keep = np.flatnonzero(sm > 0.5 * np.sqrt(np.mean(sm ** 2)))
        if len(keep):
            beats = beats[keep[0]:keep[-1] + 1]
    return beats
