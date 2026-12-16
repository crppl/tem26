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


def smooth_spectrum(M, fps, tau=0.5):
    """Lokalny poziom odniesienia każdego pasma mel (EMA)."""
    M = np.asarray(M, dtype=float)
    if fps <= 0 or tau <= 0:
        raise ValueError("fps oraz tau muszą być dodatnie.")
    if len(M) == 0:
        return M.copy()
    alpha = -np.expm1(-1.0 / (fps * tau))
    B = np.empty_like(M)
    B[0] = M[0]
    for t in range(1, len(M)):
        B[t] = (1.0 - alpha) * B[t - 1] + alpha * M[t]
    return B


def normalize_envelope(flux, fps, avg_s=0.5):
    """Odejmuje lokalną średnią i normalizuje obwiednię przez std."""
    if len(flux) == 0:
        return flux.copy()
    env = np.maximum(0, flux - moving_average(flux, int(avg_s * fps)))
    return env / (env.std() + 1e-9)


def moving_median_mad(x, n):
    """Lokalna mediana i MAD w tym samym oknie czasowym."""
    x = np.asarray(x, dtype=float)
    if not len(x):
        return x.copy(), x.copy()
    pad = min(max(1, int(n) | 1) // 2, len(x) - 1)
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, pad, mode="reflect"), 2 * pad + 1)
    median = np.median(windows, axis=1)
    mad = np.median(np.abs(windows - median[:, None]), axis=1)
    return median, mad


def spectral_activity_mask(mag, M, B, fps, eps, silence_db=-65.0,
                           noise_s=0.5, noise_mad=1.0, novelty_min=0.005):
    """Bramka ciszy i lokalnej zmienności surowego widma mel.

    Poziom ciszy jest względny wobec szczytu RMS ramek nagrania.
    Zmiana widma musi przewyższać lokalne tło zmian.
    """
    if not len(M):
        return np.zeros(0, dtype=bool)
    energy = np.sqrt(np.mean(mag ** 2, axis=1))
    active = energy > energy.max() * 10 ** (silence_db / 20)
    diff = np.diff(M, axis=0, prepend=M[:1])
    novelty = np.maximum(0, diff) / (B + eps)
    k = max(1, M.shape[1] // 4)
    novelty = np.sort(novelty, axis=1)[:, -k:].mean(axis=1)
    median, mad = moving_median_mad(novelty, int(noise_s * fps))
    threshold = median + noise_mad * 1.4826 * mad + novelty_min
    evidence = novelty > threshold
    # Tolerancja jednej ramki: maksimum obwiedni i surowego flux
    # nie muszą wypadać dokładnie w tym samym momencie.
    nearby = np.pad(evidence, 1, constant_values=False)
    return active & (nearby[:-2] | nearby[1:-1] | nearby[2:])


def onset_envelope(X, fb, n_fft, fps, gamma=100.0, avg_s=0.5,
                   tau=0.5, eps=1e-4, harmonic_weight=0.4,
                   silence_db=-65.0, noise_mad=2.5, novelty_min=0.01,
                   reject_noise=True):
    """Adaptacyjny strumień widmowy i zmiany struktury widma.

    Zwraca: env (M,), D (M, B) - dodatni flux per pasmo.
    """
    if eps <= 0 or not 0 <= harmonic_weight <= 1:
        raise ValueError("eps musi być dodatnie, harmonic_weight w [0, 1].")
    mag = np.abs(X) / (n_fft / 4)
    M = mag @ fb.T
    B = smooth_spectrum(M, fps, tau)
    S = np.log1p(gamma * M / (B + eps))

    diff = np.diff(S, axis=0, prepend=S[:1])
    D_positive = np.maximum(0, diff)
    D_negative = np.maximum(0, -diff)

    # Średnia wszystkich pasm i 25% najbardziej aktywnych pasm.
    flux_mean = D_positive.mean(axis=1)
    k = max(1, D_positive.shape[1] // 4)
    strongest = np.sort(D_positive, axis=1)[:, -k:]
    flux_spectral = 0.5 * flux_mean + 0.5 * strongest.mean(axis=1)

    # Jednoczesne pojawianie się i zanikanie składowych widma.
    flux_harmonic = np.minimum(flux_mean, D_negative.mean(axis=1))

    env_spectral = normalize_envelope(flux_spectral, fps, avg_s)
    env_harmonic = normalize_envelope(flux_harmonic, fps, avg_s)
    # env = (1.0 - harmonic_weight) * env_spectral + harmonic_weight * env_harmonic
    env = np.maximum(
        env_spectral,
        0.8 * env_harmonic
    )
    if reject_noise:
        mask = spectral_activity_mask(mag, M, B, fps, eps, silence_db,
                                      avg_s, noise_mad, novelty_min)
        env = env * np.where(mask, 1.0, 0.7)
    return env, D_positive



def pick_peaks(env, fps, min_gap_s=0.03, delta=0.15, avg_s=0.5, pre_max_s=0.03,
               mad_scale=1.0):
    """Maksimum lokalne + mediana + skalowany MAD + delta + minimalny odstęp."""
    env = np.asarray(env, dtype=float)
    n = len(env)
    if not n:
        return np.empty(0), np.empty(0)
    w = max(1, int(round(pre_max_s * fps)))
    win = np.lib.stride_tricks.sliding_window_view(np.pad(env, w), 2 * w + 1)
    is_max = env >= win.max(axis=1)
    median, mad = moving_median_mad(env, int(avg_s * fps))
    thr = median + mad_scale * 1.4826 * mad + delta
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