import numpy as np


def autocorrelation(x):
    """Autokorelacja nieobciazona (dzielona przez liczbe par), przez FFT."""
    n = len(x)
    nfft = 1 << (2 * n - 1).bit_length()
    F = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(F * np.conj(F), nfft)[:n]
    ac = ac / (n - np.arange(n))
    return ac / (ac[0] + 1e-12)


def estimate_tempo(env, fps, bpm_min=40, bpm_max=220, prior_bpm=120, prior_sigma_oct=1.0):
    """
    Autokorelacja obwiedni, wzmocnienie harmonicznymi (lag, 2*lag, 4*lag),
    prior log-normalny wokol prior_bpm. Siatka BPM co 0.1 + interpolacja liniowa ACF.
    Zwraca (bpm, siatka_bpm, wynik).
    """
    ac = autocorrelation(env - env.mean())
    lag_axis = np.arange(len(ac))
    acf = lambda l: np.interp(l, lag_axis, ac, right=0.0)
    bpms = np.arange(bpm_min, bpm_max, 0.1)
    lags = 60 * fps / bpms
    score = acf(lags) + 0.5 * acf(2 * lags) + 0.25 * acf(4 * lags)
    prior = np.exp(-0.5 * (np.log2(bpms / prior_bpm) / prior_sigma_oct) ** 2)
    s = np.maximum(score, 0) * prior
    return bpms[s.argmax()], bpms, s


def local_tempo(env, fps, win_s=8.0, hop_s=2.0, **kw):
    """Tempo w przesuwanych oknach -> (czasy srodkow okien, bpm)."""
    W, H = int(win_s * fps), int(hop_s * fps)
    if len(env) <= W:
        return np.array([len(env) / 2 / fps]), np.array([estimate_tempo(env, fps, **kw)[0]])
    starts = np.arange(0, len(env) - W + 1, H)
    bpm = np.array([estimate_tempo(env[s:s + W], fps, **kw)[0] for s in starts])
    return (starts + W / 2) / fps, bpm



def analyze_meter(beat_frames, env, low, fps, meters=(3, 4)):
    """
    Cecha na beat = (obwiednia + flux basu), kazda znormalizowana. Metrum wybierane z
    autokorelacji cechy na poziomie beatow (lag m oraz 2m); faza downbeatu = faza o
    najwiekszej sredniej cesze. Zwraca slownik albo None, gdy za malo beatow.
    """
    if len(beat_frames) < 2 * max(meters) + 1:
        return None
    h = max(1, int(round(0.04 * fps)))
    at = lambda sig: np.array([sig[max(0, b - h):b + h + 1].max() for b in beat_frames])
    feats = []
    for sig in (env, low):                       # cechy osobno: bas i werbel bywaja antyskorelowane
        v = at(sig)
        feats.append((v - v.mean()) / (v.std() + 1e-9))
    n = len(beat_frames)

    def r(x, l):
        return (x[:-l] @ x[l:]) / (x @ x + 1e-12) * n / (n - l) if 0 < l < n - 1 else 0.0

    scores = {m: float(np.mean([r(x, m) + 0.5 * r(x, 2 * m) for x in feats])) for m in meters}
    m = max(scores, key=scores.get)
    f = np.sum(feats, axis=0)
    phase_means = np.array([f[p::m].mean() for p in range(m)])
    phase = int(phase_means.argmax())
    vals = sorted(scores.values())
    conf = (vals[-1] - vals[-2]) if len(vals) > 1 else vals[-1]
    return dict(meter=m, phase=phase, scores=scores, confidence=float(conf),
                accent=float(phase_means.max() - np.delete(phase_means, phase).mean()))


def beat_phases(onset_t, onset_w, beat_t):
    """Dla kazdego onsetu: indeks beatu i faza w beacie [0,1)."""
    idx = np.searchsorted(beat_t, onset_t, side="right") - 1
    ok = (idx >= 0) & (idx < len(beat_t) - 1)
    i = idx[ok]
    ph = (onset_t[ok] - beat_t[i]) / (beat_t[i + 1] - beat_t[i])
    return ph, onset_w[ok], i


def rhythm_features(onset_t, onset_w, beat_t):
    """Histogram subdywizji (24 przedzialy), typ podzialu, swing i mikro-timing."""
    ph, w, i = beat_phases(onset_t, onset_w, beat_t)
    out = dict(n_onsets=len(ph))
    if len(ph) < 8:
        return out
    hist, _ = np.histogram((ph + 0.5 / 24) % 1.0, bins=24, range=(0, 1), weights=w)
    hist = hist / hist.sum()
    out["hist"] = hist
    trip, six, eighth = hist[[8, 16]].sum(), hist[[6, 18]].sum(), hist[12]
    out["division"] = ("triolowy" if trip > max(six, 0.5 * eighth) and trip > 0.05
                       else "szesnastkowy" if six > 0.05 else "ósemkowy/ćwierćnutowy")
    sel = ph[(ph >= 0.4) & (ph < 0.72)]
    if len(sel) >= 8:
        m = float(np.median(sel))
        out["swing_ratio"] = m / (1 - m)         # 1.0 = prosto, 2.0 = triola
    beat_len = np.diff(beat_t)[i]
    g = np.round(ph * 4) / 4
    dev = (ph - g) * beat_len * 1000             # ms
    dev = dev[np.abs(ph - g) < 0.1]
    if len(dev) >= 8:
        out["micro_mean_ms"], out["micro_std_ms"] = float(dev.mean()), float(dev.std())
    return out


def bar_profile(onset_t, onset_w, beat_t, meter, phase, steps_per_beat=4):
    """Sredni profil sily onsetow w takcie (meter*steps_per_beat krokow)."""
    ph, w, i = beat_phases(onset_t, onset_w, beat_t)
    L = meter * steps_per_beat
    pos = (((i - phase) % meter) + ph) * steps_per_beat
    prof = np.bincount(np.round(pos).astype(int) % L, weights=w, minlength=L)
    return prof / (prof.max() + 1e-12)
