from modules.inout import resample
import numpy as np
from modules.fourier import stft, mel_filterbank
from modules.onsets import onset_envelope, pick_peaks, refine_onsets, track_beats
from modules.measures import estimate_tempo, local_tempo, analyze_meter, rhythm_features, bar_profile

def analyze(x, sr, target_sr=22050, n_fft=2048, hop=256, n_mels=40, gamma=100.0,
            meters=(3, 4), verbose=False):
    x = resample(x, sr, target_sr)
    sr = target_sr
    x = x - x.mean()
    x = x / (np.abs(x).max() + 1e-12)
    fps = sr / hop

    X = stft(x, n_fft, hop)
    print(len(X))
    fb, centers = mel_filterbank(sr, n_fft, n_mels)
    env, D = onset_envelope(X, fb, n_fft, fps, gamma)
    low = D[:, centers < 200].mean(axis=1) if np.any(centers < 200) else D[:, 0]

    # print(env)
    # print(len(env))
    # print(max(env))
    # print(min(env))

    onset_raw, onset_w = pick_peaks(env, fps)
    onset_t = refine_onsets(x, sr, onset_raw)
    latency = float(np.median(onset_t - onset_raw)) if len(onset_t) else 0.0
    bpm, bpm_grid, curve = estimate_tempo(env, fps)
    lt_t, lt_bpm = local_tempo(env, fps)
    beat_frames = track_beats(env, fps, bpm)
    beat_t = beat_frames / fps + latency       # ta sama korekta opoznienia co dla onsetow
    # print(beat_t[:20])
    meter = analyze_meter(beat_frames, env, low, fps, meters)
    feats = rhythm_features(onset_t, onset_w, beat_t) if len(beat_t) > 2 else {}
    res = dict(sr=sr, fps=fps, duration=len(x) / sr, env=env, onsets=onset_t,
               onset_strength=onset_w, bpm=bpm, local_t=lt_t, local_bpm=lt_bpm,
               beats=beat_t, latency=latency, meter=meter, features=feats, audio=x)
    if meter is not None:
        m, p = meter["meter"], meter["phase"]
        res["downbeats"] = beat_t[p::m]
        res["profile"] = bar_profile(onset_t, onset_w, beat_t, m, p)
    return res


def report(res):
    print(f"Czas trwania : {res['duration']:.1f} s  (fps obwiedni: {res['fps']:.1f})")
    print(f"Onsety       : {len(res['onsets'])}  (korekta opóźnienia STFT: {res['latency']*1000:+.1f} ms)")
    print(f"Tempo        : {res['bpm']:.1f} BPM  "
          f"(lokalnie: min {res['local_bpm'].min():.1f}, max {res['local_bpm'].max():.1f})")
    print(f"Beaty        : {len(res['beats'])}")
    m = res["meter"]
    if m:
        print(f"Metrum       : {m['meter']}/4 (pewność {m['confidence']:.2f}, "
              f"akcent downbeatu {m['accent']:.2f}); pierwszy downbeat: "
              f"{res['downbeats'][0]:.2f} s")
        bars = " ".join("".join("█" if v > 0.6 else "▄" if v > 0.3 else "▁" if v > 0.1 else "·"
                                for v in res["profile"][k:k + 4])
                        for k in range(0, len(res["profile"]), 4))
        print(f"Profil taktu : {bars}   (4 kroki na beat)")
    else:
        print("Metrum       : za mało beatów do oceny")
    f = res["features"]
    if "division" in f:
        print(f"Podział beatu: {f['division']}")
    if "swing_ratio" in f:
        print(f"Swing        : {f['swing_ratio']:.2f}  (1.0 prosto, 2.0 triola)")
    if "micro_std_ms" in f:
        print(f"Mikro-timing : średnie odchylenie {f['micro_mean_ms']:+.1f} ms, "
              f"rozrzut {f['micro_std_ms']:.1f} ms (siatka 1/16 beatu)")


def render_clicks(res, path):
    """Zapisuje audio z nalozonymi klikami beatow (wyzszy ton na downbeatach)."""
    x, sr = res["audio"] * 0.7, res["sr"]
    t = np.arange(int(0.04 * sr)) / sr
    env = np.exp(-t * 100)
    down = set(np.round(res.get("downbeats", [])).tolist())
    for b in res["beats"]:
        f = 1500 if round(b) in down else 1000
        i = int(b * sr)
        seg = (0.5 * np.sin(2 * np.pi * f * t) * env)[:max(0, len(x) - i)]
        x[i:i + len(seg)] += seg
    write_wav(path, x, sr)


def f_measure(est, ref, tol=0.07):
    """F-measure z dopasowaniem 1-do-1 (tolerancja +-70 ms)."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    if len(est) == 0 or len(ref) == 0:
        return 0.0
    used = np.zeros(len(est), bool)
    tp = 0
    for r in ref:
        d = np.abs(est - r)
        d[used] = np.inf
        j = d.argmin()
        if d[j] <= tol:
            used[j] = True
            tp += 1
    if tp == 0:
        return 0.0
    p, rc = tp / len(est), tp / len(ref)
    return 2 * p * rc / (p + rc)


def tempo_acc(est, ref):
    """Acc1: blad <= 4%; Acc2: dopuszcza bledy oktawowe (x2, /2, x3, /3)."""
    a1 = abs(est - ref) / ref <= 0.04
    a2 = a1 or any(abs(est - ref * k) / (ref * k) <= 0.04 for k in (2, 0.5, 3, 1 / 3))
    return a1, a2