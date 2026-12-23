from modules.inout import resample, write_wav
import numpy as np
from modules.fourier import stft, mel_filterbank
from modules.onsets import onset_envelope, track_beats
from modules.detection import (
    candidates, channel_features, shape_score, shape_envelope, spectral_transitions,
    transition_envelope, pick_bursts, dense_attack_envelope,
)
from modules.measures import estimate_tempo, local_tempo, analyze_meter, rhythm_features, bar_profile

def analyze(x, sr, target_sr=22050, n_fft=2048, hop=256, n_mels=40, gamma=100.0,
            meters=(3, 4), verbose=False, threshold=2.2, min_gap=.085):
    x=np.asarray(x,dtype=float)
    if x.ndim==1: x=x[:,None]
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Niepoprawny lub pusty sygnał audio")
    if min(sr,target_sr,hop,n_fft,n_mels)<=0 or n_fft<16: raise ValueError("Niepoprawne parametry analizy")
    x=np.column_stack([resample(c,sr,target_sr) for c in x.T]); sr=target_sr
    if not len(x): raise ValueError("Za krótki sygnał")
    x-=x.mean(axis=0); x/=max(1e-12,abs(x).max()); fps=sr/hop
    fb,centers=mel_filterbank(sr,n_fft,n_mels)
    envelopes, beat_envs, lows = [], [], []
    diagnostics, shapes, transitions, band_energy = [], [], [], []
    frequencies = np.fft.rfftfreq(n_fft, 1 / sr)
    treble = (frequencies > 2100) & (frequencies < 8200)
    for c in x.T:
        X=stft(c,n_fft,hop,complex_output=True)
        power = np.abs(X)**2
        band_energy.append(np.column_stack((power.sum(axis=1), power[:, treble].sum(axis=1))))
        del power
        env, scores, pitch, quality, stable=channel_features(c,X,fb,sr,hop,n_fft,gamma)
        transitions.append(spectral_transitions(X, sr, n_fft, fps))
        shapes.append(shape_score(X, fb, fps))
        envelopes.append(env)
        diagnostics.append(dict(scores=scores, pitch=pitch, quality=quality, stable=stable))
        beat,D=onset_envelope(X,fb,n_fft,fps,gamma)
        beat_envs.append(beat); lows.append(D[:,centers<200].mean(axis=1) if np.any(centers<200) else D[:,0])
    env=np.max(envelopes,axis=0); beat_env=np.mean(beat_envs,axis=0); low=np.mean(lows,axis=0)
    ids=candidates(env,fps,threshold,min_gap); onset_t=ids/fps; onset_w=env[ids]
    # Korekta tylko przy wyraźnym ataku energii; nie przesuwamy zmian tonalnych na siłę.
    for j,i in enumerate(ids):
        a=max(0,i-1); b=min(len(env),i+5)
        attack=np.max([d['scores']['attack'][a:b] for d in diagnostics],axis=0)
        k=a+int(attack.argmax())
        if attack.max()>=4 and abs(k-i)<=4:
            t=k/fps
            if (j==0 or t>onset_t[j-1]+.025) and (j==len(ids)-1 or t<onset_t[j+1]-.025): onset_t[j]=t
    shape_env = shape_envelope(shapes, diagnostics, fps)
    transition = transition_envelope(transitions, diagnostics, fps)
    # The two complementary detectors can describe the same attack. Merge before
    # peak picking and give timed primary attacks precedence.
    supplemental = np.maximum(shape_env * (2.2 / 1.4), transition)
    frame_t = np.arange(len(env)) / fps
    pos = np.searchsorted(onset_t, frame_t)
    padded = np.r_[-np.inf, onset_t, np.inf]
    distance = np.minimum(frame_t - padded[pos], padded[pos + 1] - frame_t)
    # Exclude duplicates before spacing the supplemental peaks. Otherwise a
    # duplicate can suppress a neighboring attack and then itself be discarded.
    added = candidates(supplemental, fps, threshold, min_gap, eligible=distance >= min_gap)
    ids = np.r_[ids, added]
    onset_t = np.r_[onset_t, added / fps]
    onset_w = np.r_[onset_w, supplemental[added]]
    order = np.argsort(onset_t)
    ids, onset_t, onset_w = ids[order], onset_t[order], onset_w[order]
    env[added] = np.maximum(env[added], supplemental[added])

    # Keep the original sub-frame timestamps for the fast path. Do not replace
    # existing onsets and do not infer missing hits from a tempo or a score.
    pick_env, pick_fps = pick_bursts(x, sr)
    pick_t = np.arange(len(pick_env)) / pick_fps
    pos = np.searchsorted(onset_t, pick_t)
    padded = np.r_[-np.inf, onset_t, np.inf]
    distance = np.minimum(pick_t - padded[pos], padded[pos + 1] - pick_t)
    if len(pick_env):
        # A continuously periodic tone with no drop in periodicity can acquire
        # new treble from a sweep alone. Keep it on the primary detector path.
        quality = np.min([d["quality"] for d in diagnostics], axis=0)
        nearby_frame = np.rint(pick_t * fps).astype(int).clip(0, len(env) - 1)
        eligible = (distance >= max(.095, min_gap)) & (quality[nearby_frame] < .97)
        picked = candidates(
            pick_env, pick_fps, threshold * 1.10, min_gap, eligible=eligible
        )
        dense = dense_attack_envelope(diagnostics, band_energy, fps, pick_env, pick_fps)
        # Ringing chords can contain closely spaced muted or repeated strokes.
        # Keep the regular detector's spacing; allow the dense path a shorter
        # spacing only where the waveform stays loud and broadband.
        dense_gap = .82 * min_gap
        anchors = np.sort(np.r_[onset_t, pick_t[picked]])
        pos = np.searchsorted(anchors, pick_t)
        padded = np.r_[-np.inf, anchors, np.inf]
        distance = np.minimum(pick_t - padded[pos], padded[pos + 1] - pick_t)
        recovered = candidates(
            dense, pick_fps, .64 * threshold, dense_gap, eligible=distance >= dense_gap
        )
        pick_env = pick_env.copy()
        pick_env[recovered] = dense[recovered]
        picked = np.r_[picked, recovered]
        new_t = pick_t[picked]
        frames = np.rint(new_t * fps).astype(int).clip(0, len(env) - 1)
        env[frames] = np.maximum(env[frames], pick_env[picked])
        ids = np.r_[ids, frames]
        onset_t = np.r_[onset_t, new_t]
        onset_w = np.r_[onset_w, pick_env[picked]]
        order = np.argsort(onset_t)
        ids, onset_t, onset_w = ids[order], onset_t[order], onset_w[order]

    duration=len(x)/sr; valid=onset_t<duration; onset_t=onset_t[valid]; onset_w=onset_w[valid]
    latency=float(np.median(onset_t-ids[valid]/fps)) if len(onset_t) else 0.
    if len(beat_env) > max(8, int(fps)) and beat_env.max() > 1e-6:
        bpm, _, _ = estimate_tempo(beat_env, fps)
        lt_t, lt_bpm = local_tempo(beat_env, fps)
        beat_frames=np.asarray(track_beats(beat_env,fps,bpm),dtype=int)
        beat_frames=beat_frames[(beat_frames>=0)&(beat_frames<len(beat_env))&(beat_frames/fps<duration)]
    else:
        bpm=0.; lt_t=np.array([duration/2]); lt_bpm=np.array([0.]); beat_frames=np.empty(0,dtype=int)
    beat_t=beat_frames/fps; meter=analyze_meter(beat_frames,beat_env,low,fps,meters)
    feats=rhythm_features(onset_t,onset_w,beat_t) if len(beat_t)>2 else {}
    res=dict(sr=sr,fps=fps,duration=duration,env=env,beat_env=beat_env,onsets=onset_t,onset_strength=onset_w,bpm=bpm,local_t=lt_t,local_bpm=lt_bpm,beats=beat_t,latency=latency,meter=meter,features=feats,audio=x.mean(axis=1),diagnostics=diagnostics)
    if meter is not None:
        m,p=meter['meter'],meter['phase']; res['downbeats']=beat_t[p::m]; res['profile']=bar_profile(onset_t,onset_w,beat_t,m,p)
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