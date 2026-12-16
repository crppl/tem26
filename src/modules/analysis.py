from modules.inout import resample, write_wav
import numpy as np
from modules.fourier import stft, mel_filterbank
from modules.onsets import onset_envelope, pick_peaks, refine_onsets, track_beats
from modules.measures import estimate_tempo, local_tempo, analyze_meter, rhythm_features, bar_profile

def analyze(x, sr, target_sr=22050, n_fft=2048, hop=256, n_mels=40, gamma=100.0,
            meters=(3, 4), verbose=False, threshold=2.2, min_gap=.085):
    from .detection import channel_features, candidates, shape_score, shape_candidates, distorted_features, distorted_candidates
    x=np.asarray(x,dtype=float)
    if x.ndim==1: x=x[:,None]
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Niepoprawny lub pusty sygnał audio")
    if min(sr,target_sr,hop,n_fft,n_mels)<=0 or n_fft<16: raise ValueError("Niepoprawne parametry analizy")
    x=np.column_stack([resample(c,sr,target_sr) for c in x.T]); sr=target_sr
    if not len(x): raise ValueError("Za krótki sygnał")
    x-=x.mean(axis=0); x/=max(1e-12,abs(x).max()); fps=sr/hop
    fb,centers=mel_filterbank(sr,n_fft,n_mels)
    envelopes=[]; beat_envs=[]; lows=[]; diagnostics=[]; shapes=[]; distorted=[]
    for c in x.T:
        X=stft(c,n_fft,hop,complex_output=True)
        env, scores, pitch, quality, stable=channel_features(c,X,fb,sr,hop,n_fft,gamma)
        distorted.append(distorted_features(X,sr,n_fft,fps)); shapes.append(shape_score(X,fb,fps)); envelopes.append(env); diagnostics.append(dict(scores=scores,pitch=pitch,quality=quality,stable=stable))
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
    # Zachowaj dotychczasowe detekcje i ich korektę czasową.
    extra, shape_env=shape_candidates(shapes,diagnostics,fps,threshold,min_gap)
    added=[]
    for i in sorted(extra,key=lambda i:shape_env[i],reverse=True):
        t=i/fps
        if np.all(abs(onset_t-t)>max(.10,min_gap)) and all(abs(t-j/fps)>=min_gap for j in added):
            added.append(i)
    if added:
        added=np.asarray(added,dtype=int)
        ids=np.r_[ids,added]; onset_t=np.r_[onset_t,added/fps]; onset_w=np.r_[onset_w,shape_env[added]]
        order=np.argsort(onset_t); ids=ids[order]; onset_t=onset_t[order]; onset_w=onset_w[order]
        env=env.copy(); env[added]=np.maximum(env[added],shape_env[added])
    extra, dist_env = distorted_candidates(distorted,diagnostics,fps,threshold,min_gap)
    added=[]
    for i in sorted(extra,key=lambda i:dist_env[i],reverse=True):
        t=i/fps
        if np.all(abs(onset_t-t)>min_gap) and all(abs(t-j/fps)>=min_gap for j in added):
            added.append(i)
    if added:
        added=np.asarray(added,dtype=int)
        ids=np.r_[ids,added]; onset_t=np.r_[onset_t,added/fps]; onset_w=np.r_[onset_w,dist_env[added]]
        order=np.argsort(onset_t); ids=ids[order]; onset_t=onset_t[order]; onset_w=onset_w[order]
        env=env.copy(); env[added]=np.maximum(env[added],dist_env[added])
    duration=len(x)/sr; valid=onset_t<duration; onset_t=onset_t[valid]; onset_w=onset_w[valid]
    latency=float(np.median(onset_t-ids[valid]/fps)) if len(onset_t) else 0.
    if len(beat_env)>max(8,int(fps)) and beat_env.max()>1e-6:
        bpm,_,_=estimate_tempo(beat_env,fps); lt_t,lt_bpm=local_tempo(beat_env,fps)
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