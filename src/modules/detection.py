"""Detekcja wielocechowa offline. Wszystkie czasy na wspólnej siatce STFT."""
import numpy as np
from .onsets import moving_average
from .fourier import stft


def robust_score(x, fps, floor):
    w = max(1, int(fps * .65) // 2)
    a = np.lib.stride_tricks.sliding_window_view(np.pad(x, w, mode='edge'), 2*w+1)
    med = np.median(a, axis=1)
    mad = np.median(abs(a-med[:,None]), axis=1)
    return np.maximum(0, x-med)/(1.4826*mad + floor)


def top(x, fraction=.25):
    k = max(1, int(x.shape[1]*fraction))
    return np.partition(x, -k, axis=1)[:,-k:].mean(axis=1)


def pitch_track(x, sr, hop, n):
    """Autokorelacja z normalizacją energii par; F0 i wiarygodność okresowości."""
    w = max(16, int(.045*sr)); lo=max(2,int(sr/1200)); hi=min(w//2,int(sr/65))
    p=np.pad(x,(w//2,w),mode='constant'); pitch=np.full(n,np.nan); quality=np.zeros(n)
    if hi<=lo: return pitch,quality
    for i in range(n):
        a=p[i*hop:i*hop+w].copy(); a-=a.mean()
        if np.mean(a*a)<1e-10: continue
        f=np.fft.rfft(a, 2*w); ac=np.fft.irfft(abs(f)**2,2*w)[:hi+2]
        cs=np.r_[0,np.cumsum(a*a)]; l=np.arange(hi+2)
        ac/=np.sqrt(np.maximum(cs[w-l]*(cs[w]-cs[l]),1e-20))
        peaks=np.flatnonzero((ac[1:-1]>=ac[:-2])&(ac[1:-1]>ac[2:]))+1
        peaks=peaks[(peaks>=lo)&(peaks<=hi)]
        if not len(peaks): continue
        best=ac[peaks].max(); k=peaks[np.flatnonzero(ac[peaks]>=max(.72,best*.94))[0]] if best>=.72 else peaks[ac[peaks].argmax()]
        quality[i]=np.clip(ac[k],0,1)
        if quality[i]<.72: continue
        den=ac[k-1]-2*ac[k]+ac[k+1]; frac=np.clip(.5*(ac[k-1]-ac[k+1])/den,-.5,.5) if den<0 else 0
        pitch[i]=1200*np.log2(sr/(k+frac)/440)
    return pitch,quality


def channel_features(x, X, fb, sr, hop, n_fft, gamma):
    fps=sr/hop; mag=abs(X)/(n_fft/4); M=mag@fb.T
    # Stała podłoga + wolne tło, bez bramki dodatniego flux.
    B=np.empty_like(M); B[0]=M[0]; a=-np.expm1(-1/(fps*.5))
    for i in range(1,len(M)): B[i]=(1-a)*B[i-1]+a*M[i]
    S=np.log1p(M/(B+max(1e-5,float(M.max())*.002)))
    d=np.diff(S,axis=0,prepend=S[:1]); pos=np.maximum(d,0)
    spectral=.5*pos.mean(axis=1)+.5*top(pos)
    harmonic=np.minimum(top(pos),top(np.maximum(-d,0)))
    multi=np.zeros_like(S)
    for lag in (1,2,3): multi[lag:]=np.maximum(multi[lag:],np.maximum(0,S[lag:]-S[:-lag])/np.sqrt(lag))
    # SuperFlux na binach FFT, nie na szerokich pasmach mel.
    L=np.log1p(gamma*mag); prev=np.pad(L,((0,0),(1,1)),mode='edge')[:-1]
    ref=np.maximum.reduce([prev[:,:-2],prev[:,1:-1],prev[:,2:]])
    sf=np.r_[0,top(np.maximum(0,L[1:]-ref)@fb.T)]
    phase=np.angle(X); complex_err=np.zeros(len(X))
    pred=mag[1:-1]*np.exp(1j*(2*phase[1:-1]-phase[:-2]))
    err=abs(mag[2:]*np.exp(1j*phase[2:])-pred)
    complex_err[2:]=top((err/(mag[2:]+mag[1:-1]+.002))@fb.T)
    # Krótkie okno energii i pierwszej różnicy, na tej samej siatce.
    def rms(y):
        w=max(2,int(.012*sr)); p=np.pad(y,(w//2,w),mode='constant'); cs=np.r_[0,np.cumsum(p*p)]; i=np.arange(len(X))*hop
        return np.sqrt(np.maximum(0,(cs[i+w]-cs[i])/w))
    energy=rms(x); hf=rms(np.diff(x,prepend=x[0])); attack=np.maximum(0,np.diff(np.log(energy+1e-4),prepend=np.log(energy[0]+1e-4)))
    pick=np.maximum(0,np.diff(np.log(hf+1e-4),prepend=np.log(hf[0]+1e-4)))
    pitch,q=pitch_track(x,sr,hop,len(X)); change=np.zeros(len(X)); stable=np.zeros(len(X),bool)
    w=max(3,round(.13*fps)); gap=max(1,round(.025*fps))
    for i in range(w,len(X)-w):
        a=pitch[i-w:i-gap]; b=pitch[i+gap:i+w]; a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
        if min(len(a),len(b))<max(2,(w-gap)*.7): continue
        ma,mb=np.median(a),np.median(b); spread=max(np.median(abs(a-ma)),np.median(abs(b-mb)))
        change[i]=max(0,abs(ma-mb)-2*spread); stable[i]=abs(ma-mb)<max(65,2.5*spread) and q[i]>.8
    raw=dict(spectral=spectral,harmonic=harmonic,multiframe=top(multi),superflux=sf,complex=complex_err,attack=attack,pick=pick,pitch=change)
    floors=dict(spectral=.008,harmonic=.008,multiframe=.012,superflux=.008,complex=.012,attack=.08,pick=.10,pitch=35)
    scores={k:robust_score(v,fps,floors[k]) for k,v in raw.items()}
    active=energy>max(1e-7,energy.max()*10**(-70/20)); active |= np.r_[active[1:],False]
    # Kotwica widmowa: sam błąd fazy, F0 lub RMS nie tworzy onsetu.
    def nearby(v):
        w=max(1,round(.023*fps))
        return np.lib.stride_tricks.sliding_window_view(np.pad(v,w),2*w+1).max(axis=1)
    sf=scores['superflux']
    transient=np.maximum(scores['attack'],scores['pick']*.85)
    evidence=np.maximum.reduce([scores['spectral'],scores['multiframe']*.8,sf])
    support = (nearby(sf) >= 1.5) & (
        (nearby(transient) >= 2) | (nearby(scores['complex']) >= 2)
        | (nearby(scores['pitch']) >= 2)
    )
    evidence[~support]=0
    suppress=stable & (nearby(sf)<3.5) & (nearby(transient)<5)
    evidence[suppress]*=.25
    # Dodatkowa ścieżka dla zmian widma w ciągłym, nieokresowym dźwięku.
    # Nie wymaga silnego SuperFlux, ale wymaga niezależnego ataku.
    w=max(1,round(.12*fps))
    windows=np.lib.stride_tricks.sliding_window_view(np.pad(energy,w,mode='edge'),2*w+1)
    sustained=windows.min(axis=1) >= .30*np.maximum(windows.max(axis=1),1e-9)
    rescue=(sustained & (q<.65) & ~stable
            & (nearby(scores['harmonic'])>=1.2)
            & (nearby(np.maximum(scores['attack'],scores['pick']))>=1.8)
            & (nearby(sf)>=.8))
    extra=np.maximum(scores['spectral'],.9*scores['multiframe'])
    evidence=np.maximum(evidence,np.where(rescue,extra,0))
    # Ponowna artykulacja stabilnej nuty: atak RMS i HF w tej samej
    # ramce, poprzedzony zmianą widma (centrowane STFT wyprzedza atak).
    lookback=max(1,round(.058*fps))
    def preceding(v):
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(v,(lookback,0)),lookback+1).max(axis=1)
    reattack=(stable & (q>.85) & (scores['attack']>=4)
              & (scores['pick']>=3) & (preceding(scores['spectral'])>=1.8)
              & (preceding(sf)>=1.5))
    # Nie zastępuj istniejących maksimów: dodaj tylko odrębne ataki.
    existing=candidates(evidence,fps)
    for i in candidates(np.where(reattack,scores['attack'],0),fps):
        if not np.any(abs(existing-i)<.085*fps):
            evidence[i]=max(evidence[i],scores['attack'][i])
    # Reflected STFT padding can make a sustained sound look like a new attack
    # at the end. In the padded region require a real short-window energy rise.
    padded_tail = np.arange(len(X)) * hop + n_fft // 2 > len(x)
    evidence[~active | (padded_tail & (nearby(scores['attack']) < 2))] = 0
    return evidence,scores,pitch,q,stable


def candidates(env, fps, threshold=2.2, min_gap=.085, eligible=None):
    w=max(1,round(.025*fps)); windows=np.lib.stride_tricks.sliding_window_view(np.pad(env,w),2*w+1)
    peaks = (env >= windows.max(axis=1)) & (env >= threshold)
    if eligible is not None:
        peaks &= eligible
    ids = np.flatnonzero(peaks)
    chosen = []
    suppressed = np.zeros(len(env), dtype=bool)
    radius = max(0, int(np.ceil(min_gap * fps)) - 1)
    for i in sorted(ids, key=lambda i: env[i], reverse=True):
        if not suppressed[i]:
            chosen.append(i)
            suppressed[max(0, i - radius):i + radius + 1] = True
    return np.array(sorted(chosen),dtype=int)


def shape_score(X, fb, fps):
    """Zmiana względnego kształtu widma przed i po ramce (offline)."""
    M=abs(X)@fb.T
    S=np.log(M+max(1e-12,float(M.max())*.003))
    S-=S.mean(axis=1,keepdims=True)
    w=max(1,round(.035*fps)); n=len(S)
    p=np.pad(S,((w,w),(0,0)),mode='edge')
    a=sum(p[k:k+n] for k in range(w))/w
    b=sum(p[k:k+n] for k in range(w+1,2*w+1))/w
    return robust_score(np.sqrt(np.mean((a-b)**2,axis=1)),fps,.035)


def shape_envelope(shapes, diagnostics, fps):
    """Dodatkowe zdarzenia: zgodność kanałów lub niezależna zmiana widma.
    Brak stabilnej okresowości jest warunkiem pomocniczym, nie detektorem.
    """
    def near(v,w):
        return np.lib.stride_tricks.sliding_window_view(np.pad(v,w),2*w+1).max(axis=1)
    w=max(1,round(.023*fps)); q=np.max([d['quality'] for d in diagnostics],axis=0)
    lowq=near(1-q,max(1,round(.035*fps)))>.32
    spectral=np.max([d['scores']['spectral'] for d in diagnostics],axis=0)
    shape=np.max(shapes,axis=0)
    agreement=np.min([near(v,w) for v in shapes],axis=0)>=1.0 if len(shapes)>1 else np.zeros(len(shape),bool)
    return np.where(lowq & (agreement | (near(spectral,w)>=1.3)), shape, 0)


def spectral_transitions(X, sr, n_fft, fps):
    """Measure persistent low/mid harmonic changes without phase or gain."""
    freq = np.fft.rfftfreq(n_fft, 1 / sr)
    bins = (freq >= 65) & (freq <= 1800)
    if not bins.any():
        return np.zeros(len(X)), np.zeros(len(X), dtype=bool)

    magnitude = abs(X[:, bins])
    energy = np.linalg.norm(magnitude, axis=1)
    profile = np.sqrt(magnitude)
    profile /= np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-10)

    def contrast(seconds):
        width = max(1, round(seconds * fps))
        # Compare disjoint context windows; the current frame belongs to neither.
        padded = np.pad(profile, ((width, width), (0, 0)), mode="edge")
        sums = np.vstack((np.zeros((1, profile.shape[1])), np.cumsum(
            padded, axis=0, dtype=np.float64)))
        i = np.arange(len(profile))
        before = (sums[i + width] - sums[i]) / width
        after = (sums[i + 2 * width + 1] - sums[i + width + 1]) / width
        return np.linalg.norm(after - before, axis=1)

    short = contrast(.025)
    long = contrast(.060)
    # Requiring contrast at both scales reduces the influence of slow sweeps.
    score = np.minimum(robust_score(short, fps, .010), robust_score(long, fps, .015))
    # Reserve the transition detector for continuous audio. The main attack
    # detector already handles attacks out of silence, and avoids marking offsets.
    width = max(1, round(.07 * fps))
    context = np.lib.stride_tricks.sliding_window_view(
        np.pad(energy, width, mode="edge"), 2 * width + 1)
    active = context.min(axis=1) > np.maximum(.001 * energy.max(), .2 * context.max(axis=1))
    # A slow sweep can produce a large before/after difference over the long
    # window, but a real attack also changes the spectrum over the short one.
    sharp = short >= .55 * long
    # Without real audio on both sides we cannot distinguish a transition from
    # the changing spectrum of the reflected padding.
    frames = np.arange(len(X))
    supported = (frames >= width) & (frames < len(X) - width)
    return score, active & sharp & supported


def transition_envelope(features, diagnostics, fps):
    """Accept gain-invariant changes only with independent articulation evidence."""
    width = max(1, round(.035 * fps))
    envelopes = []
    for (change, active), diag in zip(features, diagnostics):
        scores = diag["scores"]
        attack = np.maximum(scores["attack"], scores["pick"])
        # Phase prediction is deliberately excluded: delay and phase effects can
        # create large prediction errors even during a single held note.
        support = np.maximum.reduce((attack, scores["superflux"], scores["pitch"]))
        nearby = np.lib.stride_tricks.sliding_window_view(
            np.pad(support, width), 2 * width + 1).max(axis=1)
        # Noisy chords can redistribute energy across many bins rather than
        # sharply moving a single pitch. For these frames allow weaker contrast,
        # but still demand a separate articulation cue.
        sensitivity = np.interp(diag["quality"], [.55, .85], [1.65, 1.0])
        envelopes.append(np.where(active & (nearby >= 1.35), change * sensitivity, 0))
    return np.max(envelopes, axis=0)


def pick_bursts(x, sr):
    """Short, broadband pick attacks that do not require a change in pitch."""
    # Separate short-window analysis keeps the slower harmonic path intact.
    fft = 2 ** int(np.ceil(np.log2(sr * .018)))
    hop = max(1, round(sr * .004))
    fps = sr / hop
    f = np.fft.rfftfreq(fft, 1 / sr)
    edges = [100, 380, 950, 2100, 4200, 9000]
    masks = [(f >= low) & (f < high) for low, high in zip(edges, edges[1:])]
    if not all(m.any() for m in masks):
        return np.empty(0), fps
    envs, supports = [], []
    width = max(1, round(.012 * fps))
    context = max(1, round(.13 * fps))

    def rolling(v):
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(v, context, mode='edge'), 2 * context + 1
        )

    for c in x.T:
        power = stft(c, fft, hop) ** 2
        bands = np.column_stack([power[:, m].sum(axis=1) for m in masks])
        total = bands.sum(axis=1)
        floor = np.maximum(1e-10, .00005 * bands.max(axis=0))
        log_power = np.log(bands + floor)
        past = np.pad(log_power, ((2 * width, 0), (0, 0)), mode="edge")
        before = sum(past[j:j+len(log_power)] for j in range(width)) / width
        after = np.pad(log_power, ((0, width), (0, 0)), mode="edge")
        after = sum(after[j:j+len(log_power)] for j in range(width)) / width
        rise = after - before
        strength = np.sort(rise[:, 1:], axis=1)[:, -2]
        brightness = np.sort(rise[:, 2:], axis=1)[:, -2] - np.median(rise[:, :2], axis=1)
        # Exclude short-window modulation outside sustained, spectrally broad audio.
        # Percentiles tolerate gaps between chugs within a compressed phrase.
        lo, hi = np.percentile(rolling(total), [15, 85], axis=1)
        high = bands[:, 3:].sum(axis=1) / np.maximum(total, 1e-10)
        activity = (
            (lo > .065 * hi) & (total > .001 * total.max())
            & (np.median(rolling(high), axis=1) > .012)
        )
        score = robust_score(strength, fps, .11)
        activity[:2 * width] = False
        activity[-2 * width:] = False
        envs.append(np.where(activity & (brightness > .15) & (strength > .23), score, 0))
        supports.append(np.where(strength > .13, score, 0))
    envs = np.asarray(envs)
    # Weaker corroboration in the other channel helps reject channel-specific
    # phase sweeps without demanding the same attack strength in both channels.
    if len(envs) == 2:
        radius = max(1, round(.012 * fps))
        nearby = np.lib.stride_tricks.sliding_window_view(
            np.pad(supports, ((0, 0), (radius, radius))), 2 * radius + 1, axis=1
        ).max(axis=-1)
        return np.where(nearby.min(axis=0) >= .9, envs.max(axis=0), 0), fps
    return envs.max(axis=0), fps


def dense_attack_envelope(diagnostics, band_energy, fps, pick_env, pick_fps):
    """Corroborate weaker attacks only within sustained, broadband audio."""
    def windows(signal, seconds):
        width = max(1, round(seconds * fps))
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(signal, width, mode="edge"), 2 * width + 1
        )

    total, treble = np.mean(band_energy, axis=0).T
    low, high = np.percentile(windows(total, .15), (15, 85), axis=1)
    treble_share = treble / np.maximum(total, 1e-10)
    broadband = np.median(windows(treble_share, .15), axis=1) >= .085
    sustained = (low >= .45 * high) & (total > .001 * total.max())
    quality = np.min([d["quality"] for d in diagnostics], axis=0)
    context = broadband & sustained & (quality < .96)

    evidence = []
    for channel in diagnostics:
        scores = channel["scores"]
        spectral = np.maximum.reduce(
            [scores["spectral"], scores["superflux"], scores["harmonic"]]
        )
        attack = np.maximum(scores["attack"], scores["pick"])
        evidence.append(np.sqrt(spectral * windows(attack, .023).max(axis=1)))

    frame_t = np.arange(len(total)) / fps
    pick_t = np.arange(len(pick_env)) / pick_fps
    corroborated = np.interp(pick_t, frame_t, np.mean(evidence, axis=0))
    dense = np.interp(pick_t, frame_t, context.astype(float)) >= .5
    return np.where(dense, np.maximum(corroborated, .88 * pick_env), 0)
