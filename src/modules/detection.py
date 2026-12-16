"""Detekcja wielocechowa offline. Wszystkie czasy na wspólnej siatce STFT."""
import numpy as np
from .onsets import moving_average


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
    support=(nearby(sf)>=1.5)&((nearby(transient)>=2)|(nearby(scores['complex'])>=2)|(nearby(scores['pitch'])>=2))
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
    evidence[~active]=0
    return evidence,scores,pitch,q,stable


def candidates(env,fps,threshold=2.2,min_gap=.085):
    w=max(1,round(.025*fps)); windows=np.lib.stride_tricks.sliding_window_view(np.pad(env,w),2*w+1)
    ids=np.flatnonzero((env>=windows.max(axis=1))&(env>=threshold))
    chosen=[]
    for i in sorted(ids,key=lambda i:env[i],reverse=True):
        if all(abs(i-j)>=min_gap*fps for j in chosen): chosen.append(i)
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


def shape_candidates(shapes, diagnostics, fps, threshold=2.2, min_gap=.085):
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
    e=np.where(lowq & (agreement | (near(spectral,w)>=1.3)),shape,0)
    return candidates(e,fps,1.4*threshold/2.2,min_gap),e


def distorted_features(X, sr, n_fft, fps):
    """Fine-bin spectral redistribution in sustained broadband audio."""
    M = abs(X)
    f = np.fft.rfftfreq(n_fft, 1/sr)
    low = (f >= 65) & (f <= 1500)
    broad = (f >= 215) & (f <= 4300)
    if not low.any() or not broad.any():
        return np.zeros(len(M)), np.zeros(len(M), dtype=bool)
    A = M[:, low] ** .7
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-10)
    w = max(1, round(.035*fps)); n = len(A)
    P = np.pad(A, ((w,w),(0,0)), mode='edge')
    a = sum(P[k:k+n] for k in range(w))/w
    b = sum(P[k:k+n] for k in range(w+1,2*w+1))/w
    score = robust_score(np.linalg.norm(a-b,axis=1),fps,.015)
    E = np.sqrt(np.mean(M**2,axis=1))
    w = max(1, round(.29*fps))
    def windows(v):
        return np.lib.stride_tricks.sliding_window_view(np.pad(v,w,mode='edge'),2*w+1)
    lo, hi = np.percentile(windows(E), [10,90],axis=1)
    B = M[:,broad]
    flat = np.exp(np.mean(np.log(B+1e-8),axis=1))/np.maximum(np.mean(B,axis=1),1e-8)
    gate = (lo > .48*hi) & (lo > .05*E.max()) & (np.median(windows(flat),axis=1) > .60)
    return score, gate


def distorted_candidates(features, diagnostics, fps, threshold=2.2, min_gap=.085):
    score = np.mean([s for s,g in features],axis=0)
    gate = np.logical_and.reduce([g for s,g in features])
    q = np.max([d['quality'] for d in diagnostics],axis=0)
    e = np.where(gate & (q < .65),score,0)
    return candidates(e,fps,.5*threshold,max(.10,min_gap)),e

