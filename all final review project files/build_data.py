"""Rebuild EVERY dataset file used by the experiments from the raw EDF files (about 10-15 min on Kaggle).
    python build_data.py
Creates in data/:  mi_all.npz  mi_clean.npz  siena_all.npz  siena_clean.npz  train_mix.npz  eoec_all.npz  eoec_clean.npz
Clean-epoch rule (design choice, state it in the thesis): >=90 % of channels have peak-to-peak < 150 uV and high-frequency (>25 Hz)
power share < 0.25, and no channel exceeds 500 uV.   Subjects: MI test 1-20 | MI training 21-60 | EO/EC test 1-20 and 61-109."""
import numpy as np, glob, os, collections
from scipy.signal import welch
from data_real import load
os.makedirs('data', exist_ok=True)

def keep_mask(X, q=0.9, ptp_max=150, hf_max=0.25, cap=500):
    p = np.ptp(X, axis=-1)
    f, P = welch(X, 128, nperseg=128, axis=-1); hf = P[..., f > 25].sum(-1) / P.sum(-1)
    return (np.quantile(p, q, axis=1) < ptp_max) & (np.quantile(hf, q, axis=1) < hf_max) & (p.max(1) < cap)

def collect(files, mode, label_fn=None, **kw):
    Xs, Ys, S = [], [], []
    for f in files:
        try:
            x, y = load(f, mode, **kw)
            if label_fn: y = np.full(len(x), label_fn(f), int)
            Xs.append(x); Ys.append(y); S += [os.path.basename(f)[:4]] * len(x)
        except Exception as e: print('  skip', os.path.basename(f), repr(e)[:120])
    return np.concatenate(Xs), np.concatenate(Ys), np.array(S)

sid = lambda f: int(os.path.basename(f)[1:4])
run = lambda f: os.path.basename(f)[4:7]
edf = glob.glob('/kaggle/input/**/S*R*.edf', recursive=True)

print('1/4 Motor imagery, test subjects 1-20 (runs 04, 08, 12) ...')
mi = sorted(f for f in edf if run(f) in ('R04', 'R08', 'R12') and 1 <= sid(f) <= 20)
X, y, S = collect(mi, 'mi'); m = keep_mask(X)
np.savez('data/mi_all.npz', X=X, y=y, subj=S, fs=128); np.savez('data/mi_clean.npz', X=X[m], y=y[m], subj=S[m], fs=128)
print(f'    MI test: kept {m.sum()} of {len(m)} | classes {np.bincount(y[m])} | subjects {len(set(S[m]))}   (earlier run: 169 of 900)')

print('2/4 Siena, first 2 recordings per patient, first 10 min each ...')
by = collections.defaultdict(list)
for f in sorted(glob.glob('/kaggle/input/**/PN*-*.edf', recursive=True)): by[os.path.basename(f)[:4]].append(f)
sie = [f for k in sorted(by) for f in by[k][:2]]
Xs, _, Ss = collect(sie, 'continuous', max_min=10); ms = keep_mask(Xs)
np.savez('data/siena_all.npz', X=Xs, y=np.zeros(len(Xs), int), subj=Ss, fs=128)
np.savez('data/siena_clean.npz', X=Xs[ms], y=np.zeros(ms.sum(), int), subj=Ss[ms], fs=128)
print(f'    Siena: kept {ms.sum()} of {len(ms)} | patients {len(set(Ss[ms]))}   (earlier run: 886 of 2100)')

print('3/4 Motor imagery, training subjects 21-60 -> training mix ...')
mi2 = sorted(f for f in edf if run(f) in ('R04', 'R08', 'R12') and 21 <= sid(f) <= 60)
X2, _, S2 = collect(mi2, 'mi'); m2 = keep_mask(X2)
Xt = np.concatenate([Xs[ms], X2[m2]])
np.savez('data/train_mix.npz', X=Xt, y=np.zeros(len(Xt), int), fs=128)
print(f'    MI train: kept {m2.sum()} of {len(m2)} | training mix {Xt.shape}   (earlier run: 326 of 1800, mix 1212)')

print('4/4 Eyes open / eyes closed, subjects 1-20 and 61-109 ...')
eo = sorted(f for f in edf if run(f) in ('R01', 'R02') and (sid(f) <= 20 or sid(f) >= 61))
Xe, ye, Se = collect(eo, 'continuous', label_fn=lambda f: 0 if 'R01' in os.path.basename(f) else 1); me = keep_mask(Xe)
np.savez('data/eoec_all.npz', X=Xe, y=ye, subj=Se, clean=me, fs=128)
Xc, yc = Xe[me], ye[me]; n = min(np.bincount(yc)); rng = np.random.default_rng(0)
idx = np.sort(np.concatenate([rng.choice(np.where(yc == c)[0], n, replace=False) for c in (0, 1)]))
np.savez('data/eoec_clean.npz', X=Xc[idx], y=yc[idx], fs=128)
print(f'    EO/EC: all {len(ye)}, clean {me.sum()}, balanced test set {len(idx)} (classes {np.bincount(yc[idx])})   (earlier run: 148 balanced)')
print('DONE. Files in data/:', sorted(os.listdir('data')))
