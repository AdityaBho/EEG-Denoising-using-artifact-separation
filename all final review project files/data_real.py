"""Build CLEAN REFERENCE epochs (19 ch, 128 Hz, 4 s) from real EDF data.   needs: pip install mne
 PhysioNet Motor Imagery (imagined left/right fist = runs 04, 08, 12; T1=left, T2=right; cue at t=1 s of each epoch):
   python data_real.py --mode mi --out data/mi_clean.npz --edf "D:\\...\\motor\\S0*\\S0*R04.edf" "D:\\...\\motor\\S0*\\S0*R08.edf" "D:\\...\\motor\\S0*\\S0*R12.edf"
 Siena (continuous, no labels; only the first --max-min minutes are used to stay away from seizures):
   python data_real.py --mode continuous --max-min 10 --out data/siena_clean.npz --edf "D:\\...\\Siena\\PN00-1.edf"
Real EEG is never perfectly clean: only artifact-free epochs are KEPT (peak-to-peak < 100 uV, low >25 Hz power) and used as ground
truth; artifacts are ADDED later (semi-synthetic protocol). Wildcards (*) are expanded by this script, also on Windows."""
import argparse, glob, numpy as np, mne
from eegnipi.montage import CH
ALIAS = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
def norm(n):
    n = n.upper().replace('EEG', '').replace('.', '').replace('-REF', '').replace('-LE', '').strip(); return ALIAS.get(n, n)

def load(edf, mode, fs=128, dur=4.0, stim=1.0, max_min=None):
    raw = mne.io.read_raw_edf(edf, preload=False, verbose='error')
    names = {c: norm(c) for c in raw.ch_names}; pick = [next(k for k, v in names.items() if v == norm(w)) for w in CH]  # error = channel missing
    raw.pick(pick); raw.reorder_channels(pick)
    if max_min: raw.crop(0, min(raw.times[-1], max_min * 60))
    raw.load_data(verbose='error'); raw.filter(1, 45, verbose='error'); raw.resample(fs, verbose='error'); T = int(fs * dur); X, y = [], []
    if mode == 'mi':
        for o, d in zip(raw.annotations.onset, raw.annotations.description):
            if d in ('T1', 'T2'):
                s = int(round((o - stim) * fs))
                if s >= 0 and s + T <= raw.n_times: X.append(raw.get_data(start=s, stop=s + T) * 1e6); y.append(int(d == 'T2'))
    else:
        D = raw.get_data() * 1e6
        for s in range(0, D.shape[1] - T + 1, T): X.append(D[:, s:s + T]); y.append(0)
    return np.array(X, np.float32).reshape(-1, len(CH), T), np.array(y, int)

def is_clean(e, fs=128):
    from scipy.signal import welch
    f, P = welch(e, fs, nperseg=128, axis=-1); hf = P[:, f > 25].sum(1) / P.sum(1)
    return (np.ptp(e, axis=-1).max() < 100) and (hf.max() < 0.15)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--edf', nargs='+'); p.add_argument('--out'); p.add_argument('--mode', default='mi')
    p.add_argument('--max-min', type=float, default=None); a = p.parse_args()
    files = sorted({f for pat in a.edf for f in glob.glob(pat)}); print(len(files), 'files found')
    XS, YS = [], []
    for f in files:
        try: x, y = load(f, a.mode, max_min=a.max_min); XS.append(x); YS.append(y); print(' ', f.split('\\')[-1].split('/')[-1], len(x), 'epochs')
        except Exception as e: print('  SKIPPED', f, '->', repr(e)[:120])
    X, y = np.concatenate(XS), np.concatenate(YS); keep = np.array([is_clean(e) for e in X]); X, y = X[keep], y[keep]
    print(f'kept {keep.sum()}/{len(keep)} artifact-free epochs; class counts: {np.bincount(y)}; shape {X.shape}; std {X.std():.1f} uV')
    import os; os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); np.savez(a.out, X=X, y=y, fs=128)
