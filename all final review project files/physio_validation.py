"""Stage-3 PHYSIOLOGICAL VALIDATION on NATURALLY contaminated real epochs (no clean reference needed).
Epochs that failed the clean-epoch rule are 'contaminated'. For every method we ask: are known neural biomarkers preserved
while real artifacts are suppressed?
  EO/EC (PhysioNet R01/R02):  (a) alpha reactivity (EC - EO, occipital) vs the value measured on clean epochs,
                              (b) EO-vs-EC decoding accuracy, subject-wise GroupKFold, on ALL epochs and on CONTAMINATED epochs only,
                              (c) on contaminated epochs, ratio to raw: frontal 1-4 Hz (blink), temporal 30-45 Hz (muscle),
                                  occipital alpha (should stay ~1), central mu (should stay ~1)
  Motor imagery:               left-vs-right mu lateralisation effect size (Cohen d) on all / contaminated epochs
usage:
  python physio_validation.py --eoec data/eoec_all.npz --mi data/mi_all.npz --ckpt outputs/best_nipdnet_lamx4.pt --out outputs/physio
  (omit --ckpt to run the classical methods only; omit --eoec or --mi to skip that part)"""
import argparse, os, numpy as np, pandas as pd
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from eegnipi.montage import IDX
from eegnipi.nipi import _features
import eegnipi.baselines as B
FS = 128
os.makedirs('outputs', exist_ok=True)

def keep_mask(X, q=0.9, ptp_max=150, hf_max=0.25, cap=500):        # the SAME clean-epoch rule used everywhere else
    p = np.ptp(X, axis=-1)
    f, P = welch(X, FS, nperseg=128, axis=-1); hf = P[..., f > 25].sum(-1) / P.sum(-1)
    return (np.quantile(p, q, axis=1) < ptp_max) & (np.quantile(hf, q, axis=1) < hf_max) & (p.max(1) < cap)

def bandpow(X, lo, hi):
    f, P = welch(X, FS, nperseg=128, axis=-1); return P[..., (f >= lo) & (f < hi)].mean(-1)       # (N, C)
def chs(names): return [IDX[n] for n in names]

def get_methods(ckpt):
    M = {'Raw': lambda x: x, 'ICA': lambda x: B.ica(x, None, FS)}
    try: import pywt; M['Wavelet'] = lambda x: B.wavelet(x, None, FS)
    except ImportError: print('PyWavelets missing -> Wavelet skipped')
    if ckpt:
        import torch
        from eegnipi.model import NIPDNet
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        net = NIPDNet(); net.load_state_dict(torch.load(ckpt, map_location='cpu')); net.to(dev).eval()
        def prop(x):
            out = []
            with torch.no_grad():
                for i in range(0, len(x), 64): out.append(net(torch.tensor(x[i:i + 64], dtype=torch.float32, device=dev))[0].cpu().numpy())
            return np.concatenate(out)
        M['Proposed'] = prop
    return M

def decode(F, y, groups):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    return float(cross_val_score(clf, F, y, cv=GroupKFold(min(5, len(np.unique(groups)))), groups=groups).mean())

def eoec_report(X, y, subj, clean, methods):
    occ, fr, tmp, ctr = chs(['O1', 'O2', 'Pz']), chs(['Fp1', 'Fp2']), chs(['T3', 'T4', 'F7', 'F8']), chs(['C3', 'Cz', 'C4'])
    alpha = lambda Xm: np.log10(bandpow(Xm, 8, 13)[:, occ].mean(1))
    react = lambda a, idx: a[idx & (y == 1)].mean() - a[idx & (y == 0)].mean()
    raw = X; ref = react(alpha(raw), clean)
    print(f'EO/EC: {len(y)} epochs, {(~clean).sum()} contaminated, {len(np.unique(subj))} subjects; reference alpha reactivity (clean epochs, raw) = {ref:.3f} log10 units')
    rows = []
    for name, fn in methods.items():
        Xm = raw if name == 'Raw' else fn(raw); a = alpha(Xm); c = ~clean
        r = dict(method=name, alpha_react=react(a, np.ones(len(y), bool)), alpha_react_err=abs(react(a, np.ones(len(y), bool)) - ref),
                 acc_all=decode(_features(Xm, FS), y, subj), acc_contam=decode(_features(Xm[c], FS), y[c], subj[c]))
        def ratio(chn, lo, hi): return float(np.median(bandpow(Xm[c], lo, hi)[:, chn].mean(1) / bandpow(raw[c], lo, hi)[:, chn].mean(1)))
        r.update(frontal_slow_ratio=ratio(fr, 1, 4), temporal_hf_ratio=ratio(tmp, 30, 45), occ_alpha_ratio=ratio(occ, 8, 13), central_mu_ratio=ratio(ctr, 8, 13))
        rows.append(r)
    return pd.DataFrame(rows), ref

def mi_report(X, y, subj, clean, methods):
    c3, c4 = IDX['C3'], IDX['C4']
    def li(Xm):
        mu = np.log10(bandpow(Xm, 8, 13)); l = mu[:, c4] - mu[:, c3]
        for s in np.unique(subj): l[subj == s] -= l[subj == s].mean()            # remove each subject's own baseline asymmetry
        return l
    def d(l, yy): a, b = l[yy == 0], l[yy == 1]; return float((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
    rows = []
    for name, fn in methods.items():
        Xm = X if name == 'Raw' else fn(X); l = li(Xm)
        rows.append(dict(method=name, d_all=d(l, y), d_contam=d(l[~clean], y[~clean]), d_clean=d(l[clean], y[clean])))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--eoec'); p.add_argument('--mi'); p.add_argument('--ckpt'); p.add_argument('--out', default='outputs/physio'); a = p.parse_args()
    methods = get_methods(a.ckpt); pd.set_option('display.width', 200)
    if a.eoec:
        d = np.load(a.eoec); X, y, subj = d['X'].astype(np.float32), d['y'], d['subj'];  clean = d['clean'].astype(bool) if 'clean' in d else keep_mask(X)
        df, ref = eoec_report(X, y, subj, clean, methods); df.to_csv(a.out + '_eoec.csv', index=False)
        print('\nEO vs EC. alpha_react_err = distance from the clean-epoch reactivity (lower=better); acc_* = subject-wise decoding;'
              '\nratios on contaminated epochs: frontal_slow and temporal_hf should fall, occ_alpha and central_mu should stay near 1.')
        print(df.round(3).to_string(index=False))
    if a.mi:
        d = np.load(a.mi); X, y, subj = d['X'].astype(np.float32), d['y'], d['subj']; clean = keep_mask(X)
        df = mi_report(X, y, subj, clean, methods); df.to_csv(a.out + '_mi.csv', index=False)
        print(f'\nMotor imagery: {len(y)} epochs, {(~clean).sum()} contaminated. Mu lateralisation effect size (Cohen d, left vs right):')
        print(df.round(3).to_string(index=False))
