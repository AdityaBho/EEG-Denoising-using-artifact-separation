"""Bootstrap 95% confidence intervals (resampling test EPOCHS) for ARR / NIPI / Joint and PAIRED differences vs the proposed model.
Each method denoises the SAME contaminated epochs once; the bootstrap only resamples which epochs are scored.
NIPI here uses spectral, phase, connect, geometry, entropy (no ERP, and no task: resampling with replacement would put the same epoch
in both CV folds of the classifier and leak). So its values differ slightly from the main table; the comparison between methods is what counts.
usage: python bootstrap_ci.py --data data/eoec_clean.npz --ckpt outputs/best_nipdnet_lamx4.pt --snr 0 --B 100 --no-line"""
import os; os.makedirs('outputs', exist_ok=True)
import argparse, numpy as np, pandas as pd
import eegnipi.artifacts as AM
from eegnipi.artifacts import contaminate
from eegnipi.baselines import CLASSICAL
from eegnipi.nipi import nipi, artifact_suppression, joint_score
p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--ckpt'); p.add_argument('--snr', type=float, default=0)
p.add_argument('--kind', default='mixed'); p.add_argument('--B', type=int, default=100); p.add_argument('--no-line', action='store_true'); p.add_argument('--out', default='outputs/bootstrap')
p.add_argument('--n', type=int, default=0, help='use only first n epochs (testing)'); a = p.parse_args()
if a.no_line: AM.MIXED = ['eog', 'emg']
d = np.load(a.data); X, y, fs = d['X'].astype(np.float32), d['y'], int(d['fs'])
if a.n: X, y = X[:a.n], y[:a.n]
PARTS = ['spectral', 'phase', 'connect', 'geometry', 'entropy']
noisy, art, refs = contaminate(X, a.kind, a.snr, fs, 1)
methods = dict(CLASSICAL)
if a.ckpt:
    import torch
    from eegnipi.model import NIPDNet
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = NIPDNet(); net.load_state_dict(torch.load(a.ckpt, map_location='cpu')); net.to(dev).eval()
    def proposed(nz, rf, fs_):
        with torch.no_grad(): return np.concatenate([net(torch.tensor(nz[i:i + 64], device=dev))[0].cpu().numpy() for i in range(0, len(nz), 64)])
    methods['Proposed_NIPDNet'] = proposed
den = {k: np.asarray(f(noisy, refs, fs), dtype=np.float32) for k, f in methods.items()}
print('denoised with', list(den), f'| {len(X)} epochs, kind={a.kind}, SNR={a.snr} dB, B={a.B}')
def score(idx):
    out = {}
    for k, dn in den.items():
        s = artifact_suppression(X[idx], noisy[idx], dn[idx]); n = nipi(X[idx], dn[idx], y[idx], fs, parts=PARTS)['NIPI']
        out[k] = (s['ARR'], n, joint_score(s['ARR'], n))
    return out
rng = np.random.default_rng(0); point = score(np.arange(len(X))); boot = []
for b in range(a.B):
    boot.append(score(rng.integers(0, len(X), len(X))))
    if (b + 1) % 10 == 0: print(f'  bootstrap {b + 1}/{a.B}', flush=True)
rows = []
for k in den:
    r = dict(method=k)
    for j, m in enumerate(['ARR', 'NIPI', 'Joint']):
        v = np.array([bb[k][j] for bb in boot]); r[m] = round(point[k][j], 3); r[m + '_CI'] = f'[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]'
    rows.append(r)
df = pd.DataFrame(rows).sort_values('Joint', ascending=False); df.to_csv(a.out + '_ci.csv', index=False)
pd.set_option('display.width', 250); print('\n95% bootstrap CIs (point estimate on all epochs):'); print(df.to_string(index=False))
if 'Proposed_NIPDNet' in den:
    print('\nPaired difference Proposed - method (95% CI, and share of bootstraps where Proposed is higher):')
    for k in den:
        if k == 'Proposed_NIPDNet': continue
        for j, m in enumerate(['NIPI', 'Joint'], 1):
            dd = np.array([bb['Proposed_NIPDNet'][j] - bb[k][j] for bb in boot])
            print(f'  vs {k:12s} {m:5s}: {dd.mean():+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]  P(better)={np.mean(dd > 0):.2f}')
