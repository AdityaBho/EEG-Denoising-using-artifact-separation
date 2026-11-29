"""Validation of the NIPI metric itself on real clean epochs (semi-synthetic contamination), over methods x kinds x SNRs.
  1. weight sensitivity: Kendall tau between the equal-weight ranking and rankings under random Dirichlet weights (rank_stability)
  2. r0 sensitivity: every component score s is rescaled s -> s**(1/c), i.e. r0 -> c*r0, for c in 0.5..2; ranking agreement with c = 1
  3. NIPI vs downstream decoding accuracy (Spearman), over all (method, kind, SNR) points and within each condition.
     NIPI here EXCLUDES the task component (and ERP), so the correlation with decoding accuracy is not circular.
usage: python nipi_validation.py --data data/eoec_clean.npz --ckpt outputs/best_nipdnet_lamx4.pt --no-line"""
import os; os.makedirs('outputs', exist_ok=True)
import argparse, numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
import eegnipi.artifacts as AM
from eegnipi.artifacts import contaminate
from eegnipi.baselines import CLASSICAL
from eegnipi.nipi import nipi, artifact_suppression, joint_score, aggregate, rank_stability
p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--ckpt'); p.add_argument('--no-line', action='store_true')
p.add_argument('--kinds', nargs='*', default=['eog', 'emg', 'mixed']); p.add_argument('--snrs', nargs='*', type=float, default=[-5, 0, 5])
p.add_argument('--out', default='outputs/nipi_validation'); p.add_argument('--n', type=int, default=0); a = p.parse_args()
if a.no_line: AM.MIXED = ['eog', 'emg']
d = np.load(a.data); X, y, fs = d['X'].astype(np.float32), d['y'], int(d['fs'])
if a.n: X, y = X[:a.n], y[:a.n]
methods = dict(CLASSICAL)
if a.ckpt:
    import torch
    from eegnipi.model import NIPDNet
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = NIPDNet(); net.load_state_dict(torch.load(a.ckpt, map_location='cpu')); net.to(dev).eval()
    def proposed(nz, rf, fs_):
        with torch.no_grad(): return np.concatenate([net(torch.tensor(nz[i:i + 64], device=dev))[0].cpu().numpy() for i in range(0, len(nz), 64)])
    methods['Proposed_NIPDNet'] = proposed
K5 = ['spectral', 'phase', 'connect', 'geometry', 'entropy']; rows = []
for kind in a.kinds:
    for snr in a.snrs:
        noisy, art, refs = contaminate(X, kind, snr, fs, 1)
        for name, f in methods.items():
            den = np.asarray(f(noisy, refs, fs), dtype=np.float32); n = nipi(X, den, y, fs, parts=K5 + ['task']); s = artifact_suppression(X, noisy, den)
            rows.append(dict(kind=kind, snr=snr, method=name, ARR=s['ARR'], acc_den=n['acc_den'], **{k: n[k] for k in K5 + ['task']}))
        print(f'  done {kind} {snr:+.0f} dB', flush=True)
df = pd.DataFrame(rows); df['NIPI5'] = [aggregate({k: r[k] for k in K5}) for r in rows]; df['Joint5'] = [joint_score(r.ARR, r.NIPI5) for r in df.itertuples()]
df.to_csv(a.out + '.csv', index=False); conds = list(df.groupby(['kind', 'snr']))
print(f'\n{len(df)} points = {len(methods)} methods x {len(conds)} conditions. NIPI5 = geometric mean of {K5}')
# 1 weight sensitivity
t = [rank_stability({r.method: {k: getattr(r, k) for k in K5} for r in g.itertuples()}, n=500) for _, g in conds]
print(f'\n1) Weight sensitivity (random Dirichlet weights): Kendall tau vs equal weights, mean over conditions = {np.mean([x[0] for x in t]):.2f}, worst single draw = {np.min([x[1] for x in t]):.2f}')
# 2 r0 sensitivity
print('\n2) r0 sensitivity (s -> s**(1/c)); mean Kendall tau of NIPI ranking vs c=1, and how often Proposed is #1 on Joint:')
for c in [0.5, 0.75, 1.0, 1.5, 2.0]:
    taus, top = [], 0
    for _, g in conds:
        base = g.NIPI5.values; alt = np.array([aggregate({k: v ** (1 / c) for k, v in zip(K5, r)}) for r in g[K5].values]); taus.append(kendalltau(base, alt)[0])
        j = np.array([joint_score(ar, ni) for ar, ni in zip(g.ARR, alt)]); top += (g.method.values[j.argmax()] == 'Proposed_NIPDNet')
    print(f'   c={c:4.2f}: tau = {np.nanmean(taus):.2f}   Proposed best Joint in {top}/{len(conds)} conditions')
# 3 NIPI vs downstream accuracy
ok = df.acc_den.notna(); r_all = spearmanr(df.NIPI5[ok], df.acc_den[ok])[0]
r_in = np.nanmean([spearmanr(g.NIPI5, g.acc_den)[0] for _, g in conds])
print(f'\n3) NIPI5 vs decoding accuracy (acc_den): Spearman over all points = {r_all:.2f}; mean within-condition (across methods) = {r_in:.2f}')
print('   per component, Spearman with acc_den (all points):', {k: round(float(spearmanr(df[k][ok], df.acc_den[ok])[0]), 2) for k in K5})
print('\n4) Spearman between components (all points):'); print(df[K5].corr(method='spearman').round(2).to_string())
