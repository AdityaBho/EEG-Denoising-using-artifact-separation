"""Blink-dominant subset check on EO/EC epochs (top 10% frontal/occipital slow-power ratio). frontal 1-4 Hz ratio after/before should fall, occipital alpha stay ~1.
usage: python blink_check.py --ckpt outputs/best_nipdnet_final.pt"""
import argparse, numpy as np
from physio_validation import get_methods, bandpow, chs
p = argparse.ArgumentParser(); p.add_argument('--ckpt'); p.add_argument('--data', default='data/eoec_all.npz'); a = p.parse_args()
X = np.load(a.data)['X'].astype(np.float32); fr, oc = chs(['Fp1', 'Fp2']), chs(['O1', 'O2'])
sl = bandpow(X, 1, 4); fo = sl[:, fr].mean(1) / sl[:, oc].mean(1); m = fo >= np.quantile(fo, 0.9); Xb = X[m]
print(f'blink-dominant epochs: {m.sum()}, median frontal ptp (uV) = {np.median(np.ptp(Xb[:, fr], -1)):.0f}, median Fp/O slow ratio = {np.median(fo[m]):.1f}')
for name, fn in get_methods(a.ckpt).items():
    Y = Xb if name == 'Raw' else fn(Xb)
    r = lambda ch, lo, hi: np.median(bandpow(Y, lo, hi)[:, ch].mean(1) / bandpow(Xb, lo, hi)[:, ch].mean(1))
    print(f'{name:9s} frontal 1-4 Hz ratio = {r(fr, 1, 4):.3f}   occipital alpha ratio = {r(oc, 8, 13):.3f}')
