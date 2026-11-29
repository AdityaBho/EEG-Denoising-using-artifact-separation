"""Biosource -> 128 Hz, 19-channel epochs in OUR channel order (eegnipi.montage.CH). Files: sig_ictal.mat (21 x 2500), spike1/2.mat (19 x 1281, averaged spikes).
Sampling rates are taken from the dataset's own plotting scripts: eegplot.m fs=256 (raw ictal), eegplotavr.m fs=250 (averaged spikes). CONFIRM against the dataset description.
Channel orders come from meas19chch.m (spikes) and meas21avr.m (ictal; extra T1/T2 dropped; its '02' is O2).
Outputs data/biosource.npz: X_spike (2,19,512) with spike peak in the middle where possible, spike_peak (2,), X_ictal (3,19,512) (50% overlap), fs=128.
usage: python build_biosource.py --dir /kaggle/input/datasets/adityabhoy/biosourceeegdataset/Biosource --out data/biosource.npz"""
import argparse, os, numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from eegnipi.montage import CH
ORD19 = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz', 'Pz']
ORD21 = ['Fp2', 'F8', 'T4', 'T6', 'O2', 'F4', 'C4', 'P4', 'Fz', 'Cz', 'Pz', 'Fp1', 'F7', 'T3', 'T5', 'O1', 'F3', 'C3', 'P3', 'T2', 'T1']
FS_SPIKE, FS_ICTAL, FS, L = 250, 256, 128, 512
def reorder(A, order): return A[[order.index(c) for c in CH]]
def demean(A): return A - A.mean(-1, keepdims=True)
p = argparse.ArgumentParser(); p.add_argument('--dir', required=True); p.add_argument('--out', default='data/biosource.npz'); a = p.parse_args()
sp, pk = [], []
for n in ('spike1', 'spike2'):
    A = reorder(loadmat(os.path.join(a.dir, n + '.mat'))['sig_av'].astype(np.float64), ORD19)
    w = int(4 * FS_SPIKE); peak = int(np.abs(A).max(0).argmax()); s = int(np.clip(peak - w // 2, 0, A.shape[1] - w))
    seg = resample_poly(demean(A[:, s:s + w]), FS, FS_SPIKE, axis=1); assert seg.shape[1] == L, seg.shape
    sp.append(seg.astype(np.float32)); pk.append(int(round((peak - s) * FS / FS_SPIKE)))
S = reorder(loadmat(os.path.join(a.dir, 'sig_ictal.mat'))['sig_ictal'].astype(np.float64), ORD21)
S = resample_poly(S, FS, FS_ICTAL, axis=1); ic = np.stack([demean(S[:, i:i + L]) for i in range(0, S.shape[1] - L + 1, L // 2)]).astype(np.float32)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
np.savez(a.out, X_spike=np.stack(sp), spike_peak=np.array(pk), X_ictal=ic, fs=FS)
print('spikes', np.stack(sp).shape, 'peak sample (of 512):', pk, '| ictal epochs', ic.shape)
print('spike ptp (uV, median over channels):', [round(float(np.median(np.ptp(s, -1))), 1) for s in sp], '| ictal ptp:', [round(float(np.median(np.ptp(e, -1))), 1) for e in ic])
