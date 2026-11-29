"""Biosource CASE STUDY (2 averaged epileptic spikes + one real ictal segment). Not a benchmark: n is tiny.
 A) SPIKE PRESERVATION (semi-synthetic): the clean spike (spike1) is repeated REP times, artifacts (eog / emg / mixed at SNR -5,0,5 dB) are added with
    a different random draw for every copy, every method denoises, and we measure around the spike (+-0.25 s):
      amp_ratio = peak |den| / peak |clean| on the spike's main channel (1 = preserved), lat_ms = |peak latency shift|, win_cc = waveform correlation
    plus ARR and NIPI5 (spectral, phase, connect, geometry, entropy) over all copies.  NIPI5/Joint5 as in nipi_validation.py.
 B) REAL ICTAL segment (no ground truth, qualitative): relative change, band-power ratios and a figure per method.
usage: python biosource_case.py --data data/biosource.npz --ckpt outputs/best_nipdnet_lamx4.pt --out outputs/biosource"""
import os; os.makedirs('outputs', exist_ok=True)
import argparse, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import welch
import eegnipi.artifacts as AM
from eegnipi.artifacts import contaminate
from eegnipi.baselines import CLASSICAL
from eegnipi.montage import IDX, CH
from eegnipi.nipi import nipi, artifact_suppression, joint_score
p = argparse.ArgumentParser(); p.add_argument('--data', default='data/biosource.npz'); p.add_argument('--ckpt'); p.add_argument('--rep', type=int, default=80)
p.add_argument('--out', default='outputs/biosource'); a = p.parse_args(); AM.MIXED = ['eog', 'emg']
d = np.load(a.data); XS_ALL, PK_ALL, XI, fs = d['X_spike'].astype(np.float32), d['spike_peak'], d['X_ictal'].astype(np.float32), int(d['fs'])
XS, PK = XS_ALL[:1], PK_ALL[:1]          # spike1 = clean neural spike (reference). spike2 is dominated by a large frontal slow wave (Fp/O slow-power ratio 14 vs 1.7) -> treated as a REAL contaminated epoch (part C)
methods = {k: v for k, v in CLASSICAL.items()}
if a.ckpt:
    import torch
    from eegnipi.model import NIPDNet
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = NIPDNet(); net.load_state_dict(torch.load(a.ckpt, map_location='cpu')); net.to(dev).eval()
    def proposed(nz, rf, fs_):
        with torch.no_grad(): return np.concatenate([net(torch.tensor(nz[i:i + 64], dtype=torch.float32, device=dev))[0].cpu().numpy() for i in range(0, len(nz), 64)])
    methods['Proposed_NIPDNet'] = proposed
# ---------------- A) spike preservation ----------------
K5 = ['spectral', 'phase', 'connect', 'geometry', 'entropy']; HW = int(0.25 * fs)
clean = np.repeat(XS, a.rep, axis=0); pk = np.repeat(PK, a.rep); lab = np.repeat(np.arange(len(XS)), a.rep)
def win(x): return np.stack([x[i, :, max(0, p_ - HW):p_ + HW] for i, p_ in enumerate(pk)])
mainch = np.array([np.abs(win(clean)[i]).max(1).argmax() for i in range(len(clean))])
def spike_metrics(den):
    wc, wd = win(clean), win(den); amp, lat, cc = [], [], []
    for i in range(len(clean)):
        c, y = wc[i, mainch[i]], wd[i, mainch[i]]; amp.append(np.abs(y).max() / (np.abs(c).max() + 1e-9))
        lat.append(abs(int(np.abs(y).argmax()) - int(np.abs(c).argmax())) / fs * 1000)
        cc.append(np.corrcoef(wc[i].ravel(), wd[i].ravel())[0, 1])
    return np.median(amp), np.median(lat), np.median(cc)
rows, ex = [], {}
for ki, kind in enumerate(['eog', 'emg', 'mixed']):
    for snr in [-5, 0, 5]:
        noisy, art, refs = contaminate(clean, kind, snr, fs, seed=100 + ki)
        for name, f in methods.items():
            den = noisy if name == 'Noisy_input' else np.asarray(f(noisy, refs, fs), dtype=np.float32)
            am, la, cc = spike_metrics(den); s = artifact_suppression(clean, noisy, den); n = nipi(clean, den, lab, fs, parts=K5)['NIPI']
            rows.append(dict(kind=kind, snr=snr, method=name, amp_ratio=am, lat_ms=la, win_cc=cc, ARR=s['ARR'], NIPI5=n, Joint5=joint_score(s['ARR'], n)))
            if kind == 'mixed' and snr == 0: ex[name] = den[0]
        print(f'  done {kind} {snr:+d} dB', flush=True)
df = pd.DataFrame(rows); df.to_csv(a.out + '_spike.csv', index=False); pd.set_option('display.width', 200)
print('\nA) SPIKE PRESERVATION, mean over kind x SNR (amp_ratio near 1, lat_ms near 0, win_cc near 1 = spike preserved):')
print(df.groupby('method')[['amp_ratio', 'lat_ms', 'win_cc', 'ARR', 'NIPI5', 'Joint5']].mean().round(3).sort_values('Joint5', ascending=False).to_string())
print('\nA) mixed artifacts, 0 dB only:'); print(df[(df.kind == 'mixed') & (df.snr == 0)].set_index('method')[['amp_ratio', 'lat_ms', 'win_cc', 'ARR', 'NIPI5', 'Joint5']].round(3).to_string())
t = (np.arange(2 * HW) - HW) / fs * 1000; c0 = mainch[0]; lo, hi = max(0, pk[0] - HW), pk[0] + HW
fig, ax = plt.subplots(1, 1, figsize=(9, 3.6)); ax.plot(t, clean[0, c0, lo:hi], 'k', lw=2.6, alpha=.3, label='Clean spike')
noisy0 = contaminate(clean, 'mixed', 0, fs, seed=102)[0][0]; ax.plot(t, noisy0[c0, lo:hi], color='tab:orange', lw=.8, label='Noisy (0 dB)')
for nm, st in [('ICA', '--'), ('Wavelet', ':'), ('Proposed_NIPDNet', '-')]:
    if nm in ex: ax.plot(t, ex[nm][c0, lo:hi], ls=st, lw=1.5, label=nm)
ax.set_xlabel('ms around spike peak'); ax.set_ylabel(f'{CH[c0]} (uV)'); ax.legend(ncol=5, fontsize=8); ax.set_title('Spike 1 under mixed artifacts (0 dB)'); fig.tight_layout(); fig.savefig(a.out + '_spike.png', dpi=150); plt.close(fig)
# ---------------- B) real ictal segment (qualitative) ----------------
def bp(x, lo, hi, chs):
    f, P = welch(x, fs, nperseg=256, axis=-1); return P[..., (f >= lo) & (f < hi)].mean(-1)[:, [IDX[c] for c in chs]].mean(1)
XB = np.concatenate([XI, XS_ALL[1:2]]); nI = len(XI); R = []; outs = {'Raw': XB}
for name, f in methods.items():
    if name in ('Noisy_input', 'NLMS'): continue                       # NLMS needs an artifact reference; none exists for real data
    outs[name] = np.asarray(f(XB, None, fs), dtype=np.float32)
def table(sl):
    R = []
    for name, Y in outs.items():
        Xr, Yr = XB[sl], Y[sl]; r = lambda chs, lo, hi: float(np.median(bp(Yr, lo, hi, chs) / bp(Xr, lo, hi, chs)))
        R.append(dict(method=name, rel_change=float(np.median(np.linalg.norm((Yr - Xr).reshape(len(Xr), -1), axis=1) / np.linalg.norm(Xr.reshape(len(Xr), -1), axis=1))),
                      frontal_1_4=r(['Fp1', 'Fp2'], 1, 4), temporal_30_45=r(['T3', 'T4'], 30, 45), alpha_8_13=r(['O1', 'O2', 'Pz'], 8, 13), beta_13_30=r(['C3', 'Cz', 'C4'], 13, 30),
                      fp_peak_uV=float(np.abs(Yr[:, [IDX['Fp1'], IDX['Fp2']]]).max())))
    return pd.DataFrame(R)
rd = table(slice(0, nI)); rd.to_csv(a.out + '_ictal.csv', index=False)
print('\nB) REAL ICTAL (3 epochs, no ground truth). Ratios of band power after/before (1 = unchanged); rel_change = |y-x|/|x|:'); print(rd.round(3).to_string(index=False))
rc = table(slice(nI, nI + 1)); rc.to_csv(a.out + '_spike2.csv', index=False)
print('\nC) spike2 = REAL contaminated epoch (large frontal slow wave). frontal_1_4 should FALL, alpha/beta stay near 1; fp_peak_uV = max |Fp1,Fp2|:'); print(rc.round(3).to_string(index=False))
fig, axs = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True); tt2 = np.arange(XB.shape[-1]) / fs
for ax, ch in zip(axs, ['Fp1', 'T3']):
    for nm, Y in outs.items(): ax.plot(tt2, Y[nI, IDX[ch]], lw=1.6 if nm == 'Proposed_NIPDNet' else .8, alpha=.35 if nm == 'Raw' else 1, color='k' if nm == 'Raw' else None, label=nm)
    ax.set_ylabel(ch + ' (uV)')
axs[0].legend(ncol=5, fontsize=8); axs[-1].set_xlabel('s'); fig.suptitle('Biosource spike2 (real frontal slow wave)'); fig.tight_layout(); fig.savefig(a.out + '_spike2.png', dpi=150); plt.close(fig)
tt = np.arange(XB.shape[-1]) / fs; fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for ax, ch in zip(axs, ['Fp1', 'T4', 'Cz']):
    for nm, Y in outs.items(): ax.plot(tt, Y[0, IDX[ch]], lw=1.6 if nm == 'Proposed_NIPDNet' else .8, alpha=.35 if nm == 'Raw' else 1, color='k' if nm == 'Raw' else None, label=nm)
    ax.set_ylabel(ch + ' (uV)')
axs[0].legend(ncol=5, fontsize=8); axs[-1].set_xlabel('s'); fig.suptitle('Biosource ictal segment, epoch 0'); fig.tight_layout(); fig.savefig(a.out + '_ictal.png', dpi=150); plt.close(fig)
print('\nsaved', a.out + '_spike.csv/_spike.png/_ictal.csv/_ictal.png/_spike2.csv/_spike2.png')
