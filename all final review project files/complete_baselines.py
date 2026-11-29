"""Add EMD and DAE to the existing EEG NIPI benchmark without replacing its checkpoint.
Run from the project directory containing eegnipi/ and data/.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import eegnipi.artifacts as AM
from eegnipi.baselines import CLASSICAL
from eegnipi.evaluate import evaluate_methods
from eegnipi.model import NIPDNet

K5 = ['spectral', 'phase', 'connect', 'geometry', 'entropy']
KINDS = ['eog', 'emg', 'motion', 'mixed']

class EEGAutoencoder(nn.Module):
    # Same architecture as the existing notebook baseline.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(19, 32, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 16, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Upsample(scale_factor=2), nn.Conv1d(16, 32, 7, padding=3), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv1d(32, 19, 7, padding=3))
    def forward(self, x):
        return self.net(x)


def emd_baseline(noisy, refs, fs):
    # Reproduce the notebook's fixed heuristic, not a tuned EMD method.
    from PyEMD import EMD
    flat = noisy.reshape(-1, noisy.shape[-1])
    out = np.empty_like(flat)
    for i, sig in enumerate(flat):
        imfs = EMD().emd(sig.astype(np.float64), max_imf=3)
        out[i] = imfs[1:-1].sum(axis=0) if len(imfs) > 2 else sig
    return out.reshape(noisy.shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-data', default='data/train_mix.npz')
    p.add_argument('--test-data', default='data/eoec_clean.npz')
    p.add_argument('--ckpt', default='outputs/best_nipdnet_final.pt')
    p.add_argument('--ae-ckpt', default='outputs/ae_matched.pt')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--reuse-ae', action='store_true')
    p.add_argument('--headline-only', action='store_true')
    p.add_argument('--out', default='outputs/extended_baseline_nipi5.csv')
    a = p.parse_args()
    from PyEMD import EMD  # fail early if missing
    for name in (a.train_data, a.test_data, a.ckpt):
        if not Path(name).is_file(): raise FileNotFoundError(name)
    if a.reuse_ae and not Path(a.ae_ckpt).is_file(): raise FileNotFoundError(a.ae_ckpt)
    if a.epochs < 1 and not a.reuse_ae: raise ValueError('epochs must be positive')
    AM.MIXED = ['eog', 'emg']
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev, flush=True)
    ae = EEGAutoencoder().to(dev)
    if not a.reuse_ae:
        with np.load(a.train_data) as d:
            X = d['X'].astype(np.float32); fs = int(d['fs'])
        split = int(.85 * len(X)); tr = np.arange(split); va = np.arange(split, len(X))
        print('DAE train:', len(tr), 'validation:', len(va), flush=True)
        if len(tr) < 16 or not len(va): raise ValueError('Insufficient training or validation data')
        opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
        lossfn = nn.MSELoss(); best = float('inf'); history = []
        nv = AM.contaminate(X[va], 'mixed', 0, fs, 123)[0]
        Path(a.ae_ckpt).parent.mkdir(parents=True, exist_ok=True)
        for ep in range(a.epochs):
            ae.train(); perm = rng.permutation(tr); train_losses = []
            for i in range(0, len(perm)-15, 16):
                idx = perm[i:i+16]; seed = int(rng.integers(10**9)); r = np.random.default_rng(seed)
                kind = str(r.choice(KINDS)); snr = r.uniform(-5, 5)
                noisy = AM.contaminate(X[idx], kind, snr, fs, seed)[0]
                x = torch.tensor(noisy, device=dev); y = torch.tensor(X[idx], device=dev)
                opt.zero_grad(); loss = lossfn(ae(x), y); loss.backward()
                torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0); opt.step()
                train_losses.append(loss.item())
            ae.eval()
            with torch.no_grad():
                val = lossfn(ae(torch.tensor(nv, device=dev)), torch.tensor(X[va], device=dev)).item()
            if not np.isfinite(val): raise RuntimeError('Nonfinite DAE validation loss')
            if val < best:
                best = val; torch.save(ae.state_dict(), a.ae_ckpt)
            history.append(dict(epoch=ep+1, train_mse=np.mean(train_losses), val_mse=val))
            if ep == 0 or (ep+1)%5 == 0 or ep+1 == a.epochs:
                print(f'DAE epoch {ep+1:02d}: train MSE={np.mean(train_losses):.4f}, val MSE={val:.4f}', flush=True)
        pd.DataFrame(history).to_csv(Path(a.ae_ckpt).with_suffix('.csv'), index=False)
    ae.load_state_dict(torch.load(a.ae_ckpt, map_location=dev)); ae.eval()
    net = NIPDNet().to(dev); net.load_state_dict(torch.load(a.ckpt, map_location=dev)); net.eval()
    def predict(model, noisy, residual):
        with torch.no_grad():
            ys=[]
            for i in range(0,len(noisy),64):
                pred=model(torch.as_tensor(noisy[i:i+64], dtype=torch.float32, device=dev))
                ys.append((pred[0] if residual else pred).cpu().numpy())
        return np.concatenate(ys)
    methods = {**CLASSICAL,
        'Proposed_NIPDNet': lambda nz, rf, fs: predict(net, nz, True),
        'Denoising_Autoencoder': lambda nz, rf, fs: predict(ae, nz, False),
        'EMD': emd_baseline}
    with np.load(a.test_data) as d:
        X = d['X'].astype(np.float32); y = d['y']; fs = int(d['fs'])
    print('Test:', X.shape, 'fs:', fs, flush=True)
    cases = [('mixed', 0)] if a.headline_only else [(k,s) for k in ['eog','emg','motion','line','mixed'] for s in [-5,0,5]]
    rows=[]; Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for kind,snr in cases:
        print(f'\n{kind} {snr:+d} dB', flush=True)
        df,_=evaluate_methods(X,y,methods,fs,kind,snr,seed=1,parts=K5)
        df=df.rename(columns={'NIPI':'NIPI5','Joint':'Joint5'}).drop(columns=['erp','task'],errors='ignore')
        rows.append(df); pd.concat(rows,ignore_index=True).to_csv(a.out,index=False)
        print(df[['method','ARR','RMSE','CC','SNR_gain_dB','NIPI5','Joint5']].round(3).sort_values('Joint5',ascending=False).to_string(index=False),flush=True)
    print('\nSaved:', a.out, flush=True)

if __name__ == '__main__': main()
