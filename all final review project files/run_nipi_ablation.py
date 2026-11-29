"""Matched NIPDNet loss/feedback ablation. Run from existing project root.
All variants use the same architecture, seed, data split, contamination stream,
L1 reconstruction and auxiliary artifact classification. Only preservation
losses and feedback differ. No ERP or task metric is used for selection.
Outputs are isolated from original checkpoints in outputs/ablation/.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import eegnipi.artifacts as AM
from eegnipi.model import NIPDNet, Projector
from eegnipi.losses import total_loss
from eegnipi.montage import laplacian
from eegnipi.nipi import nipi, artifact_suppression, joint_score
from eegnipi.evaluate import evaluate_methods

K5 = ['spectral', 'phase', 'connect', 'geometry', 'entropy']
TYPES = ['eog', 'emg', 'motion', 'line']
TRAIN_KINDS = ['eog', 'emg', 'motion', 'mixed']
NAMES = {'A': 'A_Rec_aux', 'B': 'B_Fixed_NIPI', 'C': 'C_Adaptive_NIPI'}
BASE = dict(rec=1., spec=2., phase=2., conn=2., cov=8., graph=.4, info=.4, type=.1)
FEEDBACK = {'spectral': 'spec', 'phase': 'phase', 'connect': 'conn',
            'geometry': 'cov', 'entropy': 'spec'}


def read_data(path):
    with np.load(path) as d:
        x, y, fs = d['X'].astype(np.float32), d['y'], int(d['fs'])
    if x.ndim != 3 or x.shape[1:] != (19, 512) or fs != 128 or len(y) != len(x):
        raise ValueError(f'Unexpected dataset: {path}: {x.shape}, fs={fs}')
    if not np.isfinite(x).all():
        raise ValueError(f'Nonfinite data: {path}')
    return x, y, fs


def predict(net, x, dev, bs=64):
    net.eval()
    with torch.no_grad():
        return np.concatenate([net(torch.as_tensor(x[i:i+bs], device=dev))[0].cpu().numpy()
                               for i in range(0, len(x), bs)])


def train(mode, seed, X, y, fs, a, dev, folder):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net, proj = NIPDNet().to(dev), Projector().to(dev)
    L = torch.tensor(laplacian(), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(proj.parameters()), lr=1e-3, weight_decay=1e-4)
    split = int(.85 * len(X)); tr = np.arange(split); va = np.arange(split, len(X))
    if len(tr) < a.bs or not len(va): raise ValueError('Too few training/validation epochs')
    weights = BASE.copy()
    if mode == 'A':
        for k in ('spec', 'phase', 'conn', 'cov', 'graph', 'info'): weights[k] = 0.
    val_noisy = AM.contaminate(X[va], 'mixed', 0, fs, 123)[0]
    ck = folder / 'best.pt'; history = folder / 'history.csv'
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(mode=mode, seed=seed, epochs=a.epochs, batch_size=a.bs, train=len(tr), val=len(va),
                initial_weights=weights.copy(), selection='validation Joint5', train_data=str(a.train_data))
    (folder / 'config.json').write_text(json.dumps(meta, indent=2))
    best = -float('inf'); rows = []
    print(f'\n{NAMES[mode]} seed={seed} train={len(tr)} val={len(va)}', flush=True)
    for ep in range(1, a.epochs+1):
        net.train(); proj.train(); perm = rng.permutation(tr); logs = []; recs = []
        used = weights.copy()
        for i in range(0, len(perm)-a.bs+1, a.bs):
            idx = perm[i:i+a.bs]; noise_seed = int(rng.integers(10**9))
            r = np.random.default_rng(noise_seed); kind = str(r.choice(TRAIN_KINDS)); snr = r.uniform(-5,5)
            noisy = AM.contaminate(X[idx], kind, snr, fs, noise_seed)[0]
            labels = np.zeros((len(idx),4), dtype=np.float32)
            for k in (AM.MIXED if kind == 'mixed' else [kind]): labels[:, TYPES.index(k)] = 1.
            nz, cl, ty = [torch.as_tensor(v, device=dev) for v in (noisy, X[idx], labels)]
            opt.zero_grad(); out = net(nz)
            if mode == 'A':
                rec = F.l1_loss(out[0], cl)
                loss = rec + used['type'] * F.binary_cross_entropy_with_logits(out[2], ty)
                rec_value = rec.item()
            else:
                loss, parts = total_loss(out, cl, ty, proj, used, fs, L)
                rec_value = parts['rec']
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss: {mode}, epoch {ep}')
            loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            logs.append(loss.item()); recs.append(rec_value)
        den = predict(net, val_noisy, dev)
        scores = nipi(X[va], den, y[va], fs, parts=K5)
        metrics = artifact_suppression(X[va], val_noisy, den)
        J = joint_score(metrics['ARR'], scores['NIPI'])
        if not np.isfinite(J): raise RuntimeError('Nonfinite validation Joint5')
        improved = J > best
        if improved:
            best = J; torch.save(net.state_dict(), ck)
            (folder / 'best_epoch.json').write_text(json.dumps(dict(epoch=ep, Joint5=J), indent=2))
        if mode == 'C':
            for comp, key in FEEDBACK.items():
                if np.isfinite(scores[comp]):
                    weights[key] = float(np.clip(weights[key]*np.exp(.2*(1-scores[comp])), .05, 20.))
        rows.append(dict(epoch=ep, train_loss=np.mean(logs), train_L1=np.mean(recs),
                         **metrics, NIPI5=scores['NIPI'], Joint5=J, **{k:scores[k] for k in K5},
                         **{'lambda_'+k:v for k,v in used.items()},
                         **{'next_lambda_'+k:v for k,v in weights.items()}))
        pd.DataFrame(rows).to_csv(history,index=False)
        print(f'  epoch {ep:02d} L1={np.mean(recs):.3f} ARR={metrics["ARR"]:.3f} NIPI5={scores["NIPI"]:.3f} Joint5={J:.3f}' + (' *' if improved else ''), flush=True)
    print(f'  Best validation Joint5={best:.4f} -> {ck}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-data',default='data/train_mix.npz'); p.add_argument('--test-data',default='data/eoec_clean.npz')
    p.add_argument('--out',default='outputs/ablation'); p.add_argument('--seeds',nargs='+',type=int,default=[0]); p.add_argument('--modes',nargs='+',choices=list(NAMES),default=list(NAMES))
    p.add_argument('--epochs',type=int,default=80); p.add_argument('--bs',type=int,default=16)
    p.add_argument('--eval-only',action='store_true'); p.add_argument('--headline-only',action='store_true')
    a = p.parse_args()
    if a.epochs<1 or a.bs<2: raise ValueError('epochs >= 1 and bs >= 2 required')
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.modes)) != len(a.modes): raise ValueError('Duplicate seeds or modes')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    AM.MIXED=['eog','emg']; root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    X,y,fs=read_data(a.train_data); Xt,yt,ft=read_data(a.test_data)
    if fs!=ft: raise ValueError('Sampling rates differ')
    print('Device:',dev,'training pool:',X.shape,'test:',Xt.shape,flush=True)
    # Complete training before accessing evaluation metrics. Do not silently overwrite checkpoints.
    for seed in a.seeds:
        for mode in a.modes:
            folder=root/f'seed_{seed}'/NAMES[mode]
            if not a.eval_only:
                if (folder/'best.pt').exists():
                    raise FileExistsError(f'{folder}/best.pt exists; use --eval-only, a new --out, or select remaining --modes')
                train(mode,seed,X,y,fs,a,dev,folder)
    cases=[('mixed',0)] if a.headline_only else [(k,s) for k in ['eog','emg','motion','line','mixed'] for s in [-5,0,5]]
    all_rows=[]
    for seed in a.seeds:
        methods={}
        for mode in a.modes:
            ck=root/f'seed_{seed}'/NAMES[mode]/'best.pt'
            net=NIPDNet().to(dev); net.load_state_dict(torch.load(ck,map_location=dev,weights_only=True)); net.eval()
            methods[NAMES[mode]]=lambda nz,refs,fs,net=net:predict(net,nz,dev)
        rows=[]
        for kind,snr in cases:
            df,_=evaluate_methods(Xt,yt,methods,fs,kind,snr,seed=1,parts=K5,verbose=False)
            df=df.rename(columns={'NIPI':'NIPI5','Joint':'Joint5'}).drop(columns=['erp','task'],errors='ignore'); df['seed']=seed
            rows.append(df)
            print(f'\nseed {seed} {kind} {snr:+d} dB\n'+df[['method','ARR','NIPI5','Joint5','RMSE']].round(4).to_string(index=False),flush=True)
        per=pd.concat(rows,ignore_index=True)
        per.to_csv(root/f'seed_{seed}'/('headline.csv' if a.headline_only else 'benchmark.csv'),index=False)
        all_rows.append(per)
    res=pd.concat(all_rows,ignore_index=True)
    suffix='headline' if a.headline_only else 'full'
    res.to_csv(root/f'ablation_{suffix}.csv',index=False)
    metrics=['ARR','RMSE','CC','SNR_gain_dB','NIPI5','Joint5']
    per_seed=res.groupby(['method','seed'])[metrics].mean(); per_seed.to_csv(root/f'ablation_{suffix}_per_seed.csv')
    summary=per_seed.groupby('method').agg(['mean','std']); summary.to_csv(root/f'ablation_{suffix}_summary.csv')
    print('\nMean over conditions and seeds:\n'+per_seed.groupby('method').mean().sort_values('Joint5',ascending=False).round(4).to_string(),flush=True)
    print('Saved:',root,flush=True)

if __name__=='__main__': main()
