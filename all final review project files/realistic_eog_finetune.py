"""Fine-tune Model B with training-subject-derived ocular proxy templates.
Run from existing Kaggle project root. Never modifies previous checkpoints.
Proxy templates are not measured EOG or verified artifact-only ground truth.
"""
import argparse, glob, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from eegnipi.model import NIPDNet, Projector
from eegnipi.montage import laplacian, IDX
from eegnipi.losses import total_loss
from eegnipi.nipi import nipi, artifact_suppression, joint_score
import eegnipi.artifacts as AM
from run_nipi_ablation import predict, read_data, BASE, K5, TYPES

FS=128
FR=[IDX['Fp1'],IDX['Fp2']]; OC=[IDX['O1'],IDX['O2']]; CTR=[IDX[x] for x in ['C3','Cz','C4']]
TMP=[IDX[x] for x in ['T3','T4','F7','F8']]

def rms(x): return np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True))

def extract(x):
    """Low-frequency rank-one proxy around frontal common excursion; conservative candidate screening."""
    z=sosfiltfilt(butter(3,[1,8],btype='bandpass',fs=FS,output='sos'),x,axis=-1)
    src=z[FR].mean(0); peak=int(np.argmax(np.abs(src)))
    if not 64 <= peak < len(src)-64: return None
    if np.ptp(src)<150 or np.mean(z[FR]**2)<4*max(np.mean(z[OC]**2),1e-9): return None
    if np.corrcoef(z[FR])[0,1]<.65: return None
    # Cosine taper, zero outside 1.6-second window; remove mean in final proxy.
    dist=np.abs(np.arange(len(src))-peak); win=np.clip((102-dist)/26,0,1)
    win=.5-.5*np.cos(np.pi*win)
    s=src*win; den=np.dot(s,s)
    if den<1e-6: return None
    gains=(z*win[None,:])@s/den
    gains=np.clip(gains,-.75,1.75)
    if np.min(gains[FR])<.3: return None
    a=gains[:,None]*s[None,:]; a-=a.mean(-1,keepdims=True)
    power=np.sqrt(np.mean(a*a))
    if not np.isfinite(power) or power<1e-6: return None
    return (a/power).astype(np.float32)

def build_bank(lo,hi,root):
    from data_real import load
    files={}
    for f in sorted(glob.glob('/kaggle/input/**/S*R*.edf',recursive=True)):
        m=re.fullmatch(r'S(\d{3})R0[12]\.edf',Path(f).name,re.I)
        if m and lo<=int(m.group(1))<=hi: files.setdefault(Path(f).name,f)
    if not files: raise RuntimeError(f'No EO/EC EDFs for subjects {lo}-{hi}')
    bank=[]; ids=[]; logs=[]
    for fn,f in sorted(files.items()):
        try: x,_=load(f,'continuous')
        except Exception as e: print('skip',fn,repr(e),flush=True); continue
        candidates=[]
        for i,epoch in enumerate(x):
            a=extract(epoch)
            if a is not None: candidates.append((a,i))
        # Limit contributions from each recording, deterministically.
        for a,i in candidates[:6]: bank.append(a); ids.append(fn[:4]); logs.append(dict(file=fn,epoch=i))
    if len(bank)<10 or len(set(ids))<3: raise RuntimeError(f'Insufficient proxy templates: {len(bank)} from {len(set(ids))} subjects ({lo}-{hi})')
    bank=np.stack(bank); np.savez(root/f'proxy_{lo}_{hi}.npz',X=bank,subj=np.array(ids)); pd.DataFrame(logs).to_csv(root/f'proxy_{lo}_{hi}.csv',index=False)
    print('Proxy bank:',lo,hi,bank.shape,'subjects',len(set(ids)),flush=True)
    return bank

def empirical(x,bank,snr,rng,mixed=False):
    a=bank[rng.integers(len(bank),size=len(x))].copy()
    a*=rng.choice([-1.,1.],size=(len(x),1,1)).astype(np.float32)
    # Small time shifts without wrapping; retain artifact morphology.
    for i in range(len(a)):
        k=int(rng.integers(-24,25)); a[i]=np.roll(a[i],k,axis=-1)
        if k>0: a[i,:,:k]=0
        elif k<0: a[i,:,k:]=0
    a*=rms(x)/np.maximum(rms(a),1e-8)/10**(snr/20)
    if mixed:
        # Independently added moderate EMG; SNR specifies EOG alone here.
        _,emg,_=AM.contaminate(x,'emg',float(rng.uniform(0,5)),FS,int(rng.integers(10**9)))
        a+=emg
    return (x+a).astype(np.float32)

def scale(x,target): return np.maximum(rms(x)/target,1.).astype(np.float32)

def norm_predict(net,x,dev,target):
    s=scale(x,target); return predict(net,x/s,dev)*s

def score(x,nz,y,lab):
    a=artifact_suppression(x,nz,y); n=nipi(x,y,lab,FS,parts=K5)
    return dict(**a,NIPI5=n['NIPI'],Joint5=joint_score(a['ARR'],n['NIPI']),**{k:n[k] for k in K5})

def val_cases(x,bank):
    return [(f'old_{k}_{snr}',AM.contaminate(x,k,snr,FS,123)[0]) for k,snr in [('mixed',0),('emg',0),('motion',0)]]+[(f'proxy_eog_{s}',empirical(x,bank,s,np.random.default_rng(456))) for s in [-10,-20]]

def train(net, X,y,bank,vbank,target,dev,root,epochs,seed):
    split=int(.85*len(X)); xv=X[split:]; yv=y[split:]; cases=val_cases(xv,vbank)
    torch.manual_seed(seed); rng=np.random.default_rng(seed); proj=Projector().to(dev)
    opt=torch.optim.AdamW(list(net.parameters())+list(proj.parameters()),lr=2e-4,weight_decay=1e-4)
    L=torch.tensor(laplacian(),dtype=torch.float32,device=dev); best=-np.inf; logs=[]
    for ep in range(epochs+1):
        losses=[]
        if ep:
            net.train(); proj.train(); order=rng.permutation(split)
            for i in range(0,len(order)-15,16):
                x=X[order[i:i+16]]; labels=np.zeros((len(x),4),np.float32); r=rng.random()
                if r<.5:
                    mix=rng.random()<.3; nz=empirical(x,bank,float(rng.uniform(-20,5)),rng,mix)
                    labels[:,0]=1; labels[:,1]=float(mix)
                elif r<.9:
                    k=str(rng.choice(['eog','emg','motion','mixed'])); nz=AM.contaminate(x,k,float(rng.uniform(-5,5)),FS,int(rng.integers(10**9)))[0]
                    for t in (AM.MIXED if k=='mixed' else [k]): labels[:,TYPES.index(t)]=1
                else: nz=x.copy()
                s=scale(nz,target); a,b,c=[torch.as_tensor(v,device=dev) for v in (nz/s,x/s,labels)]
                opt.zero_grad(); loss,_=total_loss(net(a),b,c,proj,BASE,FS,L)
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); losses.append(loss.item())
        results={name:score(xv,nz,norm_predict(net,nz,dev,target),yv) for name,nz in cases}
        old=np.mean([r['Joint5'] for k,r in results.items() if k.startswith('old')]); severe=np.mean([r['Joint5'] for k,r in results.items() if k.startswith('proxy')]); identity=nipi(xv,norm_predict(net,xv,dev,target),yv,FS,parts=K5)['NIPI']
        objective=.45*old+.45*severe+.1*identity
        if not np.isfinite(objective): raise RuntimeError('Nonfinite validation score')
        improved=objective>best
        if improved:
            best=objective; torch.save(net.state_dict(),root/'best_realistic_eog.pt'); (root/'best_epoch.json').write_text(json.dumps(dict(epoch=ep,objective=float(best)),indent=2))
        logs.append(dict(epoch=ep,train_loss=np.mean(losses) if losses else np.nan,old_joint5=old,proxy_joint5=severe,clean_nipi5=identity,selection=objective,**{k:r['Joint5'] for k,r in results.items()})); pd.DataFrame(logs).to_csv(root/'history.csv',index=False)
        print(f'epoch {ep:02d}: old Joint5={old:.4f} proxy Joint5={severe:.4f} clean NIPI5={identity:.4f} selection={objective:.4f}'+(' *' if improved else ''),flush=True)

def real_diagnostic(methods,root):
    from physio_validation import bandpow, get_methods
    with np.load('data/eoec_all.npz') as d: x=d['X'].astype(np.float32); subjects=d['subj']
    p=bandpow(x,1,4); ratio=p[:,FR].mean(1)/np.maximum(p[:,OC].mean(1),1e-12); mask=ratio>=np.quantile(ratio,.9); x=x[mask]
    print('Real diagnostic:',x.shape,'subjects',len(set(subjects[mask])),flush=True)
    methods={**get_methods(None),**methods}; rows=[]; out={}
    def pr(y,c,l,h): return float(np.median(bandpow(y,l,h)[:,c].mean(1)/np.maximum(bandpow(x,l,h)[:,c].mean(1),1e-12)))
    for name,fn in methods.items():
        y=fn(x); out[name]=y; rows.append(dict(method=name,frontal_slow_ratio=pr(y,FR,1,4),occipital_alpha_ratio=pr(y,OC,8,13),central_mu_ratio=pr(y,CTR,8,13),temporal_hf_ratio=pr(y,TMP,30,45),relative_signal_change=np.linalg.norm(y-x)/np.linalg.norm(x)))
    pd.DataFrame(rows).to_csv(root/'real_blink.csv',index=False); print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)
    import matplotlib.pyplot as plt
    ix=np.argsort(np.ptp(x[:,FR],axis=-1).mean(1))[len(x)//2]; fig,axes=plt.subplots(len(out),1,figsize=(12,2*len(out)),sharex=True,sharey=True)
    for ax,(name,y) in zip(axes,out.items()): ax.plot(np.arange(x.shape[-1])/FS,y[ix,FR[0]]); ax.set_title(name); ax.set_ylabel('µV'); ax.grid(alpha=.2)
    axes[-1].set_xlabel('Time (s)'); fig.tight_layout(); fig.savefig(root/'real_blink.png',dpi=180); plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--epochs',type=int,default=25); p.add_argument('--seed',type=int,default=0); p.add_argument('--out',default='outputs/realistic_eog'); p.add_argument('--base',default='outputs/ablation/seed_0/B_Fixed_NIPI/best.pt'); p.add_argument('--eval-only',action='store_true'); a=p.parse_args()
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); ck=root/'best_realistic_eog.pt'; AM.MIXED=['eog','emg']; dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    X,y,fs=read_data('data/train_mix.npz'); xv=X[int(.85*len(X)):]; target=float(np.quantile(rms(AM.contaminate(xv,'eog',-5,FS,123)[0]),.95)); assert target>0
    base=NIPDNet().to(dev); base.load_state_dict(torch.load(a.base,map_location=dev,weights_only=True)); candidate=NIPDNet().to(dev); candidate.load_state_dict(base.state_dict())
    if not a.eval_only:
        if ck.exists(): raise FileExistsError(f'{ck} exists; use --eval-only or a new --out')
        bank=build_bank(21,40,root); vbank=build_bank(41,50,root)
        (root/'config.json').write_text(json.dumps(dict(base=a.base,epochs=a.epochs,seed=a.seed,target=target,train_proxy_subjects='21-40',validation_proxy_subjects='41-50',lr=2e-4,weights=BASE,selection='0.45 old Joint5 + 0.45 proxy Joint5 + 0.10 clean NIPI5'),indent=2))
        train(candidate,X,y,bank,vbank,target,dev,root,a.epochs,a.seed)
    candidate.load_state_dict(torch.load(ck,map_location=dev,weights_only=True))
    methods={'B_Fixed_NIPI':lambda x:predict(base,x,dev),'B_Normalized':lambda x:norm_predict(base,x,dev,target),'D_Realistic_EOG':lambda x:norm_predict(candidate,x,dev,target)}
    Xt,yt,_=read_data('data/eoec_clean.npz'); rows=[]
    for k in ['eog','emg','motion','line','mixed']:
        for s in [-5,0,5]:
            nz=AM.contaminate(Xt,k,s,FS,1)[0]
            for name,fn in methods.items(): rows.append(dict(method=name,kind=k,snr_db=s,**score(Xt,nz,fn(nz),yt)))
            pd.DataFrame(rows).to_csv(root/'benchmark.csv',index=False)
    df=pd.DataFrame(rows); summary=df.groupby('method')[['ARR','NIPI5','Joint5','RMSE','CC']].mean(); summary.to_csv(root/'summary.csv'); print('Benchmark:\n',summary.round(4).to_string(),flush=True)
    # Clean-reference identity check; no ARR because no added artifact.
    pd.DataFrame([dict(method=n,NIPI5=nipi(Xt,f(Xt),yt,FS,parts=K5)['NIPI'],RMSE=float(np.sqrt(np.mean((f(Xt)-Xt)**2)))) for n,f in methods.items()]).to_csv(root/'clean_identity.csv',index=False)
    real_diagnostic(methods,root)

if __name__=='__main__': main()
