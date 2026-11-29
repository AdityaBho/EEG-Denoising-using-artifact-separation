"""Evaluation-only adaptive two-expert NIPDNet; fit a small router, freeze both experts.
Run from existing project root. No EEG evaluation data used to fit router.
Ocular proxies are approximate, not measured EOG. The gate is a proxy-domain
classifier, not a clinically validated artifact detector.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from eegnipi.model import NIPDNet
import eegnipi.artifacts as AM
from run_nipi_ablation import read_data
from realistic_eog_finetune import empirical, norm_predict, FR, OC, CTR, TMP
from physio_validation import bandpow, eoec_report, mi_report, keep_mask
from final_eeg_validation import score, MET, KINDS, bootstrap
from eegnipi.montage import IDX
from eegnipi.nipi import nipi

NAME='Adaptive_NIPDNet'
B='B_Normalized'; D='D_Realistic_EOG'
FS=128
FEATURES=['log_common_frontal_ptp_1_8','log_frontal_occipital_power_1_4','frontal_correlation_1_8','log_epoch_rms']
BASE=Path('outputs/realistic_eog')
PREV=Path('outputs/final_validation')
PATHS={B:Path('outputs/ablation/seed_0/B_Fixed_NIPI/best.pt'), D:BASE/'best_realistic_eog.pt'}


def features(x):
    x=np.asarray(x,dtype=np.float32)
    z=sosfiltfilt(butter(3,[1,8],btype='bandpass',fs=FS,output='sos'),x,axis=-1)
    a,b=z[:,FR[0]],z[:,FR[1]]
    a=a-a.mean(1,keepdims=True); b=b-b.mean(1,keepdims=True)
    corr=np.sum(a*b,1)/np.maximum(np.sqrt(np.sum(a*a,1)*np.sum(b*b,1)),1e-12)
    p=bandpow(x,1,4)
    ratio=(p[:,FR].mean(1)+1e-9)/(p[:,OC].mean(1)+1e-9)
    return np.column_stack([np.log1p(np.ptp((a+b)/2,axis=1)),np.log(ratio),np.clip(corr,-1,1),np.log1p(np.sqrt(np.mean(x*x,axis=(1,2))))])


def cases(x,bank,seed):
    yield 'clean',0,x
    for k in KINDS:
        for s in [-5,0,5]:
            yield f'{k}_{s}',0,AM.contaminate(x,k,s,FS,seed)[0]
    for s in [-20,-15,-10,-5,0,5]:
        yield f'proxy_{s}',1,empirical(x,bank,s,np.random.default_rng(seed+11))
    for s in [-10,-5,0]:
        yield f'proxy_mixed_{s}',1,empirical(x,bank,s,np.random.default_rng(seed+23),mixed=True)


def fit_gate(x,bank):
    # Calibration uses only first 85% of original training pool and training proxies.
    # Class 1 is proxy-family contamination, not all ocular events.
    F=[]; y=[]
    for _,lab,z in cases(x,bank,701):
        f=features(z); F.append(f); y.append(np.full(len(f),lab))
    F=np.concatenate(F); y=np.concatenate(y)
    scaler=StandardScaler().fit(F)
    clf=LogisticRegression(C=1.,class_weight='balanced',max_iter=2000,random_state=0).fit(scaler.transform(F),y)
    return dict(feature_names=FEATURES,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),threshold=.5,calibration_examples=len(y))


def probability(x,cfg):
    return expit(((features(x)-np.asarray(cfg['mean']))/np.asarray(cfg['scale']))@np.asarray(cfg['coef'])+cfg['intercept'])


class AdaptiveNIPDNet:
    """One callable interface; one selected expert per 4-second epoch."""
    def __init__(self,cfg,device=None):
        self.cfg=cfg; self.dev=device or ('cuda' if torch.cuda.is_available() else 'cpu'); self.target=float(cfg['RMS_target']); self.nets={}
        for name,entry in cfg['checkpoints'].items():
            path=Path(entry['path']); assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256'],f'Checkpoint mismatch: {path}'
            net=NIPDNet().to(self.dev); net.load_state_dict(torch.load(path,map_location=self.dev,weights_only=True)); net.eval(); self.nets[name]=net
    def route(self,x): return probability(x,self.cfg)>=self.cfg['threshold']
    def __call__(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=3 or x.shape[1:]!=(19,512) or not np.isfinite(x).all(): raise ValueError('Expected finite (N,19,512) EEG at 128 Hz in microvolts')
        out=np.empty_like(x); m=self.route(x)
        for name,mask in [(B,~m),(D,m)]:
            if mask.any(): out[mask]=norm_predict(self.nets[name],x[mask],self.dev,self.target)
        if not np.isfinite(out).all(): raise ValueError('Nonfinite denoised output')
        return out
    def expert(self,name,x): return norm_predict(self.nets[name],x,self.dev,self.target)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',default='outputs/adaptive_nipdnet'); p.add_argument('--bootstrap',type=int,default=1000); a=p.parse_args(); assert a.bootstrap>0
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); AM.MIXED=['eog','emg']; torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    X,y,fs=read_data('data/train_mix.npz'); split=int(.85*len(X)); target=float(json.loads((BASE/'config.json').read_text())['target']); assert target>0
    with np.load(BASE/'proxy_21_40.npz') as d: bank=d['X']; train_ids=set(d['subj'].astype(str))
    with np.load(BASE/'proxy_41_50.npz') as d: vbank=d['X']; val_ids=set(d['subj'].astype(str))
    with np.load('data/eoec_all.npz') as d: test_ids=set(d['subj'].astype(str))
    assert not (train_ids&val_ids or (train_ids|val_ids)&test_ids),'Proxy subject overlap'
    # Deterministic subset limits CPU/memory; use a random sample from training only.
    ix=np.random.default_rng(42).choice(split,min(384,split),replace=False)
    cfg=fit_gate(X[ix],bank); cfg.update(RMS_target=target,fs=FS,threshold=.5,training_indices=ix.tolist(),proxy_train_subjects=sorted(train_ids),proxy_validation_subjects=sorted(val_ids),checkpoints={n:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for n,p in PATHS.items()})
    previous=json.loads((PREV/'config.json').read_text())
    for current, archived in [(B,'B_Fixed_NIPI'),(D,D)]:
        assert cfg['checkpoints'][current]['sha256']==previous['checkpoints'][archived]['sha256'],f'Checkpoint changed since final validation: {current}'
    assert np.isclose(target,previous['RMS_target'],rtol=0,atol=1e-12),'Normalization target changed'
    (root/'gate_config.json').write_text(json.dumps(cfg,indent=2))
    model=AdaptiveNIPDNet(cfg)
    # Independent proxy-bank validation relative to router fit (reference validation pool was used in development).
    vr=[]; yy=[]; pp=[]
    for k,l,z in cases(X[split:],vbank,801):
        m=model.route(z); yy.extend([l]*len(m)); pp.extend(m.tolist()); vr.append(dict(condition=k,proxy_label=l,ocular_route_fraction=m.mean()))
    pd.DataFrame(vr).to_csv(root/'router_validation.csv',index=False); print('Proxy-domain balanced routing accuracy:',balanced_accuracy_score(yy,pp),flush=True)
    xt,lab,fs=read_data('data/eoec_clean.npz'); rows=[]; headline=None
    for k in KINDS:
        for s in [-5,0,5]:
            z=AM.contaminate(xt,k,s,fs,1)[0]; Y=model(z); m=model.route(z)
            r=dict(method=NAME,kind=k,snr_db=s,ocular_route_fraction=m.mean(),**score(xt,z,Y,lab,fs)); rows.append(r)
            if k=='mixed' and s==0: headline=(z,Y)
            print(k,s,'Joint5',round(r['Joint5'],4),'D fraction',round(m.mean(),3),flush=True)
    df=pd.DataFrame(rows); df.to_csv(root/'adaptive_benchmark.csv',index=False)
    old=pd.read_csv(PREV/'unified_benchmark_archived.csv'); assert len(old)==180
    unified=pd.concat([old,df],ignore_index=True); assert len(unified)==195 and not unified.duplicated(['method','kind','snr_db']).any(); unified.to_csv(root/'unified_benchmark.csv',index=False)
    summary=unified.groupby('method')[MET].mean().sort_values('Joint5',ascending=False); summary.to_csv(root/'unified_summary.csv'); print(summary.round(4).to_string(),flush=True)
    # Identity test and real blink diagnostic. Never use these to fit router.
    Y=model(xt); identity=dict(method=NAME,NIPI5=nipi(xt,Y,lab,fs,parts=['spectral','phase','connect','geometry','entropy'])['NIPI'],RMSE=np.sqrt(np.mean((Y-xt)**2)),ocular_route_fraction=model.route(xt).mean())
    ident=pd.concat([pd.read_csv(BASE/'clean_identity.csv'),pd.DataFrame([identity])],ignore_index=True); ident.to_csv(root/'clean_identity.csv',index=False)
    with np.load('data/eoec_all.npz') as d: xr=d['X'].astype(np.float32); yr=d['y']; g=d['subj']; clean=d['clean'].astype(bool) if 'clean' in d else keep_mask(xr)
    pslow=bandpow(xr,1,4); fo=pslow[:,FR].mean(1)/np.maximum(pslow[:,OC].mean(1),1e-12); mask=fo>=np.quantile(fo,.9); xb=xr[mask]; Y=model(xb)
    def pr(c,l,h): return float(np.median(bandpow(Y,l,h)[:,c].mean(1)/np.maximum(bandpow(xb,l,h)[:,c].mean(1),1e-12)))
    blink=dict(method=NAME,frontal_slow_ratio=pr(FR,1,4),occipital_alpha_ratio=pr(OC,8,13),central_mu_ratio=pr(CTR,8,13),temporal_hf_ratio=pr(TMP,30,45),relative_signal_change=np.linalg.norm(Y-xb)/np.linalg.norm(xb),ocular_route_fraction=model.route(xb).mean())
    pd.concat([pd.read_csv(BASE/'real_blink.csv'),pd.DataFrame([blink])],ignore_index=True).to_csv(root/'real_blink.csv',index=False)
    import matplotlib.pyplot as plt
    idx=np.argsort(np.ptp(xb[:,FR],axis=-1).mean(1))[len(xb)//2]; fig,axs=plt.subplots(4,1,figsize=(11,8),sharex=True,sharey=True)
    for ax,(name,v) in zip(axs,[('Raw',xb[idx:idx+1]),(B,model.expert(B,xb[idx:idx+1])),(D,model.expert(D,xb[idx:idx+1])),(NAME,Y[idx:idx+1])]):
        ax.plot(np.arange(512)/fs,v[0,FR[0]]); ax.set_title(name); ax.set_ylabel('µV'); ax.grid(alpha=.2)
    axs[-1].set_xlabel('Time (s)'); fig.tight_layout(); fig.savefig(root/'real_blink.png',dpi=180); plt.close(fig)
    # Match prior BioSource experiment; compute only new candidate, reuse archived others.
    with np.load('data/biosource.npz') as d: spikes=d['X_spike'].astype(np.float32); pk=int(d['spike_peak'][0]); ictal=d['X_ictal'].astype(np.float32); bfs=int(d['fs'])
    assert bfs==FS and spikes.shape[1:]==(19,512)
    x=np.repeat(spikes[:1],80,axis=0); lab_b=np.zeros(80,int); hw=int(.25*bfs); sl=slice(max(0,pk-hw),min(x.shape[-1],pk+hw)); c=x[:,:,sl]; ch=np.abs(c[0]).max(1).argmax(); br=[]
    for i,k in enumerate(['eog','emg','mixed']):
        for s in [-5,0,5]:
            z=AM.contaminate(x,k,s,bfs,100+i)[0]; Y=model(z); w=Y[:,:,sl]; aa=c[:,ch]; bb=w[:,ch]; amp=np.abs(bb).max(1)/(np.abs(aa).max(1)+1e-9); lat=np.abs(np.abs(bb).argmax(1)-np.abs(aa).argmax(1))/bfs*1000; cc=[np.corrcoef(v.ravel(),u.ravel())[0,1] for v,u in zip(c,w)]
            br.append(dict(method=NAME,kind=k,snr_db=s,amp_ratio=np.median(amp),lat_ms=np.median(lat),win_cc=np.nanmedian(cc),ocular_route_fraction=model.route(z).mean(),**score(x,z,Y,lab_b,bfs)))
    bio=pd.concat([pd.read_csv(PREV/'biosource_spike.csv'),pd.DataFrame(br)],ignore_index=True); bio.to_csv(root/'biosource_spike.csv',index=False); bio.groupby('method')[['amp_ratio','lat_ms','win_cc','ARR','NIPI5','Joint5']].mean().to_csv(root/'biosource_summary.csv')
    # Descriptive real BioSource changes, no clean reference.
    realrows=[]
    for seg,xx in [('ictal',ictal),('spike2',spikes[1:2])]:
        yb=model(xx); row=dict(method=NAME,segment=seg,rel_change=float(np.median(np.linalg.norm((yb-xx).reshape(len(xx),-1),axis=1)/np.maximum(np.linalg.norm(xx.reshape(len(xx),-1),axis=1),1e-12))),ocular_route_fraction=model.route(xx).mean())
        for col,channels,lo,hi in [('frontal_1_4',['Fp1','Fp2'],1,4),('temporal_30_45',['T3','T4'],30,45),('alpha_8_13',['O1','O2','Pz'],8,13),('beta_13_30',['C3','Cz','C4'],13,30)]:
            chs=[IDX[c] for c in channels]; row[col]=float(np.median(bandpow(yb,lo,hi)[:,chs].mean(1)/np.maximum(bandpow(xx,lo,hi)[:,chs].mean(1),1e-12)))
        row['fp_peak_uV']=float(np.abs(yb[:,FR]).max()); realrows.append(row)
    pd.concat([pd.read_csv(PREV/'biosource_real.csv'),pd.DataFrame(realrows)],ignore_index=True).to_csv(root/'biosource_real.csv',index=False)
    # EO/EC physiological and MI lateralization on unchanged inputs, no classifier tuning.
    phys,ref=eoec_report(xr,yr,g,clean,{NAME:model}); phys['reference_alpha_reactivity']=ref; pd.concat([pd.read_csv(PREV/'eoec_physiology.csv'),phys],ignore_index=True).to_csv(root/'eoec_physiology.csv',index=False)
    with np.load('data/mi_all.npz') as d: xm=d['X'].astype(np.float32); ym=d['y']; gm=d['subj']
    mi=mi_report(xm,ym,gm,keep_mask(xm),{NAME:model}); pd.concat([pd.read_csv('outputs/task_validation/mi_lateralization.csv'),mi],ignore_index=True).to_csv(root/'mi_lateralization.csv',index=False)
    # Bootstrap on same subject clusters and exact saved headline noise. No classical recomputation.
    z,Y=headline
    with np.load(PREV/'headline_signals.npz') as d:
        assert np.array_equal(d['clean'],xt) and np.array_equal(d['noisy'],z) and np.array_equal(d['labels'],lab),'Archived headline inputs mismatch'
        den={n:d[n] for n in old.method.unique()}
    den[NAME]=Y
    point=pd.concat([pd.read_csv(PREV/'headline.csv').set_index('method'),df[(df.kind=='mixed')&(df.snr_db==0)].set_index('method')],axis=0); point.to_csv(root/'headline.csv')
    import final_eeg_validation as FV
    FV.CANDIDATES=[NAME]; bootstrap(root,xt,z,lab,FS,den,point,a.bootstrap)
    print('Saved',root,flush=True)

if __name__=='__main__': main()
