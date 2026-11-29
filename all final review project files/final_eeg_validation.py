"""Evaluation-only final EEG validation. Run from the existing project root.
No checkpoint training or replacement. Subject-cluster bootstrap is conditional
on the fitted denoisers, selected reference cohort and fixed artifact draw.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import hilbert
import eegnipi.artifacts as AM
from eegnipi.baselines import CLASSICAL, ica
from eegnipi.model import NIPDNet
from eegnipi.montage import IDX, CH
from eegnipi.nipi import (nipi, artifact_suppression, joint_score, aggregate,
    spectral_consistency, connectivity_retention, covariance_geometry,
    entropy_preservation, _band, _trim, BANDS, SCALE, EPS)
from complete_baselines import EEGAutoencoder, emd_baseline
from run_nipi_ablation import predict
from realistic_eog_finetune import norm_predict
from physio_validation import eoec_report, keep_mask, bandpow

K5=['spectral','phase','connect','geometry','entropy']
MET=['ARR','RMSE','CC','SNR_gain_dB','NIPI5','Joint5']
KINDS=['eog','emg','motion','line','mixed']
CANDIDATES=['B_Normalized','D_Realistic_EOG']


def load_methods():
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cfg=json.loads(Path('outputs/realistic_eog/config.json').read_text())
    target=float(cfg['target']); assert np.isfinite(target) and target>0
    paths={'Proposed_NIPDNet':'outputs/best_nipdnet_final.pt',
           'B_Fixed_NIPI':'outputs/ablation/seed_0/B_Fixed_NIPI/best.pt',
           'D_Realistic_EOG':'outputs/realistic_eog/best_realistic_eog.pt',
           'Denoising_Autoencoder':'outputs/ae_matched.pt'}
    nets={}
    for name,p in paths.items():
        m=(EEGAutoencoder() if name=='Denoising_Autoencoder' else NIPDNet()).to(dev)
        m.load_state_dict(torch.load(p,map_location=dev,weights_only=True)); m.eval(); nets[name]=m
        print('Loaded',name,flush=True)
    @torch.no_grad()
    def ae(x):
        return np.concatenate([nets['Denoising_Autoencoder'](torch.as_tensor(x[i:i+64],device=dev,dtype=torch.float32)).cpu().numpy() for i in range(0,len(x),64)])
    methods={**CLASSICAL,'EMD':emd_baseline,
        'Denoising_Autoencoder':lambda x,r,f:ae(x),
        'Proposed_NIPDNet':lambda x,r,f:predict(nets['Proposed_NIPDNet'],x,dev),
        'B_Fixed_NIPI':lambda x,r,f:predict(nets['B_Fixed_NIPI'],x,dev),
        'B_Normalized':lambda x,r,f:norm_predict(nets['B_Fixed_NIPI'],x,dev,target),
        'D_Realistic_EOG':lambda x,r,f:norm_predict(nets['D_Realistic_EOG'],x,dev,target)}
    assert len(methods)==12, 'Missing baseline (check PyWavelets)'
    meta={'device':dev,'RMS_target':target,'checkpoints':{n:{'path':p,'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for n,p in paths.items()},'standard_noise_seed':1,'spike_repetitions':80,'spike_noise_seeds':[100,101,102]}
    return methods,meta


def score(x,z,y,lab,fs):
    s=artifact_suppression(x,z,y); n=nipi(x,y,lab,fs,parts=K5)
    return {**s,'NIPI5':n['NIPI'],'Joint5':joint_score(s['ARR'],n['NIPI']),**{k:n[k] for k in K5}}


def groups_for_reference(x,lab):
    # Recover exactly the subset in build_data.py, never infer subject IDs from order alone.
    with np.load('data/eoec_all.npz') as d:
        mask=d['clean'].astype(bool) if 'clean' in d else keep_mask(d['X'])
        xx,yy,ss=d['X'][mask],d['y'][mask],d['subj'][mask]
    n=min(np.bincount(yy)); rng=np.random.default_rng(0)
    ix=np.sort(np.concatenate([rng.choice(np.where(yy==c)[0],n,replace=False) for c in (0,1)]))
    if not (np.array_equal(x,xx[ix].astype(np.float32)) and np.array_equal(lab,yy[ix])):
        raise ValueError('Cannot verify reference-to-subject mapping. Do not bootstrap unidentified subjects.')
    return ss[ix]


def phase_parts(x,y,fs):
    # Separate phase fidelity and relative PLV error, exactly as in phase_preservation.
    fid=[]; err=[]
    off=~np.eye(x.shape[1],dtype=bool)
    for band in ['theta','alpha','beta']:
        lo,hi=BANDS[band]
        zx=_trim(hilbert(_band(x,lo,hi,fs),axis=-1)); zy=_trim(hilbert(_band(y,lo,hi,fs),axis=-1))
        px=zx/(np.abs(zx)+EPS); py=zy/(np.abs(zy)+EPS)
        fid.append(np.abs((px*np.conj(py)).mean(-1)).mean())
        cx=np.abs(np.einsum('nct,ndt->ncd',px,np.conj(px)))/px.shape[-1]
        cy=np.abs(np.einsum('nct,ndt->ncd',py,np.conj(py)))/py.shape[-1]
        err.append((np.linalg.norm((cy-cx)[:,off],axis=1)/(np.linalg.norm(cx[:,off],axis=1)+EPS)).mean())
    return np.mean(fid),np.mean(err)


def group_stats(x,z,y,groups,fs):
    rows=[]
    for g in np.unique(groups):
        ix=groups==g; a,b,c=x[ix],z[ix],y[ix]
        f,e=phase_parts(a,c,fs)
        # Log scores are negative mean errors; aggregating them by epoch count
        # exactly reconstructs the original metric (up to numerical precision).
        scores=[spectral_consistency(a,c,fs),connectivity_retention(a,c,fs),
                covariance_geometry(a,c),entropy_preservation(a,c,fs)]
        if min(scores)<=0 or not np.all(np.isfinite(scores)): raise ValueError('Invalid component scores')
        rows.append([len(a),np.sum((b.astype(np.float64)-a)**2),np.sum((c.astype(np.float64)-a)**2),f,e,*np.log(scores)])
    return np.array(rows,dtype=np.float64)


def score_counts(stats,counts):
    counts=np.atleast_2d(counts); w=counts*stats[:,0]; w=w/w.sum(1,keepdims=True)
    arr=np.clip(1-(counts@stats[:,2])/(counts@stats[:,1]),0,1)
    phase=np.sqrt(np.maximum(w@stats[:,3],0)*np.exp(-(w@stats[:,4])/SCALE['phase']))
    other=np.exp(w@stats[:,5:]); comp=np.column_stack([other[:,0],phase,other[:,1:]])
    n=np.exp(np.log(np.clip(comp,1e-6,1)).mean(1))
    return np.column_stack([arr,n,2*arr*n/(arr+n+EPS)])


def bootstrap(root,x,z,lab,fs,den,point,B):
    groups=groups_for_reference(x,lab); G=len(np.unique(groups)); assert G>=2
    print('Verified subject mapping:',G,'subjects,',len(x),'epochs',flush=True)
    pd.DataFrame({'epoch':np.arange(len(x)),'subject':groups,'label':lab}).to_csv(root/'reference_subject_mapping.csv',index=False)
    rng=np.random.default_rng(2026); counts=rng.multinomial(G,np.ones(G)/G,size=B)
    allboot={}; rows=[]; paired=[]
    for name,y in den.items():
        stat=group_stats(x,z,y,groups,fs)
        p=score_counts(stat,np.ones(G))[0]
        direct=point.loc[name,['ARR','NIPI5','Joint5']].to_numpy(dtype=float)
        if not np.allclose(p,direct,atol=2e-5,rtol=1e-5):
            raise RuntimeError(f'Bootstrap aggregation does not match direct metric: {name}: {p} vs {direct}')
        b=score_counts(stat,counts); allboot[name]=b
        for j,m in enumerate(['ARR','NIPI5','Joint5']):
            lo,hi=np.percentile(b[:,j],[2.5,97.5]); rows.append(dict(method=name,metric=m,point=direct[j],CI_low=lo,CI_high=hi,subjects=G,resamples=B))
        print('Bootstrap',name,flush=True)
    for candidate in CANDIDATES:
        for name,b in allboot.items():
            if name==candidate: continue
            for j,m in enumerate(['ARR','NIPI5','Joint5']):
                d=allboot[candidate][:,j]-b[:,j]; lo,hi=np.percentile(d,[2.5,97.5]); paired.append(dict(candidate=candidate,comparison=name,metric=m,point_difference=point.loc[candidate,m]-point.loc[name,m],CI_low=lo,CI_high=hi))
    pd.DataFrame(rows).to_csv(root/'subject_bootstrap_ci.csv',index=False)
    pd.DataFrame(paired).to_csv(root/'subject_bootstrap_paired.csv',index=False)
    np.savez_compressed(root/'subject_bootstrap_draws.npz',counts=counts,subjects=np.unique(groups),**allboot)


def standard(root,methods,B):
    base=pd.read_csv('outputs/extended_baseline_full_nipi5.csv'); variants=pd.read_csv('outputs/realistic_eog/benchmark.csv')
    df=pd.concat([base,variants],ignore_index=True)
    assert len(df)==180 and set(df.method)==set(methods) and not df.duplicated(['method','kind','snr_db']).any()
    assert set(zip(df.kind,df.snr_db))=={(k,s) for k in KINDS for s in [-5,0,5]}
    assert (df.groupby('method').size()==15).all()
    df.to_csv(root/'unified_benchmark_archived.csv',index=False)
    df.groupby('method')[MET].mean().sort_values('Joint5',ascending=False).to_csv(root/'unified_summary.csv')
    with np.load('data/eoec_clean.npz') as d: x=d['X'].astype(np.float32); lab=d['y']; fs=int(d['fs'])
    z,_,r=AM.contaminate(x,'mixed',0,fs,1); den={}; rows=[]
    for name,fn in methods.items():
        y=np.asarray(fn(z,r,fs),dtype=np.float32); assert y.shape==x.shape and np.isfinite(y).all()
        den[name]=y; rows.append({'method':name,**score(x,z,y,lab,fs)}); print('Headline',name,flush=True)
    point=pd.DataFrame(rows).set_index('method'); point.to_csv(root/'headline.csv')
    old=df[(df.kind=='mixed')&(df.snr_db==0)].set_index('method')
    delta=point[MET]-old[MET]; delta.to_csv(root/'headline_reproduction_delta.csv')
    if (delta.abs()>0.002).any().any(): print('WARNING: archived headline differs from recomputed results; review headline_reproduction_delta.csv before using unified table.',flush=True)
    np.savez_compressed(root/'headline_signals.npz',clean=x,noisy=z,labels=lab,fs=fs,**den)
    bootstrap(root,x,z,lab,fs,den,point,B)


def bio(root,methods,rep=80):
    with np.load('data/biosource.npz') as d:
        spikes=d['X_spike'].astype(np.float32); pk=int(d['spike_peak'][0]); ictal=d['X_ictal'].astype(np.float32); fs=int(d['fs'])
    x=np.repeat(spikes[:1],rep,axis=0); lab=np.zeros(rep,int); hw=int(.25*fs); sl=slice(max(0,pk-hw),min(x.shape[-1],pk+hw)); c=x[:,:,sl]; ch=np.abs(c[0]).max(1).argmax(); rows=[]; example={}
    for ki,k in enumerate(['eog','emg','mixed']):
        for snr in [-5,0,5]:
            z,_,r=AM.contaminate(x,k,snr,fs,100+ki)
            for name,fn in methods.items():
                y=np.asarray(fn(z,r,fs),dtype=np.float32); w=y[:,:,sl]; a=c[:,ch]; b=w[:,ch]
                amp=np.abs(b).max(1)/(np.abs(a).max(1)+1e-9)
                lat=np.abs(np.abs(b).argmax(1)-np.abs(a).argmax(1))/fs*1000
                cc=[np.corrcoef(v.ravel(),u.ravel())[0,1] for v,u in zip(c,w)]
                rows.append(dict(method=name,kind=k,snr_db=snr,amp_ratio=np.median(amp),lat_ms=np.median(lat),win_cc=np.nanmedian(cc),**score(x,z,y,lab,fs)))
                if k=='mixed' and snr==0: example[name]=y[0,ch,sl]
            if k=='mixed' and snr==0: example['Reference']=x[0,ch,sl]; example['Noisy_input']=z[0,ch,sl]
            pd.DataFrame(rows).to_csv(root/'biosource_spike.csv',index=False); print('BioSource',k,snr,flush=True)
    df=pd.DataFrame(rows); df.groupby('method')[['amp_ratio','lat_ms','win_cc','ARR','NIPI5','Joint5']].mean().to_csv(root/'biosource_summary.csv')
    fig,ax=plt.subplots(figsize=(10,4)); t=(np.arange(sl.start,sl.stop)-pk)*1000/fs
    for name in ['Reference','Noisy_input','ICA','Wavelet','Denoising_Autoencoder','B_Normalized','D_Realistic_EOG']:
        ax.plot(t,example[name],label=name)
    ax.set(xlabel='Time relative to reference peak (ms)',ylabel=f'{CH[ch]} (µV)',title='BioSource spike 1: one example of mixed 0 dB contamination'); ax.legend(fontsize=8,ncol=2); fig.tight_layout(); fig.savefig(root/'biosource_spike.png',dpi=180); plt.close(fig)
    # Match prior offline protocol: fit ICA to concatenated ictal + second spike batch.
    xx=np.concatenate([ictal,spikes[1:2]]); out=[]
    for name,fn in methods.items():
        if name=='NLMS': continue
        y=fn(xx,None,fs)
        for segment,ix in [('ictal',slice(0,len(ictal))),('spike2',slice(len(ictal),None))]:
            a,b=xx[ix],y[ix]; row=dict(method=name,segment=segment,rel_change=float(np.median(np.linalg.norm((b-a).reshape(len(a),-1),axis=1)/np.maximum(np.linalg.norm(a.reshape(len(a),-1),axis=1),1e-12))))
            for col,channels,lo,hi in [('frontal_1_4',['Fp1','Fp2'],1,4),('temporal_30_45',['T3','T4'],30,45),('alpha_8_13',['O1','O2','Pz'],8,13),('beta_13_30',['C3','Cz','C4'],13,30)]:
                chs=[IDX[c] for c in channels]; row[col]=float(np.median(bandpow(b,lo,hi)[:,chs].mean(1)/np.maximum(bandpow(a,lo,hi)[:,chs].mean(1),1e-12)))
            row['fp_peak_uV']=float(np.abs(b[:,[IDX['Fp1'],IDX['Fp2']]]).max()); out.append(row)
    pd.DataFrame(out).to_csv(root/'biosource_real.csv',index=False)


def physio(root,methods):
    with np.load('data/eoec_all.npz') as d:
        x=d['X'].astype(np.float32); y=d['y']; subj=d['subj']; clean=d['clean'].astype(bool) if 'clean' in d else keep_mask(x); fs=int(d['fs'])
    names=['Noisy_input','ICA','Wavelet','Denoising_Autoencoder','Proposed_NIPDNet','B_Fixed_NIPI','B_Normalized','D_Realistic_EOG']
    def subject_ica(z):
        result=np.empty_like(z)
        for s in np.unique(subj):
            ix=subj==s; result[ix]=ica(z[ix],None,fs)
        return result
    fns={'Raw':lambda z:z,'ICA':subject_ica}
    fns.update({n:(lambda z,n=n:methods[n](z,None,fs)) for n in names if n not in ['Noisy_input','ICA']})
    df,ref=eoec_report(x,y,subj,clean,fns); df['reference_alpha_reactivity']=ref; df.to_csv(root/'eoec_physiology.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',default='outputs/final_validation'); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--stage',choices=['all','standard','bio','physio'],default='all'); a=p.parse_args(); assert a.bootstrap>0
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); AM.MIXED=['eog','emg']
    methods,meta=load_methods(); meta['bootstrap_resamples']=a.bootstrap; (root/'config.json').write_text(json.dumps(meta,indent=2))
    if a.stage in ['all','standard']: standard(root,methods,a.bootstrap)
    if a.stage in ['all','bio']: bio(root,methods)
    if a.stage in ['all','physio']: physio(root,methods)
    print('Saved',root,flush=True)

if __name__=='__main__': main()
