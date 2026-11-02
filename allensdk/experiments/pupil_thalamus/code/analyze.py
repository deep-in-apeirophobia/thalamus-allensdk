import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,gc
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import butter,sosfiltfilt
from scipy.ndimage import label
sys.path.insert(0,'/root/allen')
from vbn_cache import load_session
OUT=Path(__file__).resolve().parents[1]/'results';OUT.mkdir(exist_ok=True)
GROUPS=['LGd','LP','MG','post_thal','other_thal','VISp','VIS_higher','SC_MRN','hippocampus']
rng=np.random.default_rng(813)

def corr(x,y):
 x=x-x.mean(0);y=y-y.mean(0);return (x*y).sum(0)/np.sqrt((x*x).sum(0)*(y*y).sum(0)+1e-30)
def residual(x,z):return x-z@np.linalg.lstsq(z,x,rcond=None)[0]
def fdr(p):
 o=np.argsort(p);q=np.empty(len(p));q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)
def preprocess(eye):
 t=eye.timestamps.to_numpy();v=eye.pupil_area.to_numpy().copy();med=np.nanmedian(v);mad=np.nanmedian(abs(v-med));bad=eye.likely_blink.fillna(True).to_numpy()|~np.isfinite(v)|(v<=0)|(abs(v-med)>6*1.4826*mad);v[bad]=np.nan
 # Uniform 30-Hz grid; only bridge bounded gaps <= 0.5 seconds.
 grid=np.arange(t[0],t[-1],1/30);ok=np.isfinite(v);p=np.interp(grid,t[ok],v[ok]);idx=np.searchsorted(t[ok],grid);idx=np.clip(idx,1,ok.sum()-1);gap=t[ok][idx]-t[ok][idx-1];p[gap>.5]=np.nan
 finite=np.isfinite(p);labs,n=label(finite);filtered=np.full(len(p),np.nan);sos=butter(3,1,fs=30,output='sos')
 for k in range(1,n+1):
  ix=np.flatnonzero(labs==k)
  if len(ix)>90:filtered[ix]=sosfiltfilt(sos,p[ix])
 p=(filtered-np.nanmean(filtered))/np.nanstd(filtered);d=np.gradient(p,1/30);return grid,p,d,float(bad.mean()),float(np.isfinite(p).mean())
def sample(t,x,centers):
 # Bin means, requiring >=70% usable 30-Hz samples.
 ix=np.searchsorted(centers-.5,t,side='right')-1;valid=(ix>=0)&(ix<len(centers))&np.isfinite(x);s=np.bincount(ix[valid],weights=x[valid],minlength=len(centers));n=np.bincount(ix[valid],minlength=len(centers));return np.where(n>=21,s/np.maximum(n,1),np.nan)

def flash_analysis(s,ids,units,t,p):
 sid=s.session_id;flashes=[]
 # Natural-image flashes, active block, matched image and running by regression.
 st=s.stim[(s.stim.stimulus_block==0)&~s.stim.omitted.fillna(True)].copy();on=st.start_time.to_numpy();fp=np.interp(on-.125,t,p);fr=np.interp(on-.125,s.running.timestamps,s.running.speed);ok=np.isfinite(fp)&np.isfinite(fr)
 if s.invalid_times is not None:
  for _,row in s.invalid_times.iterrows():
   a=row.get('start_time',np.nan);b=row.get('stop_time',row.get('end_time',np.nan));ok&=~((on+.25>=a)&(on-.22<=b))
 st=st.iloc[np.flatnonzero(ok)];on=on[ok];fp=fp[ok];fr=fr[ok]
 if len(on)>100:
  qq=np.quantile(fp,[1/3,2/3]);quant=np.where(fp<qq[0],0,np.where(fp>qq[1],2,1));images=st.image_name.astype(str).to_numpy();imnames=np.unique(images);im=np.column_stack([(images==i).astype(float) for i in imnames]);design=np.column_stack([im,fp,fr,fr**2]);interaction=im*fp[:,None];full=np.column_stack([im,fr,fr**2,interaction]);fold=np.arange(len(on))//100%5
  for group in ['LGd','LP','VISp','VIS_higher']:
   gids=ids[units.group.to_numpy()==group]
   if not len(gids):continue
   response=np.zeros(len(on));baseline=response.copy()
   for u in gids:
    sp=s.spikes(u);response+=np.searchsorted(sp,on+.25)-np.searchsorted(sp,on+.03);baseline+=np.searchsorted(sp,on)-np.searchsorted(sp,on-.22)
   response/=len(gids)*.22;baseline/=len(gids)*.22;raw_response=response.copy();response=response-baseline
   coef=np.linalg.lstsq(design,response,rcond=None)[0];co=np.linalg.lstsq(full,response,rcond=None)[0];tuning=np.linalg.lstsq(im,response,rcond=None)[0];gain=np.linalg.lstsq(np.column_stack([np.ones(len(imnames)),tuning]),co[-len(imnames):],rcond=None)[0]
   errs={k:[] for k in ['additive','multiplicative','interaction']}
   for f in range(5):
    tr=fold!=f;te=~tr;pref=np.linalg.lstsq(im[tr],response[tr],rcond=None)[0];pred=im@pref
    for name,X in [('additive',design),('multiplicative',np.column_stack([im,fr,fr**2,fp*pred])),('interaction',full)]:
     beta=np.linalg.lstsq(X[tr],response[tr],rcond=None)[0];errs[name].extend((response[te]-X[te]@beta)**2)
   for q in [0,1,2]:
    m=quant==q;flashes.append([sid,group,q,int(m.sum()),float(fp[m].mean()),float(fr[m].mean()),float(raw_response[m].mean()),float(baseline[m].mean()),coef[-3],gain[0],gain[1],*[np.mean(errs[k]) for k in errs]])
 return flashes

def run(sid):
 s=load_session(sid);t,p,d,bad,coverage=preprocess(s.eye);blocks=s.stim.groupby('stimulus_block').agg(start=('start_time','min'),end=('end_time','max'),name=('stimulus_name','first'))
 end=min(t[-1],blocks.end.max());edges=np.arange(np.ceil(t[0]),np.floor(end)+1,1.);centers=edges[:-1]+.5;pu=sample(t,p,centers);der=sample(t,d,centers);rv=s.running.speed.to_numpy();rt=s.running.timestamps.to_numpy();rok=np.isfinite(rv)&np.isfinite(rt);rn=np.histogram(rt[rok],edges)[0];speed=np.histogram(rt[rok],edges,weights=rv[rok])[0]/np.maximum(rn,1);speed[rn==0]=np.nan;bid=np.full(len(centers),-1)
 for b,row in blocks.iterrows():bid[(centers>=row.start)&(centers<=row.end)]=b
 invalid=np.zeros(len(centers),bool)
 if s.invalid_times is not None:
  for _,row in s.invalid_times.iterrows():
   a=row.get('start_time',np.nan);b=row.get('stop_time',row.get('end_time',np.nan));invalid|=(centers+.5>=a)&(centers-.5<=b)
 units=s.units[s.units.group.isin(GROUPS)];ids=units.index.to_numpy();rates=np.array([np.histogram(s.spikes(u),edges)[0] for u in ids],dtype=float).T
 rows=[];lags=[];bursts=[];flashes=[];blockrows=[]
 contexts={'all':np.isin(bid,[0,3,5]),'active':bid==0,'spontaneous':bid==3,'passive':bid==5}
 for context,mask in contexts.items():
  valid=mask&np.isfinite(pu)&np.isfinite(der)&np.isfinite(speed)&~invalid
  for mode in ['raw','stationary','partial']:
   ix=np.flatnonzero(valid&((speed<2) if mode=='stationary' else True))
   if len(ix)<60:continue
   y=rates[ix];x=np.column_stack([pu[ix],der[ix]])
   z=np.column_stack([np.ones(len(ix)),speed[ix],speed[ix]**2,*[(bid[ix]==b).astype(float) for b in [0,3,5]]])
   if mode=='partial':y=residual(y,z);x=residual(x,z)
   rs=np.array([corr(y,x[:,j,None]) for j in range(2)]);null=np.zeros((2,len(ids)),int)
   shifted=[]
   for it in range(199):
    sh=np.column_stack([pu,der]).copy()
    for b in [0,3,5]:
     ib=np.flatnonzero(bid==b)
     if len(ib)>60:sh[ib]=np.roll(sh[ib],rng.integers(30,len(ib)-29),axis=0)
    shifted.append(sh[ix])
   shifted=np.stack(shifted,axis=1)
   # Batched sufficient statistics. Observed and shifted correlations use exactly
   # the same available rows in each permutation; nuisance fits are recomputed.
   zz=z if mode=='partial' else np.ones((len(ix),1))
   mask=np.isfinite(shifted).all(2).astype(float)
   gram=np.einsum('nk,np,nq->kpq',mask,zz,zz,optimize=True)
   inv=np.linalg.pinv(gram)
   zy=np.stack([(mask*zz[:,h,None]).T@y for h in range(zz.shape[1])],axis=1)
   vy=mask.T@(y*y)-np.einsum('kpu,kpq,kqu->ku',zy,inv,zy,optimize=True)
   def batch_r(xx):
    zx=xx.T@zz
    cov=xx.T@y-np.einsum('kp,kpq,kqu->ku',zx,inv,zy,optimize=True)
    vx=(xx*xx).sum(0)-np.einsum('kp,kpq,kq->k',zx,inv,zx,optimize=True)
    return cov/np.sqrt(np.maximum(vx[:,None]*vy,1e-30))
   for j in range(2):
    xx=np.nan_to_num(shifted[:,:,j])*mask
    observed=batch_r(mask*x[:,j,None]);surrogate=batch_r(xx)
    null[j]=(abs(surrogate)>=abs(observed)).sum(0)
   ps=(null+1)/200
   for j,signal in enumerate(['pupil','derivative']):
    qs=fdr(ps[j])
    for k,u in enumerate(ids):rows.append([sid,int(u),units.loc[u,'group'],context,mode,signal,len(ix),rs[j,k],ps[j,k],qs[k]])
  # Population lags: positive lag means neural activity precedes pupil.
  for group in GROUPS:
   gu=np.flatnonzero(units.group.to_numpy()==group)
   if not len(gu):continue
   pop=rates[:,gu].mean(1);curve=[]
   for lag in range(-10,11):
    ni=np.arange(len(pop));pi=ni+lag;ok=(pi>=0)&(pi<len(pop));ni=ni[ok];pi=pi[ok];ok=valid[ni]&valid[pi]&(bid[ni]==bid[pi]);ni=ni[ok];pi=pi[ok]
    curve.append(corr(pop[ni,None],pu[pi,None])[0] if len(ni)>60 else np.nan)
   if np.isfinite(curve).any():
    peak=np.nanargmax(abs(np.array(curve)))
    for lag,r in zip(range(-10,11),curve):lags.append([sid,group,context,lag,r,lag==peak-10,len(gu)])
 # Spike-mode fractions, all eligible blocks. A burst starts after >=100ms silence, followed by >=2 spikes with ISI <=4ms.
 for u in ids[units.group.isin(['LGd','LP']).to_numpy()]:
  sp=s.spikes(u);isi=np.diff(sp);starts=np.flatnonzero((np.r_[np.inf,isi[:-1]]>=.1)&(isi<=.004));burst=np.zeros(len(sp),bool)
  for a in starts:
   b=a+1
   while b<len(sp)-1 and isi[b]<=.004:b+=1
   burst[a:b+1]=True
  tot=np.histogram(sp,edges)[0];bc=np.histogram(sp[burst],edges)[0];v=np.isfinite(pu)&np.isfinite(der)&np.isin(bid,[0,3,5])&~invalid
  if v.sum()<60:continue
  qs=np.nanquantile(pu[v],[1/3,2/3]);phase=np.where(der>0.05,'dilation',np.where(der<-.05,'constriction','stable'))
  for context,cm in contexts.items():
   for factor,vals in [('size',np.where(pu<qs[0],'small',np.where(pu>qs[1],'large','middle'))),('phase',phase)]:
    for level in np.unique(vals):
     m=v&cm&(vals==level)
     if tot[m].sum()>0:bursts.append([sid,int(u),units.loc[u,'group'],context,factor,level,int(m.sum()),int(bc[m].sum()),int(tot[m].sum()),bc[m].sum()/tot[m].sum()])
 flashes=flash_analysis(s,ids,units,t,p)
 # Example and audit
 pops={g:rates[:,units.group.to_numpy()==g].mean(1) for g in ['LGd','LP','VISp'] if (units.group==g).any()}
 if sid==1043752325 or not (OUT/'example.csv').exists():pd.DataFrame(dict(time=centers,pupil=pu,derivative=der,speed=speed,block=bid,**pops)).to_csv(OUT/'example.csv',index=False)
 for b,row in blocks.iterrows():blockrows.append(dict(session=sid,block=int(b),start=row.start,end=row.end,name=row['name']))
 pd.DataFrame(rows,columns=['session','unit','group','context','mode','signal','n_bins','r','p','q']).to_csv(OUT/f'coupling_{sid}.csv',index=False)
 pd.DataFrame(lags,columns=['session','group','context','lag_s','r','peak','n_units']).to_csv(OUT/f'lags_{sid}.csv',index=False)
 pd.DataFrame(bursts,columns=['session','unit','group','context','factor','level','n_bins','burst_spikes','total_spikes','fraction']).to_csv(OUT/f'bursts_{sid}.csv',index=False)
 pd.DataFrame(flashes,columns=['session','group','quantile','n_flashes','pupil','speed','response_hz','baseline_hz','pupil_slope','interaction_offset','interaction_gain','mse_additive','mse_multiplicative','mse_interaction']).to_csv(OUT/f'flashes_{sid}.csv',index=False)
 audit=dict(session=sid,mouse=s.meta['metadata']['mouse_id'],n_units=len(ids),raw_rejected=bad,coverage=coverage,n_valid_bins=int((np.isfinite(pu)&~invalid).sum()),blocks=blockrows)
 (OUT/f'audit_{sid}.json').write_text(json.dumps(audit));print(sid,'DONE',coverage,len(ids),flush=True)

if __name__=='__main__':
 for path in sorted(Path('/data/vbn/compact').iterdir()):
  if (path/'meta.json').exists() and ('--flash-only' in sys.argv or '--force' in sys.argv or not (OUT/f'audit_{path.name}.json').exists()):
   try:
    if '--flash-only' in sys.argv:
     sid=int(path.name);ss=load_session(sid);tt,pp,dd,bb,cc=preprocess(ss.eye);uu=ss.units[ss.units.group.isin(GROUPS)];ff=flash_analysis(ss,uu.index.to_numpy(),uu,tt,pp);pd.DataFrame(ff,columns=['session','group','quantile','n_flashes','pupil','speed','response_hz','baseline_hz','pupil_slope','interaction_offset','interaction_gain','mse_additive','mse_multiplicative','mse_interaction']).to_csv(OUT/f'flashes_{sid}.csv',index=False);print(sid,'FLASH DONE',flush=True);del ss
    else:run(int(path.name))
   except Exception:
    import traceback;traceback.print_exc()
   gc.collect()
