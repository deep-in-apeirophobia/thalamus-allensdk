#!/usr/bin/env python3
"""Run on droplet: OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python analyze.py.
Reads only /data/vbn; writes to --out. One session in memory at a time.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='2'
import argparse,json,sys,gc,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binned_statistic
from scipy.ndimage import uniform_filter1d
from statsmodels.stats.multitest import multipletests
sys.path.insert(0,'/root/allen')
from vbn_cache import load_session,bin_counts
GROUPS=['LGd','LP','MG','post_thal','other_thal','VISp','VIS_higher','SC_MRN','hippocampus']
SPEED_EDGES=np.array([0,1,5,10,20,40,np.inf])
RNG=np.random.default_rng(731)

def avg(t,v,edges):
 ok=np.isfinite(t)&np.isfinite(v)
 z=binned_statistic(t[ok],v[ok],statistic='mean',bins=edges)[0]
 n=np.histogram(t[ok],edges)[0]
 return z,n

def exclude_invalid(s,edges):
 ok=np.ones(len(edges)-1,dtype=bool)
 if s.invalid_times is not None and len(s.invalid_times):
  d=s.invalid_times
  for _,r in d.iterrows():
   a=r.get('start_time',np.nan);b=r.get('stop_time',r.get('end_time',np.nan))
   if np.isfinite(a) and np.isfinite(b):ok &= ~((edges[:-1]<b)&(edges[1:]>a))
 return ok

def shift_test(Y,x,nshift=999):
 """Pearson r with empirical two-sided circular-shift null, 30 s exclusion.
 Arrays are evaluated only on bins jointly retained for this analysis.
 """
 Y=Y-Y.mean(axis=1,keepdims=True);x=x-x.mean()
 den=np.sqrt((Y*Y).sum(axis=1)*(x*x).sum())
 obs=np.divide(Y@x,den,out=np.full(len(Y),np.nan),where=den>0)
 if len(x)<100 or np.std(x)<1e-9:return obs,np.ones(len(Y))
 lags=RNG.integers(30,len(x)-30,size=nshift)
 dots=np.fft.irfft(np.fft.rfft(Y,axis=1)*np.conj(np.fft.rfft(x))[None,:],n=len(x),axis=1)
 null=np.divide(dots[:,lags],den[:,None],out=np.zeros((len(Y),nshift)),where=den[:,None]>0)
 p=(1+(np.abs(null)>=np.abs(obs[:,None])).sum(axis=1))/(nshift+1)
 p[~np.isfinite(obs)]=1
 return obs,p

def runs(mask):
 z=np.diff(np.r_[False,mask,False].astype(int));return list(zip(np.where(z==1)[0],np.where(z==-1)[0]))

def events(speed,edges,kind):
 # Require two seconds in the preceding state; allow <=3 s threshold transition.
 hi=speed>=5;lo=speed<1;target=hi if kind=='onset' else lo;prior=lo if kind=='onset' else hi
 old=[(a,b) for a,b in runs(prior) if b-a>=20]
 ev=[]
 for a,b in runs(target):
  if b-a<10:continue
  if any(0<=a-d<=30 for c,d in old):
   t=edges[a]
   if t>=edges[0]+4 and t<=edges[-1]-4 and (not ev or t-ev[-1]>=10):ev.append(t)
 return np.asarray(ev)

def mean_aligned(s,ids,ev,meanrate):
 rel=np.arange(-4,4.0001,.1);out=[]
 if not len(ev):return None
 # Aggregate events per unit without allocating units x events x time.
 for uid,mu in zip(ids,meanrate):
  sp=s.spikes(uid);v=np.zeros(len(rel)-1)
  for e in ev:v+=np.diff(np.searchsorted(sp,e+rel))
  v=v/len(ev)/.1/max(mu,1)
  v-=v[:20].mean();out.append(v)
 return np.mean(out,axis=0)

def session(sid,out):
 print('START',sid,flush=True);s=load_session(sid)
 u=s.units[s.units.group.isin(GROUPS)];ids=u.index.to_numpy();groups=u.group.to_numpy()
 mouse=str(s.meta['metadata']['mouse_id'])
 blocks=[];beh=[];unit=[];tuning=[];traces=[];eventrows=[];gains=[];gainpairs=[];licktrace=[];trialrows=[]
 st=s.stim
 for block,d in st.groupby('stimulus_block'):
  names=';'.join(d.stimulus_name.astype(str).unique());a=float(d.start_time.min());b=float(d.end_time.max())
  label='active' if d.active.eq(True).any() else ('passive' if 'natural' in names.lower() else ('gray' if 'spontaneous' in names.lower() else 'other'))
  blocks.append(dict(session=sid,mouse=mouse,block=int(block),label=label,name=names,start=a,end=b,n_flashes=len(d)))
  if label not in ['active','passive','gray']:continue
  edges=np.arange(np.ceil(a),np.floor(b)+.001,1.0)
  if len(edges)<3:continue
  speed,n=avg(s.running.timestamps.to_numpy(),np.maximum(s.running.speed.to_numpy(),0),edges)
  eyeok=(~s.eye.likely_blink.fillna(True)).to_numpy()&np.isfinite(s.eye.pupil_area.to_numpy())
  pupil,pn=avg(s.eye.timestamps.to_numpy()[eyeok],s.eye.pupil_area.to_numpy()[eyeok],edges)
  valid=(n>=45)&exclude_invalid(s,edges)&np.isfinite(speed)
  centers=(edges[:-1]+edges[1:])/2
  lick=np.histogram(s.licks.timestamps,edges)[0]
  if valid.sum()<2:continue
  run=valid&(speed>=5);stop=valid&(speed<1)
  for state,mask in [('all',valid),('running',run),('stationary',stop),('licking',valid&(lick>0)),('no_lick',valid&(lick==0))]:
   x=speed[mask]
   beh.append(dict(session=sid,mouse=mouse,block=int(block),context=label,state=state,n_seconds=int(mask.sum()),running_fraction=np.mean(x>=5) if len(x) else np.nan,mean_speed=np.mean(x) if len(x) else np.nan,p50=np.median(x) if len(x) else np.nan,p90=np.quantile(x,.9) if len(x) else np.nan,lick_hz=np.mean(lick[mask]) if len(x) else np.nan,pupil_valid_fraction=np.mean(pn[mask]>=30) if len(x) else np.nan))
  for lo,hi in zip(SPEED_EDGES[:-1],SPEED_EDGES[1:]):
   tuning.append(dict(session=sid,mouse=mouse,block=int(block),context=label,group='behavior',speed_lo=lo,speed_hi=hi,occupancy=np.mean((speed[valid]>=lo)&(speed[valid]<hi)),normalized_rate=np.nan,n_units=0))
  if label=='active':
   tr=s.trials
   # Operational local engagement: >=2 earned rewards/min in a centered 120 s window.
   rew=tr.loc[tr.hit.fillna(False),'reward_time'].dropna().to_numpy()
   local=(np.searchsorted(rew,centers+60)-np.searchsorted(rew,centers-60))/2
   for state,mask in [('engaged',valid&(local>=2)),('disengaged',valid&(local<2))]:
    beh.append(dict(session=sid,mouse=mouse,block=int(block),context=label,state=state,n_seconds=int(mask.sum()),running_fraction=np.mean(speed[mask]>=5) if mask.sum() else np.nan,mean_speed=np.mean(speed[mask]) if mask.sum() else np.nan,p50=np.nan,p90=np.nan,lick_hz=np.mean(lick[mask]) if mask.sum() else np.nan,pupil_valid_fraction=np.nan))
   for outcome in ['hit','miss','false_alarm','correct_reject']:
    for _,r in tr[tr[outcome].fillna(False)].iterrows():
     ct=r.change_time_no_display_delay
     if not np.isfinite(ct):continue
     rt=s.running.timestamps.to_numpy();rv=np.maximum(s.running.speed.to_numpy(),0);j=np.searchsorted(rt,[ct-1,ct]);x=rv[j[0]:j[1]]
     if len(x)>30:trialrows.append(dict(session=sid,mouse=mouse,outcome=outcome,pre_speed=float(np.nanmean(x))))
   # First lick in bouts separated by >=2 s, aligned wheel speed only.
   lt=s.licks.timestamps.to_numpy();lt=lt[(lt>=a+3)&(lt<b-3)];lt=lt[np.r_[True,np.diff(lt)>2]]
   rel=np.arange(-3,3.001,.1);rt=s.running.timestamps.to_numpy();rv=np.maximum(s.running.speed.to_numpy(),0)
   if len(lt):
    vals=np.array([np.interp(e+(rel[:-1]+rel[1:])/2,rt,rv) for e in lt])
    for t,v in zip((rel[:-1]+rel[1:])/2,vals.mean(axis=0)):licktrace.append(dict(session=sid,mouse=mouse,time=t,speed=v,n_bouts=len(lt)))
  if valid.sum()<100:continue
  rates=bin_counts(s,ids,edges).astype(float)
  x=speed[valid];Y=rates[:,valid]
  corr,p=shift_test(Y,x);q=multipletests(p,method='fdr_bh')[1]
  pv=valid&(pn>=30)&np.isfinite(pupil)
  pr=np.full(len(ids),np.nan);pp=np.ones(len(ids));rawp=np.full(len(ids),np.nan);spcorr=np.nan
  if pv.sum()>=100 and np.std(pupil[pv])>0 and np.std(speed[pv])>0:
   Z=np.column_stack([np.ones(pv.sum()),(pupil[pv]-np.mean(pupil[pv]))/np.std(pupil[pv])])
   xr=speed[pv]-Z@np.linalg.lstsq(Z,speed[pv],rcond=None)[0]
   yr=rates[:,pv];yr=yr-(Z@np.linalg.lstsq(Z,yr.T,rcond=None)[0]).T
   pr,pp=shift_test(yr,xr);rawp,_=shift_test(rates[:,pv],speed[pv]);spcorr=np.corrcoef(speed[pv],pupil[pv])[0,1]
  pq=multipletests(pp,method='fdr_bh')[1]
  runrate=np.mean(rates[:,run],axis=1) if run.sum()>=20 else np.full(len(ids),np.nan)
  stoprate=np.mean(rates[:,stop],axis=1) if stop.sum()>=20 else np.full(len(ids),np.nan)
  mi=(runrate-stoprate)/(runrate+stoprate+1e-12)
  for i,uid in enumerate(ids):unit.append(dict(session=sid,mouse=mouse,block=int(block),context=label,unit=int(uid),group=groups[i],r=corr[i],p=p[i],q=q[i],partial_r=pr[i],partial_p=pp[i],partial_q=pq[i],matched_raw_r=rawp[i],modulation_index=mi[i],rate_running=runrate[i],rate_stationary=stoprate[i],n_bins=int(valid.sum()),n_pupil_bins=int(pv.sum()),speed_pupil_r=spcorr))
  for g in GROUPS:
   ix=groups==g
   if not ix.any():continue
   mu=np.mean(rates[ix][:,valid],axis=1);norm=rates[ix]/np.maximum(mu[:,None],1)
   for lo,hi in zip(SPEED_EDGES[:-1],SPEED_EDGES[1:]):
    mask=valid&(speed>=lo)&(speed<hi)
    tuning.append(dict(session=sid,mouse=mouse,block=int(block),context=label,group=g,speed_lo=lo,speed_hi=hi,occupancy=mask.sum(),normalized_rate=np.mean(norm[:,mask]) if mask.sum()>=10 else np.nan,n_units=int(ix.sum())))
  # Fine time grid, all complete 100 ms bins and invalid intervals respected.
  ee=np.arange(np.ceil(a*10)/10,np.floor(b*10)/10+.001,.1)
  xx,nn=avg(s.running.timestamps.to_numpy(),np.maximum(s.running.speed.to_numpy(),0),ee)
  xx[(nn<4)|~exclude_invalid(s,ee)]=np.nan
  for kind in ['onset','offset']:
   ev=events(xx,ee,kind)
   # All samples in the alignment window must be valid.
   ev=np.array([t for t in ev if np.isfinite(xx[max(0,int(np.searchsorted(ee,t)-40)):int(np.searchsorted(ee,t)+40)]).all()])
   eventrows.append(dict(session=sid,mouse=mouse,block=int(block),context=label,event=kind,n_events=len(ev)))
   if len(ev)<5:continue
   for g in GROUPS:
    ix=(groups==g)&(np.mean(rates[:,valid],axis=1)>=1)
    if not ix.any():continue
    trace=mean_aligned(s,ids[ix],ev,np.mean(rates[ix][:,valid],axis=1))
    for t,v in zip(np.arange(-3.95,4,.1),trace):traces.append(dict(session=sid,mouse=mouse,block=int(block),context=label,event=kind,group=g,time=round(t,2),delta_fraction=v,n_events=len(ev),n_units=int(ix.sum())))
  if label in ['active','passive']:
   dd=d[d.omitted.eq(False)&d.image_name.notna()&d.is_change.eq(False)].copy()
   ts=dd.start_time.to_numpy();rt=s.running.timestamps.to_numpy();rv=np.maximum(s.running.speed.to_numpy(),0)
   # Mean wheel speed during response using cumulative sample sum, requires >=10 samples.
   good=np.isfinite(rv);c=np.r_[0,np.cumsum(np.where(good,rv,0))];cn=np.r_[0,np.cumsum(good)]
   j=np.searchsorted(rt,ts);k=np.searchsorted(rt,ts+.25);ns=cn[k]-cn[j]
   sv=np.divide(c[k]-c[j],ns,out=np.full(len(ts),np.nan),where=ns>=10)
   state=np.where(sv>=5,1,np.where(sv<1,0,-1))
   if s.invalid_times is not None:
    for _,rr in s.invalid_times.iterrows():
     aa=rr.get('start_time',np.nan);bb=rr.get('stop_time',rr.get('end_time',np.nan));state[(ts-.2<bb)&(ts+.25>aa)]=-1
   allpairs={g:[] for g in ['LGd','LP','VISp','VIS_higher']}
   for i,uid in enumerate(ids):
    g=groups[i]
    if g not in allpairs:continue
    sp=s.spikes(uid)
    resp=(np.searchsorted(sp,ts+.25)-np.searchsorted(sp,ts+.03))/.22
    base=(np.searchsorted(sp,ts)-np.searchsorted(sp,ts-.2))/.2
    for image in dd.image_name.unique():
     mask=dd.image_name.eq(image).to_numpy();m0=mask&(state==0);m1=mask&(state==1)
     if min(m0.sum(),m1.sum())<10:continue
     row=dict(session=sid,mouse=mouse,context=label,group=g,unit=int(uid),image=image,n_stationary=int(m0.sum()),n_running=int(m1.sum()),stationary=float(np.mean(resp[m0]-base[m0])),running=float(np.mean(resp[m1]-base[m1])),baseline_stationary=float(base[m0].mean()),baseline_running=float(base[m1].mean()))
     gainpairs.append(row);allpairs[g].append(row)
   for g,rows in allpairs.items():
    if len(rows)<30:continue
    z=pd.DataFrame(rows);x=z.stationary.to_numpy();y=z.running.to_numpy();A=np.column_stack([x,np.ones(len(x))]);coef=np.linalg.lstsq(A,y,rcond=None)[0]
    # CV holds out units, so repeated images of a unit cannot cross folds.
    uu=z.unit.unique();RNG.shuffle(uu);folds=np.array_split(uu,5);errs={m:[] for m in ['additive','multiplicative','full','identity']}
    for fold in folds:
     te=z.unit.isin(fold).to_numpy();tr=~te
     if te.sum()==0 or tr.sum()<3:continue
     slope=np.dot(x[tr],y[tr])/max(np.dot(x[tr],x[tr]),1e-12);inter=(y[tr]-x[tr]).mean();cf=np.linalg.lstsq(A[tr],y[tr],rcond=None)[0]
     for m,pred in [('additive',x[te]+inter),('multiplicative',x[te]*slope),('full',A[te]@cf),('identity',x[te])]:errs[m].extend((y[te]-pred)**2)
    gains.append(dict(session=sid,mouse=mouse,context=label,group=g,slope=coef[0],intercept=coef[1],n_pairs=len(z),n_units=z.unit.nunique(),**{m+'_mse':np.mean(v) for m,v in errs.items()}))
 for name,rows in [('blocks',blocks),('behavior',beh),('units',unit),('tuning',tuning),('traces',traces),('events',eventrows),('gain',gains),('gain_pairs',gainpairs),('lick_trace',licktrace),('trials',trialrows)]:
  pd.DataFrame(rows).to_csv(out/f'{sid}_{name}.csv',index=False)
 info=dict(session=sid,mouse=mouse,n_units=len(ids),n_all_qc_units=len(s.units),groups=u.group.value_counts().to_dict(),performance=s.meta.get('performance'),invalid_intervals=0 if s.invalid_times is None else len(s.invalid_times))
 (out/f'{sid}_done.json').write_text(json.dumps(info,indent=2));print('DONE',sid,flush=True)
 del s;gc.collect()

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',default='/root/work/running_thalamus/results');p.add_argument('--session',type=int);args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 if args.session:session(args.session,out);return
 # This mode is launched only after readiness, to bind the final selection.
 if not Path('/data/vbn/pipeline.done').exists():raise RuntimeError('Wait for /data/vbn/pipeline.done before full run')
 sel=pd.read_csv('/data/vbn/sessions_selected.csv');sel.to_csv(out/'sessions_selected.csv',index=False)
 for sid in sel.ecephys_session_id.astype(int):
  if not (out/f'{sid}_done.json').exists():session(sid,out)
 (out/'analysis.done').write_text('complete\n')
if __name__=='__main__':main()
