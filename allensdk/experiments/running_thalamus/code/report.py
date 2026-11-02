#!/usr/bin/env python3
"""Build self-contained report and compact source tables from analyze.py outputs.
Usage: python report.py --raw ../results --out ../deliverables
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import argparse,json,base64,io,html,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
P=argparse.ArgumentParser();P.add_argument('--raw',type=Path,required=True);P.add_argument('--out',type=Path,required=True);args=P.parse_args()
raw=args.raw;out=args.out;dest=out/'results';dest.mkdir(parents=True,exist_ok=True)
G=['LGd','LP','MG','post_thal','other_thal','VISp','VIS_higher','SC_MRN','hippocampus']
C=dict(zip(G,['#2a78d6','#eb6834','#e87ba4','#6250d6','#6250d6','#1baf7a','#eda100','#008300','#e34948']))
RNG=np.random.default_rng(903)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15,'axes.axisbelow':True,'lines.linewidth':1.7,'figure.facecolor':'white','savefig.facecolor':'white'})
sel=pd.read_csv(raw/'sessions_selected.csv');bad=sel.loc[sel.thalamus_histology_flag.eq(True),'ecephys_session_id'].tolist();good=sel.loc[~sel.ecephys_session_id.isin(bad),'ecephys_session_id'].tolist()
sel.to_csv(dest/'sessions_selected.csv',index=False)
audit=pd.read_csv(raw/'running_sample_audit.csv');audit.to_csv(dest/'running_sample_audit.csv',index=False)

def read(name):
 vals=[]
 for p in raw.glob(f'*_{name}.csv'):
  try:d=pd.read_csv(p)
  except pd.errors.EmptyDataError:continue
  if len(d):vals.append(d)
 return pd.concat(vals,ignore_index=True) if vals else pd.DataFrame()

def ci(vals,mice=None,nboot=2000):
 x=np.asarray(vals,float);ok=np.isfinite(x);x=x[ok]
 if not len(x):return np.nan,np.nan,np.nan,0,0
 m=np.asarray(mice)[ok] if mice is not None else np.arange(len(x));uu=np.unique(m)
 if len(uu)<2:return float(np.mean(x)),np.nan,np.nan,len(x),len(uu)
 # Resample mice; retain all sessions of each selected mouse and equal session weighting.
 inds=[np.where(m==u)[0] for u in uu]
 # The same data get the same bootstrap draws in figures, tables and prose.
 seed=int.from_bytes(hashlib.sha256(x.tobytes()+'|'.join(map(str,m)).encode()).digest()[:8],'little') ^ 903
 local_rng=np.random.default_rng(seed)
 draw=local_rng.integers(0,len(uu),size=(nboot,len(uu)))
 sums=np.array([x[j].sum() for j in inds]);counts=np.array([len(j) for j in inds])
 boots=sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
 return float(x.mean()),*np.quantile(boots,[.025,.975]).tolist(),len(x),len(uu)

def tabstats(df,keys,values):
 rows=[]
 for key,d in df.groupby(keys[0] if len(keys)==1 else keys):
  if not isinstance(key,tuple):key=(key,)
  for value in values:
   v,l,h,n,nm=ci(d[value],d.mouse)
   rows.append(dict(zip(keys,key),metric=value,mean=v,lo=l,hi=h,n_sessions=n,n_mice=nm))
 return pd.DataFrame(rows)

def fmt(v,l,h,scale=1,digits=2):
 if not np.isfinite(v):return 'not estimable'
 a=f'{v*scale:.{digits}f}'
 return a+(f' [{l*scale:.{digits}f}, {h*scale:.{digits}f}]' if np.isfinite(l) else ' [CI unavailable]')

def ss(df,column,scale=1,digits=2):
 v,l,h,n,nm=ci(df[column],df.mouse);return f'{fmt(v,l,h,scale,digits)}; n={n} sessions, {nm} mice'

def table(df):return df.to_html(index=False,border=0,classes='data',escape=True,na_rep='NA',float_format=lambda x:f'{x:.3f}')

figs={}
def save(fig,name,caption):
 fig.savefig(dest/f'{name}.png',dpi=145,bbox_inches='tight');plt.close(fig)
 b=base64.b64encode((dest/f'{name}.png').read_bytes()).decode();figs[name]=f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{b}"><figcaption>{caption}</figcaption></figure>'

units=read('units');beh=read('behavior');blocks=read('blocks');traces=read('traces');events=read('events');tun=read('tuning');gain=read('gain');lick=read('lick_trace');trials=read('trials');pairs=read('gain_pairs')
for name,d in [('block_inventory',blocks),('behavior_session_block',beh),('event_counts',events),('speed_tuning_session_block',tun),('lick_speed_session',lick),('gain_session',gain)]:d.to_csv(dest/f'{name}.csv',index=False)
# One row per session, region and context. Gray blocks are combined with bin weighting.
srows=[]
for (sid,mouse,context,g),d in units.groupby(['session','mouse','context','group']):
 # Natural image blocks are unique. For gray, collapse repeated units before summaries.
 if d.unit.duplicated().any():
  d=d.sort_values('n_bins',ascending=False).drop_duplicates('unit')
 srows.append(dict(session=sid,mouse=mouse,context=context,group=g,n_units=len(d),r=d.r.mean(),median_r=d.r.median(),mi=d.modulation_index.mean(),positive=(d.q.lt(.05)&d.r.gt(0)).mean(),negative=(d.q.lt(.05)&d.r.lt(0)).mean(),partial_positive=(d.partial_q.lt(.05)&d.partial_r.gt(0)).mean(),partial_negative=(d.partial_q.lt(.05)&d.partial_r.lt(0)).mean(),matched_r=d.matched_raw_r.mean(),partial_r=d.partial_r.mean(),n_partial_units=d.partial_r.notna().sum(),pupil_fraction=d.n_pupil_bins.iloc[0]/d.n_bins.iloc[0],speed_pupil_r=d.speed_pupil_r.iloc[0],median_abs_matched_r=d.matched_raw_r.abs().median(),median_abs_partial_r=d.partial_r.abs().median()))
sr=pd.DataFrame(srows);sr['histology_flag']=sr.session.isin(bad);sr.to_csv(dest/'session_region_coupling.csv',index=False)
primary=sr[sr.session.isin(good)];active=primary[primary.context.eq('active')]
metrics=['r','median_r','mi','positive','negative','partial_r','matched_r','partial_positive','partial_negative','pupil_fraction','speed_pupil_r','median_abs_matched_r','median_abs_partial_r']
summary=tabstats(primary,['context','group'],metrics);summary.to_csv(dest/'coupling_summary.csv',index=False)
sens=tabstats(sr,['context','group'],['r','mi','positive','negative']);sens.to_csv(dest/'histology_included_summary.csv',index=False)
# Combine event means within each session, weighted by event number. Both image blocks only.
t=traces[traces.session.isin(good)&traces.context.isin(['active','passive'])].copy()
def combine_trace(df):
 rows=[]
 for key,d in df.groupby(['session','mouse','event','group','time']):
  rows.append(dict(zip(['session','mouse','event','group','time'],key),delta_fraction=np.average(d.delta_fraction,weights=d.n_events),n_events=d.n_events.sum(),n_units=d.n_units.max()))
 return pd.DataFrame(rows)
combined=combine_trace(t);combined.to_csv(dest/'transition_traces_session.csv',index=False)
t.to_csv(dest/'transition_traces_context.csv',index=False)
trace_stats=[];latencies=[]
for (event,g),d in combined.groupby(['event','group']):
 mat=d.pivot(index=['session','mouse'],columns='time',values='delta_fraction');tt=mat.columns.to_numpy(float);xx=mat.to_numpy();m=mat.index.get_level_values('mouse').to_numpy();uu=np.unique(m);inds=[np.where(m==u)[0] for u in uu]
 boot=np.array([np.nanmean(xx[np.concatenate([inds[j] for j in RNG.integers(0,len(uu),len(uu))])],axis=0) for _ in range(2000)])
 mean=np.nanmean(xx,axis=0);lo,hi=np.nanquantile(boot,[.025,.975],axis=0)
 for ti,v,l,h in zip(tt,mean,lo,hi):trace_stats.append(dict(event=event,group=g,time=ti,mean=v,lo=l,hi=h,n_sessions=len(xx),n_mice=len(uu),n_events=int(d.groupby('session').n_events.first().sum())))
 def crossing(z):
  eligible=(tt>=-2)&(tt<=2);hit=(np.abs(z)>=.1)&eligible
  starts=np.where(np.convolve(hit.astype(int),np.ones(3,dtype=int),mode='valid')==3)[0]
  return tt[starts[0]] if len(starts) else np.nan
 lat=crossing(mean);bl=np.array([crossing(z) for z in boot]);finite=np.isfinite(bl)
 l,h=np.quantile(bl[finite],[.025,.975]) if finite.sum()>=100 and np.isfinite(lat) else [np.nan,np.nan]
 # First 300 ms interval also outside pointwise zero CI. No familywise claim.
 outside=((lo>0)|(hi<0))&(np.abs(mean)>=.1)&(tt>=-2)&(tt<=2)
 j=np.where(np.convolve(outside.astype(int),np.ones(3,dtype=int),mode='valid')==3)[0]
 latencies.append(dict(event=event,group=g,threshold_latency_s=lat,lo=l,hi=h,bootstrap_detection_fraction=finite.mean(),first_pointwise_supported_s=tt[j[0]] if len(j) else np.nan,n_sessions=len(xx),n_mice=len(uu),n_events=int(d.groupby('session').n_events.first().sum())))
ts=pd.DataFrame(trace_stats);lat=pd.DataFrame(latencies);ts.to_csv(dest/'transition_trace_summary.csv',index=False);lat.to_csv(dest/'transition_latency.csv',index=False)
# Main summary.
fig,axs=plt.subplots(1,3,figsize=(15,6),gridspec_kw={'width_ratios':[1,1.2,1.7]})
y=np.arange(len(G))
for i,g in enumerate(G):
 d=active[active.group.eq(g)];v,l,h,n,nm=ci(d.mi,d.mouse)
 axs[0].errorbar(v,i,xerr=[[max(v-l,0)],[max(h-v,0)]],fmt='o',color=C[g],capsize=2)
 for key,offset,marker in [('positive',-.13,'>'),('negative',.13,'<')]:
  v,l,h,n,nm=ci(d[key],d.mouse);axs[1].errorbar(v*100,i+offset,xerr=[[max(v-l,0)*100],[max(h-v,0)*100]],fmt=marker,color=C[g],capsize=2)

for ax in axs[:2]:ax.set_yticks(y);ax.set_yticklabels(G);ax.invert_yaxis();ax.axvline(0,color='#8a8984',lw=1)
axs[0].set_yticklabels([f'{g} (n={int(active[active.group==g].mi.notna().sum())})' for g in G])
axs[0].set(xlabel='Running modulation index (unitless)',title='Running changes mean firing')
axs[1].set(xlabel='Significant units (%), session mean',title='Both coupling signs occur')
axs[1].plot([],[],'>',color='#8a8984',label='Positive');axs[1].plot([],[],'<',color='#8a8984',label='Negative');axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=8,ncol=2)
hm=ts[ts.event.eq('onset')].pivot(index='group',columns='time',values='mean').reindex(G)
vmax=max(.2,float(np.nanquantile(np.abs(hm.to_numpy()),.95)))
cmap=LinearSegmentedColormap.from_list('bgr',['#2a78d6','#f4f3ef','#c64c42'])
im=axs[2].imshow(hm.to_numpy(),aspect='auto',extent=[-4,4,len(G)-.5,-.5],cmap=cmap,vmin=-vmax,vmax=vmax)
axs[2].axvline(0,color='black',lw=1);axs[2].set_yticks(y);axs[2].set_yticklabels([f'{g} (n={int(lat[(lat.event=="onset")&(lat.group==g)].n_sessions.iloc[0]) if len(lat[(lat.event=="onset")&(lat.group==g)]) else 0})' for g in G]);axs[2].set(xlabel='Time from ≥5 cm/s crossing (s)',title='Activity around run onset')
axs[2].grid(False);fig.colorbar(im,ax=axs[2],shrink=.6,extend='both',label='Change / mean rate (unitless)');fig.tight_layout()
save(fig,'main_summary','Left and middle: active-task summaries, excluding three histology-flagged sessions. Error bars are 95% mouse-cluster bootstrap CIs. Significant units pass circular-shift testing and within-session/block FDR q<0.05. Right: onset traces combine active and passive replay within each session, weighted by event counts; rows show contributing session counts. Gray screen is excluded from this timing panel. Color limits use the 95th percentile of absolute changes, with saturated values marked by colorbar extensions.')
# Behavior, use all sessions. Gray time weighting across two blocks.
brows=[]
for key,d in beh.groupby(['session','mouse','context','state']):
 row=dict(zip(['session','mouse','context','state'],key));row['n_seconds']=d.n_seconds.sum()
 for k in ['running_fraction','mean_speed','lick_hz']:
  z=d[k].notna()&(d.n_seconds>0);row[k]=np.average(d.loc[z,k],weights=d.loc[z,'n_seconds']) if z.any() else np.nan
 brows.append(row)
bs=pd.DataFrame(brows);bs.to_csv(dest/'behavior_session.csv',index=False)
bstats=tabstats(bs,['context','state'],['running_fraction','mean_speed','lick_hz']);bstats.to_csv(dest/'behavior_summary.csv',index=False)
fig,axs=plt.subplots(2,2,figsize=(12,9))
contexts=['active','passive','gray'];neutral=['#555555','#999999','#cccccc']
for sid,d in bs[bs.state.eq('all')].groupby('session'):
 vals=d.set_index('context').reindex(contexts).running_fraction*100;axs[0,0].plot(range(3),vals,'o-',color='#8a8984',alpha=.4,lw=.8,ms=3)
for i,c in enumerate(contexts):
 d=bs[(bs.context==c)&(bs.state=='all')];v,l,h,n,nm=ci(d.running_fraction,d.mouse);axs[0,0].errorbar(i,v*100,yerr=[[max(v-l,0)*100],[max(h-v,0)*100]],fmt='o',color='black',capsize=4)
axs[0,0].set(xticks=range(3),xticklabels=contexts,ylabel='Time at ≥5 cm/s (%)',title='Running occupies different fractions of each block')
occ=tun[tun.group.eq('behavior')].copy();orows=[]
for key,d in occ.groupby(['session','mouse','context','speed_lo']):
 # Match block duration from behavior to combine gray screen.
 weights=np.array([beh[(beh.session==r.session)&(beh.block==r.block)&(beh.state=='all')].n_seconds.iloc[0] for _,r in d.iterrows()]);orows.append(dict(zip(['session','mouse','context','speed_lo'],key),occupancy=np.average(d.occupancy,weights=weights)))
oc=pd.DataFrame(orows);oc.to_csv(dest/'speed_distribution_session.csv',index=False)
for c,col in zip(contexts,neutral):
 dd=oc[oc.context==c];arr=[]
 for lo in [0,1,5,10,20,40]:
  d=dd[dd.speed_lo==lo];v,l,h,n,nm=ci(d.occupancy,d.mouse);arr.append([v,l,h])
 arr=np.array(arr)*100;axs[0,1].plot(range(6),arr[:,0],'o-',color=col,label=c);axs[0,1].fill_between(range(6),arr[:,1],arr[:,2],color=col,alpha=.12)
axs[0,1].set(xticks=range(6),xticklabels=['0–1','1–5','5–10','10–20','20–40','≥40'],xlabel='Speed bin (cm/s)',ylabel='Time in bin (%)',title='Speed distributions vary across sessions');axs[0,1].legend()
ls=tabstats(lick,['time'],['speed']);ls.to_csv(dest/'lick_speed_summary.csv',index=False)
axs[1,0].plot(ls.time,ls['mean'],color='#555555');axs[1,0].fill_between(ls.time,ls.lo,ls.hi,color='#8a8984',alpha=.25);axs[1,0].axvline(0,color='black',lw=1);axs[1,0].set(xlabel='Time from first lick in bout (s)',ylabel='Wheel speed (cm/s)',title='Running slows around lick bouts')
for sid,d in bs[(bs.context=='active')&bs.state.isin(['engaged','disengaged'])].groupby('session'):
 vals=d.set_index('state').reindex(['disengaged','engaged']).running_fraction*100;axs[1,1].plot([0,1],vals,'o-',color='#8a8984',alpha=.5,lw=.8,ms=3)
axs[1,1].set(xticks=[0,1],xticklabels=['<2 rewards/min','≥2 rewards/min'],ylabel='Time at ≥5 cm/s (%)',title='Running and local reward engagement covary')
fig.tight_layout();save(fig,'running_behavior','All 16 sessions are shown for running behavior. Each thin line joins one session; bands and thick error bars are 95% mouse-cluster bootstrap CIs. Engagement uses earned hit rewards in a centered 120 s window and is an operational measure, not an independent cause. Lick bouts start after at least 2 s without licking.')
# Normalized speed tuning, active/passive.
fig,axs=plt.subplots(3,3,figsize=(13,10),sharex=True)
stun=tun[tun.session.isin(good)&tun.group.isin(G)&tun.context.isin(['active','passive'])]
tstats=tabstats(stun,['context','group','speed_lo'],['normalized_rate']);tstats.to_csv(dest/'speed_tuning_summary.csv',index=False)
for ax,g in zip(axs.flat,G):
 for c,style in [('active','-'),('passive','--')]:
  d=tstats[(tstats.group==g)&(tstats.context==c)].sort_values('speed_lo');x=np.arange(len(d));ax.plot(x,d['mean'],style,color=C[g],label=c);ax.fill_between(x,d.lo,d.hi,color=C[g],alpha=.12)
 ax.axhline(1,color='#8a8984',lw=.8);ax.set(title=g,ylabel='Rate / block mean (unitless)',xticks=range(6),xticklabels=['0–1','1–5','5–10','10–20','20–40','≥40'],xlabel='Speed bin (cm/s)');ax.legend(fontsize=8)
fig.suptitle('Speed tuning differs across regions and task blocks',fontsize=14);fig.tight_layout();save(fig,'speed_tuning','Within-unit rates are divided by max(block mean rate, 1 spike/s), then averaged within sessions. Bins require at least 10 valid seconds. Bands are 95% mouse-cluster bootstrap CIs; differences in sampled units and speed occupancy can affect the curves.')
# Transition traces with session CIs, onset and offset one figure each.
wheel=pd.read_csv(raw/'transition_speed.csv');wheel=wheel[wheel.session.isin(good)];wheel.to_csv(dest/'transition_speed_session.csv',index=False)
for event in ['onset','offset']:
 fig,axs=plt.subplots(5,2,figsize=(12,14),sharex=True)
 tt=t[t.event==event]
 context_stats=tabstats(tt,['context','group','time'],['delta_fraction']);context_stats.to_csv(dest/f'{event}_context_summary.csv',index=False)
 for ax,g in zip(axs.flat,G):
  for c,style in [('active','-'),('passive','--')]:
   d=context_stats[(context_stats.group==g)&(context_stats.context==c)].sort_values('time')
   if not len(d):continue
   ax.plot(d.time,d['mean'],style,color=C[g],label=f'{c}, n={int(d.n_sessions.max())}');ax.fill_between(d.time,d.lo,d.hi,color=C[g],alpha=.1)
  ax.axvline(0,color='black',lw=1);ax.axhline(0,color='#8a8984',lw=.8);ax.set(title=g,xlabel=f'Time from run {event} (s)',ylabel='Change / mean rate (unitless)');ax.legend(fontsize=8)
 ax=axs.flat[9]
 ws=tabstats(wheel[wheel.event==event],['context','time'],['speed']);ws.to_csv(dest/f'{event}_speed_summary.csv',index=False)
 for cc,sty in [('active','-'),('passive','--')]:
  dd=ws[ws.context==cc].sort_values('time');ax.plot(dd.time,dd['mean'],sty,color='#555555',label=f'{cc}, n={int(dd.n_sessions.max())}');ax.fill_between(dd.time,dd.lo,dd.hi,color='#8a8984',alpha=.15)
 ax.axvline(0,color='black',lw=1);ax.axhline(5 if event=='onset' else 1,color='#8a8984',lw=.8);ax.set(title='Wheel speed on the same qualifying bouts',xlabel=f'Time from run {event} (s)',ylabel='Wheel speed (cm/s)');ax.legend(fontsize=8)
 fig.suptitle(f'Population firing around locomotion {event}s',fontsize=14);fig.tight_layout();save(fig,f'{event}_traces','Only sessions with at least five qualifying events contribute. Baseline is −4 to −2 s, with unit rates scaled by block mean; units below 1 spike/s are excluded. Bands are 95% mouse-cluster bootstrap CIs. Pointwise bands do not correct for testing across time. Time zero is a speed-threshold crossing, which follows the start of wheel acceleration for onsets.')
# Pupil.
fig,axs=plt.subplots(1,3,figsize=(15,5))
for i,g in enumerate(G):
 d=active[active.group==g]
 for key,off,marker in [('matched_r',-.12,'o'),('partial_r',.12,'s')]:
  v,l,h,n,nm=ci(d[key],d.mouse);axs[0].errorbar(v,i+off,xerr=[[max(v-l,0)],[max(h-v,0)]],fmt=marker,color=C[g],capsize=2)
 for key,off,marker in [('median_abs_matched_r',-.12,'o'),('median_abs_partial_r',.12,'s')]:
  v,l,h,n,nm=ci(d[key],d.mouse);axs[1].errorbar(v,i+off,xerr=[[max(v-l,0)],[max(h-v,0)]],fmt=marker,color=C[g],capsize=2)
 for key,off,marker in [('partial_positive',-.12,'>'),('partial_negative',.12,'<')]:
  v,l,h,n,nm=ci(d[key],d.mouse);axs[2].errorbar(v*100,i+off,xerr=[[max(v-l,0)*100],[max(h-v,0)*100]],fmt=marker,color=C[g],capsize=2)
for ax in axs:ax.set_yticks(range(9));ax.set_yticklabels(G);ax.invert_yaxis();ax.axvline(0,color='#8a8984',lw=.8)
for ax in axs[:2]:
 ax.plot([],[],'o',color='#8a8984',label='Raw, pupil-valid bins');ax.plot([],[],'s',color='#8a8984',label='Pupil-adjusted');ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.18))
axs[0].set(xlabel='Mean unit correlation r (unitless)',title='Some speed coupling remains after pupil adjustment');axs[1].set(xlabel='Median |unit r| (unitless)',title='Absolute coupling on matched bins');axs[2].set(xlabel='Significant pupil-adjusted units (%)',title='Residual positive and negative coupling');axs[2].plot([],[],'>',color='#8a8984',label='Positive');axs[2].plot([],[],'<',color='#8a8984',label='Negative');axs[2].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.18));fig.tight_layout();save(fig,'pupil_adjustment','Active task, primary sessions. Raw and partial correlations in the first two panels use exactly the same pupil-valid seconds. Pupil area and an intercept are regressed from speed and firing rate; residual speed is circularly shifted for partial-correlation null tests. Error bars are 95% mouse-cluster bootstrap CIs. A linear pupil covariate cannot remove all arousal or movement confounding.')
# Gain.
gp=gain[gain.session.isin(good)].copy();gp['cv_add_minus_mult']=gp.additive_mse-gp.multiplicative_mse;gp['cv_full_minus_identity']=gp.full_mse-gp.identity_mse;gp.to_csv(dest/'gain_primary_session.csv',index=False)
gstats=tabstats(gp,['context','group'],['slope','intercept','cv_add_minus_mult','cv_full_minus_identity']);gstats.to_csv(dest/'gain_summary.csv',index=False)
fig,axs=plt.subplots(2,2,figsize=(12,9));gg=['LGd','LP','VISp','VIS_higher']
for ax,metric,title,ylabel,ref in zip(axs.flat,['slope','intercept','cv_add_minus_mult','cv_full_minus_identity'],['Running versus stationary response slopes','Response offsets after baseline subtraction','Additive versus multiplicative prediction','Full fit versus unchanged responses'],['Slope a (unitless)','Intercept b (spikes/s)','MSE additive − multiplicative ((spikes/s)²)','MSE full − identity ((spikes/s)²)'],[1,0,0,0]):
 for j,g in enumerate(gg):
  for c,off,m in [('active',-.12,'o'),('passive',.12,'s')]:
   d=gp[(gp.group==g)&(gp.context==c)];v,l,h,n,nm=ci(d[metric],d.mouse)
   ax.errorbar(j+off,v,yerr=[[max(v-l,0)],[max(h-v,0)]],fmt=m,color=C[g],capsize=2)
 ax.axhline(ref,color='#8a8984',lw=1);ax.set(xticks=range(4),xticklabels=gg,ylabel=ylabel,title=title)
 ax.plot([],[],'o',color='#8a8984',label='active');ax.plot([],[],'s',color='#8a8984',label='passive');ax.legend(fontsize=8)
fig.tight_layout();save(fig,'visual_gain','Non-change, non-omitted natural-image flashes; responses are 30–250 ms minus a −200–0 ms baseline. Each unit-image pair requires at least ten running and ten stationary flashes. Fits are per session and region. Cross-validation holds out entire units. Positive additive-minus-multiplicative MSE favors multiplicative prediction; negative favors additive. Negative full-minus-identity MSE favors a fitted change. Error bars are 95% mouse-cluster bootstrap CIs. Slopes are descriptive and can be biased toward zero by noise in stationary estimates.')
# Context paired differences.
cr=[]
for g in G:
 da=primary[(primary.group==g)&(primary.context=='active')].set_index('session');dp=primary[(primary.group==g)&(primary.context=='passive')].set_index('session');common=da.index.intersection(dp.index)
 for sid in common:cr.append(dict(session=sid,mouse=da.loc[sid,'mouse'],group=g,delta_r=da.loc[sid,'r']-dp.loc[sid,'r'],delta_mi=da.loc[sid,'mi']-dp.loc[sid,'mi'],delta_positive=da.loc[sid,'positive']-dp.loc[sid,'positive'],delta_negative=da.loc[sid,'negative']-dp.loc[sid,'negative']))
cr=pd.DataFrame(cr);cr.to_csv(dest/'context_paired_session.csv',index=False);cstats=tabstats(cr,['group'],['delta_r','delta_mi','delta_positive','delta_negative']);cstats.to_csv(dest/'context_paired_summary.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(12,6))
for i,g in enumerate(G):
 d=cr[cr.group==g]
 for ax,k in zip(axs,['delta_r','delta_mi']):
  v,l,h,n,nm=ci(d[k],d.mouse);ax.errorbar(v,i,xerr=[[max(v-l,0)],[max(h-v,0)]],fmt='o',color=C[g],capsize=3)
for ax in axs:ax.set_yticks(range(9));ax.set_yticklabels(G);ax.invert_yaxis();ax.axvline(0,color='#8a8984',lw=1)
axs[0].set(xlabel='Active − passive mean r (unitless)',title='Speed coupling depends on task context');axs[1].set(xlabel='Active − passive modulation index (unitless)',title='Running/stationary contrast also varies');fig.tight_layout();save(fig,'context_difference','Paired differences within sessions, using the same QC-filtered units in active and passive replay. Positive values mean stronger active-task modulation. Error bars are 95% mouse-cluster bootstrap CIs. Blocks occur in a fixed order, so context, time and behavior are not separated experimentally.')
# Human-readable region summary with unit and session sample sizes.
rr=[]
for g in G:
 d=active[active.group==g]
 row={'Region':g,'Sessions':len(d),'Mice':d.mouse.nunique(),'Units':int(d.n_units.sum()),'MI sessions':int(d.mi.notna().sum()),'MI mice':int(d.loc[d.mi.notna(),'mouse'].nunique())}
 for k,label,scale,digits in [('mi','MI [95% CI]',1,2),('positive','Positive % [CI]',100,1),('negative','Negative % [CI]',100,1),('partial_r','Partial r [CI]',1,3)]:
  v,l,h,n,nm=ci(d[k],d.mouse);row[label]=fmt(v,l,h,scale,digits)
 rr.append(row)
regiontable=pd.DataFrame(rr);regiontable.to_csv(dest/'report_region_table.csv',index=False)
# Sensitivity in paired session-summary terms, no formal difference CI for nested samples.
senrows=[]
for g in G[:5]:
 a=active[active.group==g];b=sr[(sr.group==g)&(sr.context=='active')]
 senrows.append({'Region':g,'Primary r [CI]':ss(a,'r',digits=3),'All-session r [CI]':ss(b,'r',digits=3),'Primary MI [CI]':ss(a,'mi',digits=3),'All-session MI [CI]':ss(b,'mi',digits=3)})
# Trial outcomes aggregated per session.
trials.to_csv(dest/'trial_speed_events.csv',index=False)
trial_session=trials.groupby(['session','mouse','outcome'],as_index=False).agg(pre_speed=('pre_speed','mean'),n_trials=('pre_speed','size'));trial_session.to_csv(dest/'trial_speed_session.csv',index=False)
trial_stats=tabstats(trial_session,['outcome'],['pre_speed']);trial_stats.to_csv(dest/'trial_speed_summary.csv',index=False)
infos=[json.loads(p.read_text()) for p in raw.glob('*_done.json')];inf=pd.DataFrame(infos);nall=int(inf.n_units.sum());nprimary=int(inf[inf.session.isin(good)].n_units.sum());nm=sel.mouse_id.nunique();nmg=sel[sel.ecephys_session_id.isin(good)].mouse_id.nunique()
def behavior_stat(context,state,k,scale=1,digits=1):return ss(bs[(bs.context==context)&(bs.state==state)],k,scale,digits)
def region_stat(g,k,scale=1,digits=2):return ss(active[active.group==g],k,scale,digits)
# Data-derived narrative, avoid selecting a single dramatic region without full table.
meanrank=active.groupby('group').r.mean().sort_values(ascending=False);top=meanrank.index[0]
ld=bs[(bs.context=='active')&bs.state.isin(['licking','no_lick'])].pivot(index=['session','mouse'],columns='state',values='mean_speed').reset_index();ld['difference']=ld.licking-ld.no_lick;ld.to_csv(dest/'lick_vs_no_lick_speed.csv',index=False)
eng=bs[(bs.context=='active')&bs.state.isin(['engaged','disengaged'])].pivot(index=['session','mouse'],columns='state',values='running_fraction').reset_index();eng['difference']=eng.engaged-eng.disengaged;eng.to_csv(dest/'engagement_difference.csv',index=False)
# Exact trace n and latency tables, CIs conditional on detection.
latshow=lat.copy();latshow=latshow.rename(columns={'threshold_latency_s':'10% crossing (s)','bootstrap_detection_fraction':'Bootstrap crossing fraction','first_pointwise_supported_s':'Pointwise-supported crossing (s)'})
# Gain counts and model contrasts.
gainrows=[]
for (context,g),d in gp.groupby(['context','group']):
 gainrows.append({'Context':context,'Region':g,'Sessions':len(d),'Mice':d.mouse.nunique(),'Units':int(d.n_units.sum()),'Unit-image pairs':int(d.n_pairs.sum()),'Slope [CI]':ss(d,'slope'),'Offset spikes/s [CI]':ss(d,'intercept'),'Add − mult MSE [CI]':ss(d,'cv_add_minus_mult')})
gaintable=pd.DataFrame(gainrows);gaintable.to_csv(dest/'report_gain_table.csv',index=False)
# Coupling retention, defined within session, avoid dividing close-to-zero signed means.
pupilrows=[]
for g in G:
 d=active[active.group==g].copy();d['retention']=d.median_abs_partial_r/d.median_abs_matched_r
 pupilrows.append({'Region':g,'Matched raw |r| [CI]':ss(d,'median_abs_matched_r',digits=3),'Partial |r| [CI]':ss(d,'median_abs_partial_r',digits=3),'Retained magnitude % [CI]':ss(d,'retention',100,1),'Partial positive % [CI]':ss(d,'partial_positive',100,1),'Partial negative % [CI]':ss(d,'partial_negative',100,1)})
pd.DataFrame(pupilrows).to_csv(dest/'report_pupil_table.csv',index=False)
# Baseline and evoked rates tables aggregated over units/images, within-session first.
pp=pairs[pairs.session.isin(good)];pairmeans=pp.groupby(['session','mouse','context','group'],as_index=False)[['stationary','running','baseline_stationary','baseline_running']].mean();pairmeans.to_csv(dest/'visual_response_session.csv',index=False)
# Source data status and checks.
checks={'n_sessions':len(sel),'n_mice':int(nm),'primary_sessions':len(good),'primary_mice':int(nmg),'qc_target_units_all':nall,'qc_target_units_primary':nprimary,'flagged_sessions':bad,'all_sessions_completed':len(infos)==len(sel),'blocks':blocks.groupby(['block','label','name']).size().reset_index(name='n_sessions').to_dict('records'),'invalid_intervals_total':int(inf.invalid_intervals.sum()),'null_shifts':999,'bootstrap_replicates':2000}
(dest/'analysis_summary.json').write_text(json.dumps(checks,indent=2,default=str))
def describe(df,column,unit='',scale=1,digits=2):
 v,l,h,n,nm=ci(df[column],df.mouse)
 return f'{fmt(v,l,h,scale,digits)}{unit}, across {n} sessions from {nm} mice'
def bd(context,state,column,unit='',scale=1,digits=1):
 return describe(bs[(bs.context==context)&(bs.state==state)],column,unit,scale,digits)
def rd(g,column,unit='',scale=1,digits=2):
 return describe(active[active.group==g],column,unit,scale,digits)
changed=[];unchanged=[]
for g in G[:5]:
 a=active[active.group==g].r.mean();b=sr[(sr.group==g)&(sr.context=='active')].r.mean()
 (unchanged if np.sign(a)==np.sign(b) else changed).append(g)
sensitivity_text='Including flagged sessions preserves the direction of active mean r in '+', '.join(unchanged)+'.'
if changed:sensitivity_text+=' The sign changes in '+', '.join(changed)+', where the intervals include zero in both samples.'
d0=summary[(summary.context=='active')&(summary.group=='other_thal')&(summary.metric=='mi')].iloc[0]
d1=sens[(sens.context=='active')&(sens.group=='other_thal')&(sens.metric=='mi')].iloc[0]
if d0.lo<=0 and d1.lo>0:sensitivity_text+=' The other_thal modulation-index CI excludes zero only when flagged sessions are included, so that result is sensitive to their inclusion.'
else:sensitivity_text+=' The other_thal modulation-index estimates remain uncertain; this heterogeneous grouping should be interpreted cautiously.'
def short_stat(df,metric,scale=1,digits=2,**keys):
 d=df[df.metric==metric]
 for k,v in keys.items():d=d[d[k]==v]
 r=d.iloc[0]
 return fmt(r['mean'],r.lo,r.hi,scale,digits)
summarytext=f'''Running speed is recorded and can be mapped to firing in the sampled thalamic regions, but the associations do not establish that running causes activation. Across {len(sel)} sessions from {nm} mice, active-task time at ≥5 cm/s averaged {short_stat(bstats,'running_fraction',100,1,context='active',state='all')}%. In the primary sample of {len(good)} sessions from {nmg} mice, containing {int(active[active.group=="LGd"].n_units.sum())} LGd and {int(active[active.group=="LP"].n_units.sum())} LP units, LGd had {short_stat(summary,'positive',100,1,context='active',group='LGd')}% positively coupled units, while LP had {short_stat(summary,'positive',100,1,context='active',group='LP')}% positive and {short_stat(summary,'negative',100,1,context='active',group='LP')}% negative. In that same sample, mean pupil-adjusted correlation was {short_stat(summary,'partial_r',1,3,context='active',group='LGd')} in LGd and {short_stat(summary,'partial_r',1,3,context='active',group='LP')} in LP. VAL/VM motor thalamus and VPM/VPL were not recorded; SC_MRN is the available movement-related comparison.'''

# Brief numerical interpretations use already computed summary tables.
def stat_from(df,metric,unit='',scale=1,digits=3,**keys):
 d=df[df.metric==metric]
 for k,v in keys.items():d=d[d[k]==v]
 r=d.iloc[0]
 return f"{fmt(r['mean'],r.lo,r.hi,scale,digits)}{unit}, n={int(r.n_sessions)} sessions and {int(r.n_mice)} mice"
context_finding='Active-minus-passive mean r was '+stat_from(cstats,'delta_r',group='LGd')+' for LGd and '+stat_from(cstats,'delta_r',group='LP')+' for LP. Both averages favor stronger positive speed coupling in passive replay; the regionwise CIs are exploratory and not adjusted across regions.'
gain_finding='Active-task LGd favored the additive over the multiplicative constraint, with additive-minus-multiplicative prediction MSE '+stat_from(gstats,'cv_add_minus_mult',' (spikes/s)²',digits=2,context='active',group='LGd')+'. Passive LP favored the multiplicative constraint, with MSE difference '+stat_from(gstats,'cv_add_minus_mult',' (spikes/s)²',digits=2,context='passive',group='LP')+'. Most other comparisons do not distinguish these constraints. This does not support one universal gain model across visual regions.'
contextrows=[]
for (context,g),d in primary[primary.context.isin(['passive','gray'])].groupby(['context','group']):
 row={'Context':context,'Region':g,'Sessions':len(d),'Mice':d.mouse.nunique(),'Units':int(d.n_units.sum())}
 for k,label,scale,dig in [('r','Mean r [CI]',1,3),('mi','MI [CI]',1,2),('positive','Positive % [CI]',100,1),('negative','Negative % [CI]',100,1)]:row[label]=ss(d,k,scale,dig)
 contextrows.append(row)
contexttable=pd.DataFrame(contextrows);contexttable.to_csv(dest/'report_passive_gray_table.csv',index=False)
lr=lat[(lat.event=='onset')&(lat.group=='LGd')].iloc[0]
timing_finding=f"Across {int(lr.n_sessions)} sessions from {int(lr.n_mice)} mice and {int(lr.n_events)} qualifying image-block onsets, LGd first crossed the 10% population-change threshold at {fmt(lr.threshold_latency_s,lr.lo,lr.hi)} s relative to the 5 cm/s crossing. The aligned wheel traces below show why a lead over this threshold should not be read as a lead over all movement."
# General confidence wording and limitations apply to every figure.
body=f'''<h1>Running speed and thalamic firing</h1><p class="subtitle">Visual Behavior Neuropixels · Experiment 3 · analysis completed 1 November 2026</p>
<section><h2>Answer</h2><p>{summarytext}</p><p>Square brackets throughout give 95% confidence intervals. Session means receive equal weight; bootstrap samples resample mice and retain their sessions. Region-specific unit and session counts appear below. The main neural analysis excludes all three thalamus-histology-flagged sessions across every region, preserving a common comparison sample.</p></section>
<section><h2>1. Running data, licking and engagement</h2><p>The observed median wheel sampling frequency is 59.95 Hz in every session. Speed is recorded in cm/s. Fractions use valid recorded seconds. Running is defined as ≥5 cm/s and stationary as &lt;1 cm/s; intermediate speeds remain in correlation analyses. The active running fraction is {bd('active','all','running_fraction','%',100)}, passive replay {bd('passive','all','running_fraction','%',100)}, and gray screen {bd('gray','all','running_fraction','%',100)}. These are session-average fractions, not a single pooled duration.</p>
{figs['running_behavior']}<p>During active-task seconds containing a lick, mean speed minus speed in non-lick seconds was {describe(ld,'difference',' cm/s',1,1)}. This comparison supports a running/licking association but does not establish its direction. The engaged-minus-disengaged running fraction was {describe(eng,'difference',' percentage points',100,1)}. Reward-derived engagement is partly determined by licking and task success, so this contrast is descriptive. Trial-level pre-change speed is tabulated separately by hit, miss, false alarm and correct rejection. Gray blocks 1 and 3 are duration-weighted within each session; the 10 s gray block is too short for neural coupling tests.</p>
<details><summary>Running sample audit, before clipping negative values</summary>{table(audit)}</details><details><summary>Pre-change speed by task outcome</summary>{table(trial_stats)}</details></section>
<section><h2>2. Unit-level speed coupling</h2><p>Firing in 1 s bins covaries with speed in both directions. Correlations use all retained speeds; the modulation index compares ≥5 cm/s with &lt;1 cm/s as (running rate − stationary rate)/(running rate + stationary rate). Positive values indicate higher firing during running. Fractions are first computed within each session, then averaged, so large recordings do not dominate. The table gives unique active-block QC units in each region.</p>{figs['main_summary']}{table(regiontable)}
{figs['speed_tuning']}<details><summary>Passive and gray-screen coupling, with effective sample sizes</summary>{table(contexttable)}</details><p>The tuning curves show average rates across observed speed ranges. The nonmonotonic curves explain why the sign of continuous-speed correlation can differ from the running/stationary modulation index, especially in SC_MRN. They do not isolate speed from visual stimulation, licking or task state. High-speed and stationary coverage differ across sessions; a session enters a tuning bin only when it contributes at least 10 valid seconds. A modulation index requires at least 20 s in both extreme states. Circular-shift significance uses 999 shifts with a minimum 30 s displacement, followed by Benjamini–Hochberg FDR within each session and block over the analyzed units. Positive and negative fractions share the same denominator of all tested QC units.</p></section>
<section><h2>3. Locomotion onsets and offsets</h2><p>Onsets are sustained crossings of ≥5 cm/s for at least 1 s after at least 2 s below 1 cm/s, allowing at most 3 s to accelerate between thresholds. Offsets reverse the states, with 2 s of running before at least 1 s below 1 cm/s and the same transition allowance. Events are at least 10 s apart and require valid speed across the entire ±4 s alignment. Only session/block combinations with at least five events contribute, so onset and offset estimates represent selected bouts rather than all running transitions.</p><p>{timing_finding}</p>{figs['onset_traces']}{figs['offset_traces']}
<p>The table reports the first 300 ms interval, between −2 and +2 s, whose absolute population change reaches 10% of mean firing. Its CI comes from resampling mice; it is conditional on bootstrap samples reaching that threshold. The bootstrap crossing fraction exposes unstable estimates. The pointwise-supported column additionally requires the pointwise CI to exclude zero for 300 ms. These are descriptive timing measures, not corrected latency tests. A negative time can reflect acceleration before the 5 cm/s crossing, anticipation, or another covarying event; it cannot establish a neural motor command.</p><details open><summary>Timing estimates across image blocks</summary>{table(latshow)}</details></section>
<section><h2>4. Running after pupil adjustment</h2><p>Pupil area is averaged in the same 1 s bins after removing likely blinks and non-finite values; bins require at least 30 valid eye samples. Raw and partial correlations are compared on exactly these same bins. Both speed and firing are linearly residualized against pupil area and an intercept. Absolute coupling retention is the within-session median |partial r| divided by median |raw r|, then averaged across sessions; it is not the fraction of neurons with a causal speed signal.</p>{figs['pupil_adjustment']}{table(pd.DataFrame(pupilrows))}<p>Residual coupling is evidence that a linear pupil-area covariate does not explain the full association. It does not separate running from all arousal processes, pupil lags, eye movements, licking or visual responses. Partial significance uses circular shifts of residual speed and a separate FDR correction.</p></section>
<section><h2>5. Gain of visual responses</h2><p>Natural-image response rates are measured from display-corrected start_time, 30–250 ms after onset, and baseline-subtracted using −200–0 ms. Non-change, non-omitted flashes are grouped by unit and image, with at least ten flashes in each speed state. The fitted relationship is response_running = a × response_stationary + b. An additive model fixes a=1, a multiplicative model fixes b=0, and the full model fits both. All fits and held-out-unit prediction errors are summarized across sessions.</p><p>{gain_finding}</p>{figs['visual_gain']}{table(gaintable)}<p>A positive additive-minus-multiplicative MSE favors the multiplicative constraint; a CI spanning zero does not distinguish the models. The full-versus-identity panel asks whether any fitted change predicts held-out units better than unchanged responses. These comparisons are descriptive: unequal state sampling, recent image history and noisy stationary estimates can bias gain slopes. A slope below one alone is insufficient evidence of multiplicative suppression. Baseline-subtracted responses may be negative.</p></section>
<section><h2>6. Active versus passive context</h2><p>The same units are compared between active change detection and passive image replay. The paired contrasts below quantify active-minus-passive effects; they are preferable to comparing two independent significance labels.</p><p>{context_finding}</p>{figs['context_difference']}<details><summary>Paired context summary with confidence intervals and sample sizes</summary>{table(cstats)}</details><p>The replay repeats the image sequence, but its fixed later position and retracted lick spout change several variables together. The speed distributions also differ, and correlation depends on speed variance. These comparisons therefore describe block differences without isolating engagement as the cause.</p></section>
<section><h2>Methods and checks</h2><p>All {len(sel)} selected sessions were extracted and loaded, from {nm} mice. The analysis used {nall:,} QC units across the nine requested groups; the common primary sample contains {nprimary:,} units from {len(good)} sessions and {nmg} mice. QC requires quality=good, amplitude_cutoff&lt;0.1, presence_ratio&gt;0.9 and isi_violations&lt;0.5. Anatomical groups follow the shared vbn_cache.py loader. One session is loaded at a time, with two numerical-library threads. The raw cache is read only.</p>
<p>Every stimulus block was inventoried from its name, start_time and end_time. Active is the task block; passive is restricted to Natural_Images replay, excluding Gabor mapping and full-field flashes. This is an analysis of forward wheel speed. Negative wheel values are clipped to zero, treating reverse wheel motion as zero forward speed; no positive-speed clipping is applied. Bins need at least 45 finite running samples per second. All supplied invalid intervals, if any, conservatively remove overlapping bins for all units. The cache contains {checks['invalid_intervals_total']} such intervals in these sessions. Spike rates use the same bin edges as speed. Neural gray-screen results use the longer gray block when the brief block is too short.</p>
<p>Correlation tests center each unit's rate and speed; empirical two-sided p=(1 + number of shifted |r|≥observed |r|)/1000. Shifts preserve the order of retained 1 s bins within each block, without crossing block boundaries. Removed bins compress gaps; this is a limitation of the null when missing data are extensive. Pupil tests shift residual speed within pupil-valid bins, so long blink gaps are also compressed. FDR q&lt;0.05 applies separately to each block/session and separately to raw versus partial tests; it is not a global experiment-wide correction. CIs use 2,000 bootstrap resamples of mice, retaining all sessions of each sampled mouse, with equal session weights. They describe the selected recordings and do not make pooled units independent replicates.</p>
<p>Reproduce on the droplet with <code>OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /root/allen/.venv/bin/python code/analyze.py --out raw_results</code>, then <code>/root/allen/.venv/bin/python code/transition_speed.py --out raw_results/transition_speed.csv</code>, then <code>/root/allen/.venv/bin/python code/report.py --raw raw_results --out deliverables</code>. The full analysis waits for pipeline.done and uses sessions_selected.csv. Fixed seeds are 731 for null tests and 903 for report bootstraps. CSV tables in results provide every figure's session-level or summary values; transition and tuning tables include their time/speed grids.</p>
<details><summary>Confirmed block inventory</summary>{table(pd.DataFrame(checks['blocks']))}</details>
<h3>Histology sensitivity</h3><p>{sensitivity_text} Primary neural analyses exclude sessions {', '.join(map(str,bad))} across all regions. Including them yields the following thalamic active-task estimates. These are nested samples; overlap of intervals is not a formal test of histology effects. The complete included-session summaries also give significant fractions.</p>{table(pd.DataFrame(senrows))}</section>
<section><h2>Limitations</h2><p>VAL/VM motor thalamus and VPM/VPL were not recorded. LGd, LP, MG, posterior thalamus and the heterogeneous other_thal group answer a sensory-thalamus question; SC_MRN provides a limited movement-related midbrain comparison. SC_MRN is absent from some sessions and often has few units. Sessions were selected for LGd/LP/VISp coverage, not movement effects. Running is wheel speed during head fixation, not free locomotion. Some mice run almost continuously, reducing stationary flash samples and clean transition counts. Confidence intervals can remain wide or conditional on detection.</p>
<p>Running, licking, reward, pupil, image identity and time covary. Pupil adjustment is linear and does not address their full joint structure. Circular shifts test time alignment against autocorrelated surrogates, but block nonstationarity can still matter. Onset traces are aligned to a threshold, and earlier neural changes are not causal evidence. Visual gain fits are vulnerable to errors in both axes and unequal trial history. Histogrammed 1 s speed coupling and 100 ms transition traces cannot resolve the tens-of-milliseconds sensory latencies described in the dataset paper; this experiment does not claim to replicate those latency benchmarks.</p></section>'''
css='''body{font:16px/1.55 system-ui,sans-serif;color:#242826;max-width:1200px;margin:35px auto;padding:0 24px}h1{font-size:32px}h2{font-size:24px;margin-top:38px}h3{font-size:19px}.subtitle,figcaption{color:#5b625e}figure{margin:28px 0}img{width:100%;height:auto}figcaption{font-size:14px;margin-top:8px}.data{border-collapse:collapse;width:100%;font-size:12px;display:block;overflow-x:auto}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}th{background:#f4f5f2}details{margin:20px 0}summary{cursor:pointer;font-weight:600}code{font-size:12px;overflow-wrap:anywhere}p{max-width:1050px}'''
(out/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Running speed and thalamic firing</title><style>'+css+'</style><body>'+body+'</body></html>')
print(json.dumps(checks,indent=2));print('REPORT_BYTES',(out/'report.html').stat().st_size)
