#!/usr/bin/env python3
"""Recover wheel traces for exactly the transition detector used in analyze.py.
Reads only small behavioral cache files, never spike arrays.
"""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from analyze import avg,exclude_invalid,events
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
rows=[];audit=[]
for sid in pd.read_csv('/data/vbn/sessions_selected.csv').ecephys_session_id:
 d=Path('/data/vbn/compact')/str(sid);r=pd.read_parquet(d/'running_speed.parquet');st=pd.read_parquet(d/'stimulus_presentations.parquet')
 invalid=pd.read_parquet(d/'invalid_times.parquet') if (d/'invalid_times.parquet').exists() else None
 s=SimpleNamespace(invalid_times=invalid)
 v=r.speed.to_numpy();dt=np.diff(r.timestamps)
 audit.append(dict(session=sid,samples=len(r),hz=1/np.median(dt),negative_fraction=np.mean(v<0),below_minus5_fraction=np.mean(v< -5),min_speed=np.nanmin(v),max_speed=np.nanmax(v),nonfinite_fraction=np.mean(~np.isfinite(v))))
 import json
 mouse=str(json.loads((d/'meta.json').read_text())['metadata']['mouse_id'])
 for block,dd in st.groupby('stimulus_block'):
  names=';'.join(dd.stimulus_name.astype(str).unique());context='active' if dd.active.eq(True).any() else ('passive' if 'natural' in names.lower() else 'other')
  if context=='other':continue
  lo=float(dd.start_time.min());hi=float(dd.end_time.max());ee=np.arange(np.ceil(lo*10)/10,np.floor(hi*10)/10+.001,.1)
  xx,nn=avg(r.timestamps.to_numpy(),np.maximum(r.speed.to_numpy(),0),ee);xx[(nn<4)|~exclude_invalid(s,ee)]=np.nan
  for kind in ['onset','offset']:
   ev=events(xx,ee,kind);ev=np.array([t for t in ev if np.isfinite(xx[max(0,int(np.searchsorted(ee,t)-40)):int(np.searchsorted(ee,t)+40)]).all()])
   if len(ev)<5:continue
   mat=np.array([xx[np.searchsorted(ee,t)-40:np.searchsorted(ee,t)+40] for t in ev]);v=mat.mean(axis=0)
   for tt,val in zip(np.arange(-3.95,4,.1),v):rows.append(dict(session=sid,mouse=mouse,context=context,event=kind,time=round(tt,2),speed=val,n_events=len(ev)))
pd.DataFrame(rows).to_csv(a.out,index=False)

pd.DataFrame(audit).to_csv(a.out.parent/'running_sample_audit.csv',index=False)
