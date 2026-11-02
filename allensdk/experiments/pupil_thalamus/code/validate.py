"""Numerical checks and stimulus-clock sanity checks on the actual cache."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,'/root/allen')
from vbn_cache import load_session
P=Path(__file__).resolve().parents[1];R=P/'results'
rng=np.random.default_rng(3);n=200;u=5;k=8
z=np.column_stack([np.ones(n),rng.normal(size=n)]);y=rng.normal(size=(n,u));x=rng.normal(size=(n,k));m=(rng.uniform(size=(n,k))>.1).astype(float);xx=x*m
gram=np.einsum('nk,np,nq->kpq',m,z,z,optimize=True);inv=np.linalg.pinv(gram);zy=np.stack([(m*z[:,h,None]).T@y for h in range(z.shape[1])],axis=1);vy=m.T@(y*y)-np.einsum('kpu,kpq,kqu->ku',zy,inv,zy,optimize=True);zx=xx.T@z;cov=xx.T@y-np.einsum('kp,kpq,kqu->ku',zx,inv,zy,optimize=True);vx=(xx*xx).sum(0)-np.einsum('kp,kpq,kq->k',zx,inv,zx,optimize=True);bat=cov/np.sqrt(vx[:,None]*vy)
ref=[]
for i in range(k):
 ok=m[:,i].astype(bool);zz=z[ok];yy=y[ok]-zz@np.linalg.lstsq(zz,y[ok],rcond=None)[0];xxx=x[ok,i]-zz@np.linalg.lstsq(zz,x[ok,i],rcond=None)[0];ref.append((yy*xxx[:,None]).sum(0)/np.sqrt((yy*yy).sum(0)*(xxx*xxx).sum()))
err=float(np.max(abs(bat-np.array(ref))));assert err<1e-10
# First session: look for the first rising deflection, rather than peak latency.
sid=1043752325;s=load_session(sid);stim=s.stim[(s.stim.stimulus_block==0)&~s.stim.omitted.fillna(True)];on=stim.start_time.to_numpy();edges=np.arange(-.05,.151,.005);rows=[]
for g in ['LGd','LP','VISp']:
 ids=s.units.index[s.units.group==g];counts=np.zeros(len(edges)-1)
 for unit in ids:
  sp=s.spikes(unit)
  counts+=(np.searchsorted(sp,on[:,None]+edges[None,1:])-np.searchsorted(sp,on[:,None]+edges[None,:-1])).sum(0)
 rate=counts/(len(ids)*len(on)*.005);base=rate[edges[:-1]<0].mean();sd=rate[edges[:-1]<0].std();post=np.flatnonzero((edges[:-1]>=0)&(rate>base+3*sd));onset=float(edges[post[0]]+.0025) if len(post) else None
 for time,r in zip((edges[:-1]+edges[1:])/2,rate):rows.append(dict(session=sid,group=g,time_s=time,rate_hz=r,n_units=len(ids),n_flashes=len(on)))
 print(g,'first above baseline+3SD',onset,flush=True)
pd.DataFrame(rows).to_csv(R/'clock_sanity_psth.csv',index=False)
(R/'validation.json').write_text(json.dumps(dict(batched_partial_corr_max_abs_error=err,clock_session=sid,n_flashes=len(on),note='Threshold latency is a descriptive sanity check, not a robust inferential onset estimate.'),indent=2))
