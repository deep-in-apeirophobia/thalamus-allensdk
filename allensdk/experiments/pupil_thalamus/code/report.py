import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import json,base64,io,html
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1];R=P/'results'
G=['LGd','LP','MG','post_thal','other_thal','VISp','VIS_higher','SC_MRN','hippocampus'];C=dict(zip(G,['#2a78d6','#eb6834','#e87ba4','#6250d6','#6250d6','#1baf7a','#eda100','#008300','#e34948']))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.15,'lines.linewidth':1.7,'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})
rng=np.random.default_rng(1101)
S=pd.read_csv(R/'sessions_selected.csv');flag=S.loc[S.thalamus_histology_flag,'ecephys_session_id'].tolist();A=pd.DataFrame([json.loads(p.read_text()) for p in R.glob('audit_*.json')]);clean=A[~A.session.isin(flag)];n=len(clean);nm=clean.mouse.nunique()
def read(prefix):return pd.concat([pd.read_csv(p) for p in R.glob(prefix+'_*.csv')],ignore_index=True)
U=read('coupling');L=read('lags');B=read('bursts');F=read('flashes');allU=U.copy();allL=L.copy();U=U[~U.session.isin(flag)];L=L[~L.session.isin(flag)];B=B[~B.session.isin(flag)];F=F[~F.session.isin(flag)]
from functools import lru_cache
@lru_cache(maxsize=None)
def cached_ci(values):
 a=np.asarray(values,float)
 if not len(a):return np.nan,np.nan,np.nan
 b=np.mean(rng.choice(a,(3000,len(a))),axis=1);return np.mean(a),*np.quantile(b,[.025,.975])
def ci(a):
 a=np.asarray(a,float);a=a[np.isfinite(a)];return cached_ci(tuple(sorted(a)))
def fmt(a,scale=1,digits=3):
 m,lo,hi=ci(a);return f'{m*scale:.{digits}f} [95% CI {lo*scale:.{digits}f}, {hi*scale:.{digits}f}]'
def aggregate(u):
 x=u.copy();x['positive']=(x.q<.05)&(x.r>0);x['negative']=(x.q<.05)&(x.r<0)
 return x.groupby(['session','group','context','mode','signal']).agg(median_r=('r','median'),positive=('positive','mean'),negative=('negative','mean'),n_units=('unit','size')).reset_index()
T=aggregate(U);TA=aggregate(allU);T.to_csv(R/'session_coupling_summary.csv',index=False);TA.to_csv(R/'session_coupling_including_flagged.csv',index=False)
PK=L[L.peak].copy();PK.to_csv(R/'session_peak_lags.csv',index=False)
summary=[]
for g in G:
 a=T[(T.group==g)&(T.context=='all')&(T['mode']=='raw')&(T.signal=='pupil')];b=PK[(PK.group==g)&(PK.context=='all')]
 row=dict(group=g,n_boundary_peak=int((abs(b.lag_s)==10).sum()),n_sessions=len(a),n_mice=S[S.ecephys_session_id.isin(a.session)].mouse_id.nunique(),n_units=a.n_units.sum())
 for name,v in [('median_r',a.median_r),('positive',a.positive),('negative',a.negative),('lag_s',b.lag_s)]:
  row[name],row[name+'_lo'],row[name+'_hi']=ci(v)
 summary.append(row)
SUM=pd.DataFrame(summary);SUM.to_csv(R/'region_summary.csv',index=False)
figs=[]
def save(fig,name,caption):
 fig.tight_layout();fig.savefig(R/(name+'.png'),dpi=135,bbox_inches='tight');plt.close(fig);figs.append((name,caption));return f'<figure><img src="data:image/png;base64,{base64.b64encode((R/(name+".png")).read_bytes()).decode()}"><figcaption>{caption}</figcaption></figure>'
def dots(ax,table,value,title,xlabel,groups=G):
 for j,g in enumerate(groups):
  a=table[table.group==g][value].to_numpy();m,lo,hi=ci(a);ax.scatter(a,np.full(len(a),j)+rng.uniform(-.10,.10,len(a)),s=9,color=C[g],alpha=.35);ax.errorbar(m,j,xerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt='o',color=C[g],capsize=3)
 ax.set(yticks=range(len(groups)),yticklabels=groups,xlabel=xlabel,title=title);ax.invert_yaxis();ax.axvline(0,color='#8a8984',lw=1)

fig,axs=plt.subplots(1,4,figsize=(15,5),sharey=True)
base=T[(T.context=='all')&(T['mode']=='raw')&(T.signal=='pupil')]
for ax,v,ti,xl in zip(axs[:3],['median_r','positive','negative'],['Population-wide coupling differs by region','Significantly positive units','Significantly negative units'],['Session median Pearson r','Fraction of units, FDR < 0.05','Fraction of units, FDR < 0.05']):dots(ax,base,v,ti,xl)
dots(axs[3],PK[PK.context=='all'],'lag_s','Timing is heterogeneous','Peak lag (s); positive = neural lead');axs[3].set_xlim(-11,11)
main=save(fig,'01_region_summary',f'Primary analysis excludes all three histology-flagged sessions for every region, giving paired comparisons. Dots are sessions; large markers and bars are equal-session means and bootstrap 95% CIs. Coupling uses active, long spontaneous and passive blocks; significance uses 199 circular shifts and BH FDR within each session, context, mode and signal. Peak lag maximizes absolute population correlation over ±10 s; a boundary peak is unresolved. Region-specific n appears in the table below.')
# example
E=pd.read_csv(R/'example.csv');valid=E[(E.block==0)&E.pupil.notna()];start=float(valid.iloc[len(valid)//3].time);e=E[(E.time>=start)&(E.time<start+180)]
fig,axs=plt.subplots(5,1,figsize=(12,8),sharex=True)
for ax,key,lab,col in zip(axs,['pupil','speed','LGd','LP','VISp'],['Pupil area (z)','Running (cm/s)','LGd (spikes/s/unit)','LP (spikes/s/unit)','VISp (spikes/s/unit)'],['#555555','#8a8984',C['LGd'],C['LP'],C['VISp']]):ax.plot(e.time-start,e[key],color=col);ax.set_ylabel(lab);ax.axvline(0,color='#8a8984',lw=.8)
axs[0].set_title('Pupil, movement and population firing fluctuate together in an example active block');axs[-1].set_xlabel('Time from example start (s)')
example=save(fig,'02_example',f'Example from session {int(A.sort_values("session").iloc[0].session)}. Each panel has its own scale; population rates are means across QC-passing units. Gaps remain after long tracking losses. This trace illustrates covariation, not causal influence.')
# distributions
fig,axs=plt.subplots(1,2,figsize=(13,6),sharey=True)
for ax,signal in zip(axs,['pupil','derivative']):
 data=[U[(U.group==g)&(U.context=='all')&(U['mode']=='raw')&(U.signal==signal)].r.to_numpy() for g in G];bp=ax.boxplot(data,vert=False,labels=G,showfliers=False,patch_artist=True)
 for p,g in zip(bp['boxes'],G):p.set_facecolor(C[g]);p.set_alpha(.6)
 ax.axvline(0,color='#8a8984');ax.set_xlabel('Unit Pearson r');ax.set_title('Pupil size' if signal=='pupil' else 'Pupil derivative');ax.invert_yaxis()
distribution=save(fig,'03_distributions','Boxes show pooled unit medians and quartiles; whiskers are 1.5 IQR. They describe unit heterogeneity and are not independent replicates. The session-based estimates and uncertainty in the main figure support inference. Derivative units are pupil z-score/s before correlation.')
# controls
fig,axs=plt.subplots(1,3,figsize=(15,6),sharey=True)
for ax,context in zip(axs,['active','spontaneous','passive']):
 for j,g in enumerate(G):
  for k,mode in enumerate(['raw','stationary','partial']):
   a=T[(T.group==g)&(T.context==context)&(T['mode']==mode)&(T.signal=='pupil')];m,lo,hi=ci(a.median_r);ax.errorbar(m,j+(k-1)*.19,xerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt=['o','s','^'][k],color=C[g],capsize=2,ms=4)
 ax.set(yticks=range(len(G)),yticklabels=G,xlabel='Mean session median Pearson r',title=context.capitalize());ax.axvline(0,color='#8a8984');ax.invert_yaxis()
from matplotlib.lines import Line2D
axs[0].legend([Line2D([],[],marker=m,color='gray',linestyle='') for m in ['o','s','^']],['Raw','Stationary <2 cm/s','Running-adjusted'],fontsize=8)
controls=save(fig,'04_controls','Equal-session means with bootstrap 95% CIs. Partial correlation removes intercept, running speed, speed squared and block indicators from both firing and pupil. Stationary analysis selects 1-s bins with mean speed <2 cm/s. The spontaneous analysis uses the approximately 5-minute block 3; the 10-s block 1 is too short for a slow-signal shift null. Tables retain n_bins and n_units for each context.')
# lags
fig,axs=plt.subplots(1,3,figsize=(15,4),sharey=True)
for ax,context in zip(axs,['active','spontaneous','passive']):
 for g in ['LGd','LP','VISp','VIS_higher']:
  a=L[(L.group==g)&(L.context==context)];tab=a.groupby('lag_s').r.agg(['mean','sem']);ax.plot(tab.index,tab['mean'],label=g,color=C[g]);ax.fill_between(tab.index,tab['mean']-tab['sem'],tab['mean']+tab['sem'],color=C[g],alpha=.12)
 ax.axvline(0,color='#8a8984');ax.axhline(0,color='#8a8984',lw=.6);ax.set(xlabel='Lag (s); positive = neural lead',title=context.capitalize())
axs[0].set_ylabel('Population Pearson r');axs[-1].legend(fontsize=8)
timing=save(fig,'05_timing','Curves average population correlations across sessions; shading is ±1 SEM. At positive lag, firing at time t is correlated with pupil at t+lag. Lag pairs stay in the same block and exclude tracking gaps and invalid bins. The peak CI summarizes variability of session peaks, not the precision of a single biological delay. A broad or endpoint maximum cannot establish a specific 1-s lead.')
# burst session means across units
BS=B.groupby(['session','group','context','factor','level']).fraction.mean().reset_index();BS.to_csv(R/'session_burst_summary.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,factor,levels in zip(axs,['size','phase'],[['small','middle','large'],['constriction','stable','dilation']]):
 for k,g in enumerate(['LGd','LP']):
  vals=[];los=[];his=[]
  for lev in levels:
   a=BS[(BS.group==g)&(BS.context=='all')&(BS.factor==factor)&(BS.level==lev)];m,lo,hi=ci(a.fraction);vals.append(100*m);los.append(100*(m-lo));his.append(100*(hi-m))
  ax.errorbar(np.arange(3)+(k-.5)*.05,vals,yerr=[los,his],fmt='o-',color=C[g],label=g,capsize=3)
 ax.set(xticks=range(3),xticklabels=levels,ylabel='Burst spikes (% of all spikes)',title=('Burst fraction falls with pupil size' if factor=='size' else 'Constriction favors burst spikes'));ax.legend()
burstfig=save(fig,'06_bursts','Per unit, burst fraction is the number of spikes in bursts divided by all spikes in eligible bins. Units are averaged within session; markers average sessions with bootstrap 95% CIs. A burst begins after ≥100 ms silence and contains ≥2 spikes separated by ≤4 ms. Size groups are session thirds. Dilation requires derivative >0.05 z/s; constriction requires <−0.05 z/s. Stable bins lie between these thresholds. All eligible blocks are combined here; block-specific results are in the CSV files.')
# flash
FS=F.drop_duplicates(['session','group']).copy();FS['cv_difference']=FS.mse_multiplicative-FS.mse_additive;FS.to_csv(R/'session_flash_models.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(15,4))
for g in ['LGd','LP','VISp','VIS_higher']:
 vals=[];lo=[];hi=[]
 for q in range(3):
  a=F[(F.group==g)&(F['quantile']==q)];m,l,h=ci(a.response_hz-a.baseline_hz);vals.append(m);lo.append(m-l);hi.append(h-m)
 axs[0].errorbar(range(3),vals,yerr=[lo,hi],fmt='o-',label=g,color=C[g],capsize=3)
axs[0].set(xticks=range(3),xticklabels=['Small','Middle','Large'],xlabel='Preflash pupil tertile',ylabel='Evoked minus baseline (spikes/s/unit)',title='Descriptive pupil split');axs[0].legend(fontsize=8)
dots(axs[1],FS,'pupil_slope','Image- and running-adjusted effect','Evoked-rate slope (spikes/s/unit per pupil z)',groups=['LGd','LP','VISp','VIS_higher'])
dots(axs[2],FS,'cv_difference','Gain models have similar predictive error','MSE multiplicative − additive (Hz²)',groups=['LGd','LP','VISp','VIS_higher'])
flashfig=save(fig,'07_flashes','Active natural-image flashes, excluding omissions. Response is 30–250 ms after display-corrected start_time; baseline is −220–0 ms. Pupil and speed are sampled 125 ms before onset. Left panel is descriptive and does not match running. Middle panel regresses baseline-subtracted response on image identity, pupil, speed and speed squared. Right panel compares five-fold prediction error for baseline-subtracted responses with 100-flash blocks assigned cyclically to folds. Additive gain uses a common pupil slope; multiplicative gain scales training-set image tuning by pupil. Negative MSE difference favors multiplicative gain. Dependence and temporal drift limit this exploratory comparison; it is not a definitive gain mechanism test.')
# Report texts computed from session replicates
get=lambda g,context='all',mode='raw',sig='pupil':T[(T.group==g)&(T.context==context)&(T['mode']==mode)&(T.signal==sig)]
def burstcontrast(g,factor,one,two):
 a=BS[(BS.group==g)&(BS.context=='all')&(BS.factor==factor)].pivot(index='session',columns='level',values='fraction');return (a[one]-a[two]).dropna()
paired=base.pivot(index='session',columns='group',values='median_r')
pairedtext=' '.join(f'{g} minus VISp: {fmt((paired[g]-paired["VISp"]).dropna())}, n={len((paired[g]-paired["VISp"]).dropna())} paired sessions.' for g in ['LGd','LP'])
summarytext=f'Pupil size tracked thalamic and cortical firing, but baseline-subtracted flash responses showed no clear pupil effect. Across {n} sessions from {nm} mice after histology exclusions, mean session-median correlations were LGd {fmt(get("LGd").median_r)}, LP {fmt(get("LP").median_r)} and VISp {fmt(get("VISp").median_r)}. Running-adjusted correlations were LGd {fmt(get("LGd",mode="partial").median_r)} and LP {fmt(get("LP",mode="partial").median_r)}. LP population activity preceded pupil by {fmt(PK[(PK.group=="LP")&(PK.context=="all")].lag_s,1,2)} s, based on session peak lags. LGd burst fraction during constriction minus dilation was {fmt(burstcontrast("LGd","phase","constriction","dilation"),100,2)} percentage points; LP was {fmt(burstcontrast("LP","phase","constriction","dilation"),100,2)}. These associations do not identify a causal thalamus-to-pupil pathway.'
# Derivative significance and within-mouse sensitivity retain session replication counts.
derivrows=[]
for g in G:
 a=get(g,sig='derivative')
 derivrows.append(dict(group=g,n_sessions=len(a),n_units=int(a.n_units.sum()),median_r=fmt(a.median_r),positive_fraction=fmt(a.positive),negative_fraction=fmt(a.negative)))
DS=pd.DataFrame(derivrows);DS.to_csv(R/'derivative_summary.csv',index=False)
mousebase=base.merge(S[['ecephys_session_id','mouse_id']],left_on='session',right_on='ecephys_session_id').groupby(['mouse_id','group']).median_r.mean().reset_index()
MS=pd.DataFrame([dict(group=g,n_mice=len(mousebase[mousebase.group==g]),mean_mouse_correlation=fmt(mousebase[mousebase.group==g].median_r)) for g in G]);MS.to_csv(R/'mouse_sensitivity.csv',index=False)
# table all core n/CI
show=SUM[['group','n_sessions','n_mice','n_units']].copy()
for key in ['median_r','positive','negative','lag_s']:show[key]=SUM.apply(lambda x:f'{x[key]:.3f} [{x[key+"_lo"]:.3f}, {x[key+"_hi"]:.3f}]',axis=1)
show=show.rename(columns={'median_r':'Median r, mean [95% CI]','positive':'Positive fraction [95% CI]','negative':'Negative fraction [95% CI]','lag_s':'Peak lag s [95% CI]'})
# sensitivity table
sensitivity=[]
for g in G:
 a=TA[(TA.group==g)&(TA.context=='all')&(TA['mode']=='raw')&(TA.signal=='pupil')];b=get(g);sensitivity.append(dict(group=g,clean=fmt(b.median_r),including_flagged=fmt(a.median_r),n_clean=len(b),n_all=len(a)))
SD=pd.DataFrame(sensitivity);SD.to_csv(R/'histology_sensitivity.csv',index=False)
# additional numerical text
lagtext=' '.join(f'{g}: {fmt(PK[(PK.group==g)&(PK.context=="all")].lag_s,1,2)} s, n={len(PK[(PK.group==g)&(PK.context=="all")])} sessions.' for g in ['LGd','LP','VISp','VIS_higher'])
ctrtext=' '.join(f'{g} stationary correlation: {fmt(get(g,mode="stationary").median_r)}, n={len(get(g,mode="stationary"))} sessions.' for g in ['LGd','LP','VISp'])
bursttext=' '.join(f'{g} large-minus-small pupil burst fraction: {fmt(burstcontrast(g,"size","large","small"),100,2)} percentage points, n={len(burstcontrast(g,"size","large","small"))} sessions.' for g in ['LGd','LP'])
slopetext=' '.join(f'{g} pupil slope: {fmt(FS[FS.group==g].pupil_slope,1,2)} spikes/s/unit per pupil z, n={len(FS[FS.group==g])} sessions.' for g in ['LGd','LP','VISp','VIS_higher'])
slopepaired=FS.pivot(index='session',columns='group',values='pupil_slope')
slopecomparison=' '.join(f'{g} minus VISp adjusted slope: {fmt((slopepaired[g]-slopepaired["VISp"]).dropna(),1,2)}, n={len((slopepaired[g]-slopepaired["VISp"]).dropna())} paired sessions.' for g in ['LGd','LP'])
flashtext=' '.join(f'{g} multiplicative-minus-additive MSE: {fmt(FS[FS.group==g].cv_difference,1,3)} Hz², n={len(FS[FS.group==g])} sessions.' for g in ['LGd','LP','VISp','VIS_higher'])
coverage=' '.join(f'{k}: {fmt(A[k],100,1)}%, n={len(A)} sessions.' for k in ['raw_rejected','coverage'])
body=f'''<h1>Pupil dynamics and thalamic activity</h1><p class="lead">{summarytext}</p>
<h2>1. Pupil preprocessing and example activity</h2><p>{coverage} Pupil area is an image-derived area, not a calibrated diameter. Session z-scoring makes fluctuations comparable but removes between-session absolute size.</p>{example}
<h2>2. Which regions track pupil?</h2><p>The main summary places thalamic nuclei alongside visual cortex and other recorded regions. A positive correlation means higher firing with a larger pupil; derivative coupling instead measures alignment with dilation or constriction. Unit distributions include both positive and negative relationships. Inferential estimates average sessions equally, rather than treating every unit as an independent animal. Paired regional differences support stronger pupil coupling in visual thalamus than VISp: {pairedtext}</p>{main}{show.to_html(index=False,border=0)}{distribution}<p>Derivative coupling, with equal-session means and 95% CIs, is summarized separately below. A positive derivative correlation indicates greater firing during dilation.</p>{DS.to_html(index=False,border=0)}
<h2>3. Timing relative to pupil</h2><p>{lagtext} The ±10-s search uses 1-s bins and the strongest absolute correlation. Sign-changing correlations and slow drift make peak timing ambiguous. A positive lag alone does not imply that the region causes pupil dilation.</p>{timing}
<h2>4. Running and stimulus context</h2><p>{ctrtext} Stationary selection and running regression reduce locomotor confounding but cannot separate pupil from every facial or behavioral state. Active and passive blocks share image sequences but differ in engagement and occur at different times; differences are not a randomized task effect. Block-specific correlations remove gross between-block mixing, while the flash model below additionally controls image identity.</p>{controls}
<h2>5. Thalamic burst and tonic firing</h2><p>{bursttext} The phase comparison tests whether burst-spike fraction is higher during constriction, while nonburst spikes are the operational tonic complement. <a href="https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002614">Crombie et al., 2024</a> found opposing pupil-phase preferences of tonic spikes and bursts in their own mouse dLGN recordings. This analysis is a simpler, single-filter-timescale test in a separate dataset, rather than a reproduction of their multiscale method. Falling spike amplitude within a burst can cause missed or misassigned later spikes, biasing the detected burst fraction.</p>{burstfig}
<h2>6. Relation to visual cortex and flash gain</h2><p>{slopetext} {slopecomparison} {flashtext} All four adjusted evoked-response slope CIs include zero, so the data do not establish different pupil scaling of flash-evoked responses in LGd, LP and cortex. No region has a clear mean predictive advantage for multiplicative gain at the session level. The pupil-tertile response plot is descriptive; the adjusted regression addresses image and running differences. Gain-model comparisons ask whether pupil adds a common offset or scales the image-dependent response. They do not isolate feedforward thalamocortical transmission or prove a synaptic mechanism.</p>{flashfig}
<h2>Histology sensitivity</h2><p>The same three flagged sessions are excluded from all primary region estimates to keep comparisons paired. The table shows the effect of restoring them; this is a sensitivity check, not validation of uncertain anatomical labels. Including all 16 sessions from 15 mice leaves the main pattern unchanged: LGd and LP mean session-median r retain their positive sign and remain close to their primary estimates; CIs are shown below.</p>{SD.to_html(index=False,border=0)}<p>One mouse contributes two of the 16 sessions. As a sensitivity check, correlations were first averaged within mouse and then bootstrapped across mice.</p>{MS.to_html(index=False,border=0)}
<h2>Methods</h2><p>All {len(A)} extracted sessions were analyzed sequentially using the supplied compact-cache loader and QC: good quality, amplitude_cutoff &lt;0.1, presence_ratio &gt;0.9 and isi_violations &lt;0.5. Primary results use {n} sessions and {nm} mice; region-specific units and n are in the summary table. Histology-flagged session IDs: {flag}. Every session's block names, times, mouse and coverage are recorded in audit JSON files and sessions_selected.csv.</p>
<p>Preprocessing drops likely_blink frames, missing/nonpositive area and deviations beyond six robust SD from the median. Interpolation bridges gaps no longer than 0.5 s on a 30-Hz grid. A third-order zero-phase Butterworth filter with 1-Hz cutoff is applied only within usable runs longer than 3 s, followed by session z-scoring and a numerical derivative. One-second bin means require at least 70% valid pupil samples. Spikes are counted in 1-s bins. Invalid recording intervals, where available, are conservatively excluded for every unit. Population rates average QC-passing units without variance normalization. A descriptive clock check in session 1043752325 found the first LGd PSTH bin above preflash mean plus three baseline SD at 37.5 ms after start_time, consistent with the expected 30–40 ms latency. The checked PSTH and numerical batch-correlation validation are saved in results/.</p>
<p>Each two-sided unit test uses 199 random circular shifts of the full pupil and derivative trace separately within each eligible block, with at least 30 s circular separation. Tracking gaps shift with the signal. P-values are (exceedances+1)/200; BH correction is across all included units separately for each session, context, mode and signal. The minimum attainable p is 0.005, so small significant fractions are hard to resolve. Observed and shifted correlations use exactly the same available rows in every permutation, with nuisance coefficients refitted on those rows. A circular-shift null preserves within-block autocorrelation except the circular join; it assumes sufficient within-block stationarity. Long temporal drift can still confound it. Stationary selection uses bin-mean speed, not every instantaneous sample. All reported 95% CIs are percentile bootstrap intervals from 3,000 resamples of sessions, with fixed random seed. They describe sampled-session variability; the separate mouse-averaged sensitivity table accounts for the one repeated mouse.</p>
<h2>Limitations</h2><p>This is an observational analysis. Pupil reflects multiple processes, and running adjustment does not remove licking, facial movement, reward, stimulus history or slow recording drift. The 1-s spike bins and 1-Hz pupil filter limit temporal resolution. Zero-phase filtering uses samples on both sides of each time point, so nominally preflash pupil estimates can include a small postflash contribution. Peak lag is selected over many lags and can be unstable; its CI does not correct peak selection. The 5-minute spontaneous block provides fewer independent slow fluctuations than active and passive blocks. Burst fractions depend on sorting completeness and the operational ISI rule; the pooled phase comparison does not match running or size. Subtracting the preflash baseline adds measurement noise and does not remove all stimulus history. Cross-validation has no purge gap between neighboring folds. Motor thalamus VAL/VM and somatosensory VPM/VPL were not represented in these selected sessions; SC_MRN is the available movement-related comparison. Results do not cover the whole thalamus.</p>
<p>Reproduction: run code/analyze.py in the documented droplet environment, copy /data/vbn/sessions_selected.csv into results/, then run code/report.py. The analysis reads only /data/vbn and writes only the experiment working folder. All figure PNGs and numerical CSV/JSON files are in results/.</p>'''
htmltext='<!doctype html><html lang="en"><meta charset="utf-8"><title>Pupil and thalamus</title><style>body{font:16px/1.55 system-ui,sans-serif;color:#242a30;max-width:1250px;margin:35px auto;padding:0 22px;background:#fafbf9}h1{font-size:30px}h2{margin-top:38px;font-size:23px}p{max-width:1100px}.lead{font-size:18px}figure{margin:25px 0}img{width:100%;height:auto}figcaption{font-size:13px;color:#525b61}table{font-size:12px;border-collapse:collapse;width:100%}td,th{text-align:left;border-bottom:1px solid #d8dcdd;padding:7px}a{color:#195c9a}</style><body>'+body+'</body></html>'
(P/'report.html').write_text(htmltext);(R/'figure_manifest.json').write_text(json.dumps(figs,indent=2));print(summarytext);print('Report bytes',len(htmltext.encode()))
# Compact inline view of the main summary; the complete report remains self-contained.
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 440" role="img" aria-label="Regional pupil coupling, confidence intervals, significant fractions and timing">']
svg.append('<style>text{font:12px system-ui;fill:var(--foreground,#242a30)}.muted{fill:var(--muted-foreground,#687078)}</style>')
xpos=lambda v:105+(v+.4)/.9*260
for tick in [-.4,-.2,0,.2,.4]:
 x=xpos(tick);svg.append(f'<line x1="{x}" y1="36" x2="{x}" y2="385" stroke="#8a8984" opacity="{.65 if tick==0 else .15}"/><text x="{x}" y="407" text-anchor="middle">{tick:.1f}</text>')
for x,txt in [(8,'Region'),(235,'Correlation [95% CI]'),(415,'Positive'),(490,'Negative'),(602,'Peak lag [95% CI], s')]:svg.append(f'<text x="{x}" y="20" text-anchor="{"start" if x==8 else "middle"}">{txt}</text>')
for j,(_,row) in enumerate(SUM.iterrows()):
 y=57+j*38;g=row['group'];lo=xpos(row.median_r_lo);hi=xpos(row.median_r_hi);xx=xpos(row.median_r)
 svg.append(f'<text x="8" y="{y+4}">{g}</text><line x1="{lo}" x2="{hi}" y1="{y}" y2="{y}" stroke="{C[g]}" stroke-width="3"/><circle cx="{xx}" cy="{y}" r="4" fill="{C[g]}"/><text x="415" y="{y+4}" text-anchor="middle">{100*row.positive:.1f}%</text><text x="490" y="{y+4}" text-anchor="middle">{100*row.negative:.1f}%</text><text x="602" y="{y+4}" text-anchor="middle">{row.lag_s:.2f} [{row.lag_s_lo:.2f}, {row.lag_s_hi:.2f}]</text>')
svg.append('<text x="235" y="432" text-anchor="middle">Mean session-median Pearson r</text></svg>')
mini='<!doctype html><html><meta charset="utf-8"><style>body{font-family:var(--font-sans,system-ui);color:var(--foreground,#242a30);margin:0}svg{width:100%;height:auto}p{font-size:13px;line-height:1.5} .plot{min-width:620px}.wrap{overflow-x:auto}</style><body><div class="wrap"><div class="plot">'+''.join(svg)+'</div></div><p>13 sessions, 12 mice; three histology-flagged sessions excluded. FDR-significant unit fractions use circular-shift tests. Positive lag means neural activity precedes pupil. Sparse regions have fewer sessions, as detailed in the report. Correlation does not establish causation.</p></body></html>'
(R/'summary.html').write_text(mini)
