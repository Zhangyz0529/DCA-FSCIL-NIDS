"""Compute missing gated-off D3-C2 rows as explicitly exploratory replay."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'DCA_v3_P9_staged_v1'))
from analyze_cohort import frame,calmask,rank_threshold
missing=pd.read_csv(ROOT/'PAPER_FIGURE_REVISION_v3/data/COMMON_COHORT_MISSING_RECORDS.csv'); missing=missing[missing.source.eq('actual operation')]
cs=json.loads((ROOT/'DCA_v3_P9_staged_v1/cohorts.json').read_text()); done=[]
for i,c in enumerate(cs[:120]):
 key=(missing.dataset==c['dataset'])&(missing.sequence==c['sequence'])&(missing.seed==c['seed'])&(missing.variant==c['variant'])&(missing.draw==c['draw']); sub=missing[key]
 if sub.empty:continue
 f=frame(c['data'])
 for stage,g in sub.groupby('stage'):
  p=np.load(Path(c['output'])/'balanced_ridge'/f'predictions_stage{stage}.npz');y=p['true'];s=p['scores']; r=f.loc[p['array_index']];cal=calmask(r);held=~cal;normal=(y==0)&held;novel=(y>=2)&held;n=s.shape[1];m=s[:,1:]-s[:,[0]];ref=m[(y==0)&cal]
  state=torch.load(Path(c['output'])/f'classifier_state_stage{stage}.pt',map_location='cpu',weights_only=False);w=state['weights']['balanced_ridge'].numpy();z=np.load(ROOT/'DCA_v3_P9_staged_v1/analysis'/f'cohort{i:03d}'/'C1_RETAINED_REFERENCE_FEATURES.npy');refs={'D3-C1':z@w[:,1:]-(z@w[:,[0]]),'D3-C2':ref}
  for _,record in g.iterrows():
   ref=refs[record.mode_key];alpha=record.target_fpr;t=np.array([rank_threshold(ref[:,j],alpha/(n-1)) for j in range(n-1)]);excess=m-t;det=excess.max(1)>0;pred=np.where(det,excess.argmax(1)+1,0);cm=np.bincount(y[held]*n+pred[held],minlength=n*n).reshape(n,n);den=cm.sum(0)+cm.sum(1);f1=np.divide(2*np.diag(cm),den,out=np.zeros(n,dtype=float),where=den>0).mean()
   done.append(dict(dataset=c['dataset'],sequence=c['sequence'],variant=c['variant'],seed=c['seed'],draw=c['draw'],stage=stage,target_fpr=alpha,mode_key=record.mode_key,no_alarm=bool(not det[held].any()),attack_alarms=int(det[(y>0)&held].sum()),actual_fpr=float(det[normal].mean()),false_positives=int(det[normal].sum()),benign_count=int(normal.sum()),novel_macro_tpr=float(np.mean([det[(y==j)&held].mean() for j in range(2,n)])),novel_micro_tpr=float(det[novel].mean()),gated_macro_f1=float(f1),infinite_thresholds=int(np.isinf(t).sum()),reference_count=len(ref),scope='Exploratory replay; original D3 gate bypassed; offline historic calibration; development data'))
 print(i,len(done),flush=True)
assert len(done)==len(missing)
pd.DataFrame(done).to_csv(OUT/'missing_96_actual_direct.csv',index=False)
