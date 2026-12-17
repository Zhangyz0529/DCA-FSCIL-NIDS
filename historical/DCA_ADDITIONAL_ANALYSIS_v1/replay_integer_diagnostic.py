"""Reproduce missing D3 integer FP diagnostics under bypassed gate."""
import os,sys,json
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import pandas as pd,numpy as np,torch
ROOT=Path(__file__).resolve().parent.parent;P=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'DCA_v3_P9_staged_v1'));sys.path.insert(0,str(ROOT/'DCA_v3_P9_staged_v1/acceptance'))
from analyze_cohort import frame,calmask,rank_threshold
from safety_review import roc_integer
miss=pd.read_csv(ROOT/'PAPER_FIGURE_REVISION_v3/data/COMMON_COHORT_MISSING_RECORDS.csv');miss=miss[miss.source.eq('offline integer FP')];cs=json.loads((ROOT/'DCA_v3_P9_staged_v1/cohorts.json').read_text());results=[]
for i,c in enumerate(cs[:120]):
 sub=miss[(miss.dataset==c['dataset'])&(miss.sequence==c['sequence'])&(miss.seed==c['seed'])&(miss.variant==c['variant'])&(miss.draw==c['draw'])]
 if sub.empty:continue
 f=frame(c['data']);stage=3;root=Path(c['output']);p=np.load(root/'balanced_ridge'/f'predictions_stage{stage}.npz');y=p['true'];s=p['scores'];rr=f.loc[p['array_index']];cal=calmask(rr);held=~cal;normal=(y==0)&held;m=s[:,1:]-s[:,[0]];n=s.shape[1];W=torch.load(root/f'classifier_state_stage{stage}.pt',map_location='cpu',weights_only=False)['weights']['balanced_ridge'].numpy();z=np.load(ROOT/'DCA_v3_P9_staged_v1/analysis'/f'cohort{i:03d}'/'C1_RETAINED_REFERENCE_FEATURES.npy');refs={'D3-C1':z@W[:,1:]-(z@W[:,[0]]),'D3-C2':m[(y==0)&cal]}
 for _,r in sub.iterrows():
  t=np.array([rank_threshold(refs[r.mode_key][:,j],r.target_fpr/(n-1)) for j in range(n-1)]);exc=m-t;alarm=exc.max(1);attack=exc.argmax(1)+1;out=roc_integer(y,s,alarm,normal,held,rr.sample_id.to_numpy(),rr.split_group_id.to_numpy(),r.target_fpr,attack);results.append(dict(dataset=c['dataset'],sequence=c['sequence'],variant=c['variant'],seed=c['seed'],draw=c['draw'],stage=stage,mode_key=r.mode_key,scope='Exploratory original D3 gate bypassed; offline evaluation labels used, never deployable',**out))
 print('cohort',i,'completed rows',len(results),flush=True)
assert len(results)==20
pd.DataFrame(results).to_csv(P/'missing_20_integer_FP_diagnostic.csv',index=False)
