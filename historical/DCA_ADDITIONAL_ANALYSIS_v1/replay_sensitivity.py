"""Exploratory replay on P9 development data; no independent test access."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys, json, time, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'DCA_v3_P9_staged_v1'))
from analyze_cohort import frame,calmask,rank_threshold
OUT=Path(__file__).resolve().parent/'replay'
SIZES=[128,256,512,1024,2048,4096,5120,8192,16384]

def run(i,c):
 start=time.perf_counter(); root=Path(c['output']); out=OUT/f'cohort{i:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists(): return
 f=frame(c['data']); b=np.load(root/'balanced_ridge/predictions_stage0.npz'); rows=f.loc[b['array_index']]; basecal=calmask(rows)
 usedfile=Path(c['base']).parent/'base_validation_ids.csv'
 if not usedfile.exists(): raise ValueError('Missing checkpoint selection IDs')
 used=pd.read_csv(usedfile); usedgroups=set(f.loc[used.array_index].split_group_id)
 candidate=rows[(b['true']==0)&basecal]; candidate=candidate[~candidate.split_group_id.isin(usedgroups)].sort_values('sample_id').drop_duplicates('split_group_id')
 candidate.iloc[:max(SIZES)].to_csv(out/'reference_ids.csv')
 old=ROOT/'DCA_v3_P9_staged_v1/analysis'/f'cohort{i:03d}'/'C1_REFERENCE_IDS.csv'
 if old.exists():
  oldids=pd.read_csv(old)['array_index'].to_numpy(); assert np.array_equal(oldids,candidate.index.to_numpy()[:len(oldids)])
 cache=Path(c['cache'])/'validation'; cacheids=np.load(cache/'array_index.npy',mmap_mode='r'); ids=candidate.index.to_numpy()[:max(SIZES)]; pos=np.searchsorted(cacheids,ids); assert np.array_equal(cacheids[pos],ids)
 z=np.concatenate([np.asarray(np.load(cache/f'{k}.npy',mmap_mode='r')[pos],dtype=np.float64) for k in ['stat','seq']],axis=1); z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12); z=np.column_stack([z,np.ones(len(z))])
 cfg=torch.load(c['base'],map_location='cpu',weights_only=False)['config']; classes=c.get('class_order',cfg['classes']); results=[]; times=[]
 for stage in range(1,len(classes)-1):
  p=np.load(root/'balanced_ridge'/f'predictions_stage{stage}.npz'); y=p['true']; s=p['scores']; rr=f.loc[p['array_index']]; cal=calmask(rr); held=~cal; normal=(y==0)&held; novel=(y>=2)&held; n=s.shape[1]; margins=s[:,1:]-s[:,[0]]
  state=torch.load(root/f'classifier_state_stage{stage}.pt',map_location='cpu',weights_only=False); W=state['weights']['balanced_ridge'].numpy(); tm=time.perf_counter(); scores=z@W[:,1:]-(z@W[:,[0]]); times.append(dict(stage=stage,operation='reference_projection',seconds=time.perf_counter()-tm,reference_count=len(z)))
  for size in SIZES:
   if len(z)<size: continue
   for target in [.001,.01]:
    for alarm in ['D0','D3']:
     tm=time.perf_counter(); ref=scores[:size]; t=np.array([rank_threshold(ref.max(axis=1),target)]) if alarm=='D0' else np.array([rank_threshold(ref[:,j],target/(n-1)) for j in range(n-1)]); elapsed=time.perf_counter()-tm
     excess=margins-t; det=excess.max(axis=1)>0; pred=np.where(det,excess.argmax(axis=1)+1,0); per=[float(det[(y==j)&held].mean()) for j in range(2,n)]
     cm=np.bincount(y[held]*n+pred[held],minlength=n*n).reshape(n,n); denom=cm.sum(axis=0)+cm.sum(axis=1); f1=np.divide(2*np.diag(cm),denom,out=np.zeros(n,dtype=float),where=denom>0).mean()
     results.append(dict(dataset=c['dataset'],sequence=c['sequence'],variant=c['variant'],seed=c['seed'],draw=c['draw'],stage=stage,size=size,available_groups=len(candidate),alarm=alarm,target_fpr=target,false_positives=int(det[normal].sum()),benign_count=int(normal.sum()),actual_fpr=float(det[normal].mean()),novel_macro_tpr=float(np.mean(per)),novel_micro_tpr=float(det[novel].mean()),gated_macro_f1=float(f1),finite_thresholds=int(np.isfinite(t).sum()),threshold_count=len(t),reference_bytes=int(size*z.shape[1]*z.dtype.itemsize),recalibration_seconds=elapsed,reference_order='P9 sorted sample_id nested prefix',scope='exploratory development, D3 gate bypassed'))
 pd.DataFrame(results).to_csv(out/'results.csv',index=False);pd.DataFrame(times).to_csv(out/'timings.csv',index=False)
 (out/'complete.json').write_text(json.dumps(dict(cohort=i,available_groups=len(candidate),elapsed_seconds=time.perf_counter()-start,rows=len(results),no_independent_test=True),indent=2))
 print(i,c['dataset'],'groups',len(candidate),'rows',len(results),'seconds',round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--indices',default='0');a=ap.parse_args();cs=json.loads((ROOT/'DCA_v3_P9_staged_v1/cohorts.json').read_text())
 for i in map(int,a.indices.split(',')): run(i,cs[i])
