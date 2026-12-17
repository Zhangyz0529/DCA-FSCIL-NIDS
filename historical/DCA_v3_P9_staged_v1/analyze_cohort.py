"""Paired counterfactual and calibration-state analysis. Development metadata only.
C1 stores at most1024 independent-group representative base calibration features.
C2 reads permitted historical calibration scores offline; never strict C0.
"""
import json,hashlib,time
from functools import lru_cache
from pathlib import Path
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score
from common import alarm_ops,save_json
H=Path(__file__).resolve().parent
@lru_cache(maxsize=2)
def frame(data):
 f=pd.read_csv(Path(data)/'manifest.csv',usecols=['array_index','sample_id','label','partition','split_group_id'],dtype={'split_group_id':str});return f[f.partition=='validation'].set_index('array_index')
def group_ci(x,g,seed=9,binary=False):
 u,ix=np.unique(g,return_inverse=True);den=np.bincount(ix);num=np.bincount(ix,weights=x);rng=np.random.default_rng(seed);vals=[]
 for _ in range(200):
  z=rng.integers(len(u),size=len(u));vals.append(num[z].sum()/den[z].sum())
 lo,hi=np.quantile(vals,[.025,.975]);result=dict(group_bootstrap_low=float(lo),group_bootstrap_high=float(hi),independent_session_groups=len(u),bootstrap_repetitions=200)
 if binary:
  from scipy.stats import beta
  events=int((num>0).sum());ng=len(u);result.update(groups_with_any_FP=events,group_any_FP_rate=events/ng,group_any_FP_CP95_low=float(beta.ppf(.025,events,ng-events+1)) if events else 0.,group_any_FP_CP95_high=float(beta.ppf(.975,events+1,ng-events)) if events<ng else 1.,group_interval_scope='Independent/exchangeable group-any-FP event, NOT flow-weighted FPR; supplements possibly degenerate zero-FP cluster bootstrap')
 return result
def calmask(rows):return rows.split_group_id.map(lambda x:int(hashlib.sha256(str(x).encode()).hexdigest()[:8],16)%2==0).to_numpy()
def rank_threshold(x,alpha):
 n=len(x);k=int(np.ceil((n+1)*(1-alpha)))
 return float(np.sort(x)[k-1]) if 0<k<=n else float('inf')
def run(c,index):
 root=Path(c['output']);out=H/'analysis'/f'cohort{index:03d}';out.mkdir(exist_ok=False,parents=True);f=frame(c['data']);tags={k:c[k] for k in ['dataset','sequence','seed','variant','draw']};records=[];quant=[];fprs=[];security=[];gates=[];statecost=[]
 config=torch.load(c['base'],map_location='cpu')['config'];classes=c.get('class_order',config['classes']);basefile=root/'balanced_ridge/predictions_stage0.npz';b=np.load(basefile);base_rows=f.loc[b['array_index']];basecal=calmask(base_rows);by=b['true'];bs=b['scores'];base_alarm=bs[:,1]-bs[:,0];thresholds={str(t):float(np.quantile(base_alarm[(by==0)&basecal],1-t,method='higher')) for t in [.01,.001]};previous=None;previous_unweighted_G=None;reconstructed_balanced_G=None;D3approved=False;ref=None;ref_ids=None;reference_audit={'C0':'D0 and D1 scalar thresholds and model/statistical state only; no D3 recalibration features','C1':'<=1024 base-calibration group representative features; disjoint from checkpoint-selection groups; explicit relaxation','C2':'offline access to historical calibration scores; cannot be labelled C0','theory':'Bonferroni + finite-sample marginal rank requires independent/exchangeable group representatives, score-model independence from calibration, no adaptive calibration tuning. Flow-size weighting/distribution shift and adaptive reuse can invalidate population FPR claims; empirical flow FPR and group bootstrap reported, no unconditional guarantee.'}
 usedfile=Path(c['base']).parent/'base_validation_ids.csv';usedgroups=set()
 if usedfile.exists():
  used=pd.read_csv(usedfile);usedgroups=set(f.loc[used.array_index].split_group_id)
 else:reference_audit['C1_blocked']='missing checkpoint-selection ID manifest'
 if c['security']:
  candidate=base_rows[(by==0)&basecal];candidate=candidate[~candidate.split_group_id.isin(usedgroups)];candidate=candidate.sort_values('sample_id').drop_duplicates('split_group_id').head(1024);ref_ids=candidate.index.to_numpy();candidate.to_csv(out/'C1_REFERENCE_IDS.csv');reference_audit['C1_groups']=len(candidate);reference_audit['checkpoint_selection_groups_excluded']=len(usedgroups)
  if len(candidate) and usedfile.exists():
   cache=Path(c['cache'])/'validation';cacheids=np.load(cache/'array_index.npy');pos=np.searchsorted(cacheids,ref_ids);assert np.array_equal(cacheids[pos],ref_ids);parts=[np.asarray(np.load(cache/(k+'.npy'),mmap_mode='r')[pos],dtype=np.float64) for k in ['stat','seq']];z=np.concatenate(parts,axis=1);z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12);ref=np.column_stack([z,np.ones(len(z))]);np.save(out/'C1_RETAINED_REFERENCE_FEATURES.npy',ref)
 for stage in range(len(classes)-1):
  p=np.load(root/'balanced_ridge'/f'predictions_stage{stage}.npz');y=p['true'];s=p['scores'];ids=p['array_index'];rows=f.loc[ids];cal=calmask(rows);held=~cal;n=s.shape[1];normal=(y==0)&held
  if stage:
   arrays={}
   for short,long in [('S00','old_scores_no_new'),('S01','frozen_old_plus_new'),('S10','updated_old_scores_no_new'),('S11','full_updated')]:
    q=np.load(root/f'counterfactual_{long}_stage{stage}.npz');assert np.array_equal(q['array_index'],ids);arrays[short]=q['scores']
   old=(y<n-1);basecorrect=arrays['S00'].argmax(1)==y;errs={k:(v.argmax(1)!=y).astype(float) for k,v in arrays.items()};interaction=errs['S11']-errs['S10']-errs['S01']+errs['S00'];interci=group_ci(interaction[old],rows.split_group_id.to_numpy()[old]);oldref=arrays['S00']
   for condition,v in arrays.items():
    pred=v.argmax(1);correct_to_error=basecorrect&old&(pred!=y);drift=v[:,:n-1]-oldref
    records.append(dict(**tags,stage=stage,condition=condition,historical_macro_f1=f1_score(y[old],pred[old],labels=np.arange(n-1),average='macro',zero_division=0),historical_accuracy=float((pred[old]==y[old]).mean()),historical_correct_to_error_rate=float(correct_to_error.sum()/max(1,(basecorrect&old).sum())),new_candidate_selected_rate=float((pred[old]==n-1).mean()),old_score_mean_abs_drift=float(abs(drift[old]).mean()),benign_score_mean_abs_drift=float(abs(drift[normal,0]).mean()) if c['security'] else None,paired_error_interaction_mean=float(interaction[old].mean()),interaction_interpretation='paired descriptive non-additivity, not causal attribution',**interci))
  else:arrays={'S11':s}
  if c['security']:
   d1=np.load(root/f'alarms_D1_stage{stage}.npz');assert np.array_equal(d1['array_index'],ids);alarms={k:v[:,1:].max(1)-v[:,0] for k,v in arrays.items()};alarms['D0']=s[:,1:].max(1)-s[:,0];alarms['D1']=d1['alarm'];groups=rows.split_group_id.to_numpy();fixed_failure=False
   for name,alarm in alarms.items():
    vals=alarm[normal];qs=np.quantile(vals,[.9,.95,.99,.999]);quant.append(dict(**tags,stage=stage,condition=name,benign_count=len(vals),benign_session_groups=len(np.unique(groups[normal])),q90=qs[0],q95=qs[1],q99=qs[2],q999=qs[3]))
    ops,_=alarm_ops(y,s,alarm,cal,classes[:n],thresholds)
    for op in ops:
     per=op.pop('per_attack');security.append(dict(**tags,stage=stage,alarm=name,access='C0' if op['mode']=='fixed_base_calibration' else 'C2_OFFLINE',per_attack=json.dumps(per),**op))
     if op['mode']=='fixed_base_calibration':
      hit=(alarm>op['threshold']);ci=group_ci(hit[normal].astype(float),groups[normal],seed=stage+19,binary=True);fprs.append(dict(**tags,stage=stage,alarm=name,**{k:v for k,v in op.items() if k not in ['scope','F1_definition','calibration_access']},**ci))
      if name=='D0' and stage>0 and op['actual_fpr']>2*op['target_fpr']:fixed_failure=True
   # Prespecified evidence gate: frozen encoding + current score expansion loses fixed-FPR control.
   if stage>0 and fixed_failure and abs(arrays['S11'][:,0]-arrays['S00'][:,0]).max()>1e-8:D3approved=True
   gates.append(dict(stage=stage,gate_passed=D3approved,criterion='D0 fixed-threshold FPR >2x target and BENIGN score changed on paired population; does not use attack TPR to select mechanism'))
   if D3approved:
    state=torch.load(root/f'classifier_state_stage{stage}.pt',map_location='cpu');W=state['weights']['balanced_ridge'].numpy();margins=s[:,1:]-s[:,[0]];sources={'C2_OFFLINE':margins[(y==0)&cal]}
    if ref is not None:sources['C1']=ref@W[:,1:]-(ref@W[:,[0]])
    for access,reference in sources.items():
     for target in [.01,.001]:
      ts=np.array([rank_threshold(reference[:,j],target/(n-1)) for j in range(n-1)]);excess=margins-ts[None,:];alarm=excess.max(1);predatk=excess.argmax(1)+1;det=alarm>0;pred=np.where(det,predatk,0);per=[dict(name=classes[j],count=int(((y==j)&held).sum()),attack_tpr=float(det[(y==j)&held].mean())) for j in range(1,n)];novel=(y>=2)&held;ci=group_ci(det[normal].astype(float),groups[normal],binary=True);security.append(dict(**tags,stage=stage,alarm='D3',access=access,mode='finite_rank_per_class_union_budget',target_fpr=target,actual_fpr=float(det[normal].mean()),false_positives=int(det[normal].sum()),benign_count=int(normal.sum()),calibration_benign_count=len(reference),novel_count=int(novel.sum()),novel_micro_tpr=float(det[novel].mean()),novel_macro_tpr=float(np.mean([x['attack_tpr'] for x in per[1:]])),end_to_end_macro_f1=f1_score(y[held],pred[held],labels=np.arange(n),average='macro',zero_division=0),per_attack=json.dumps(per),infinite_class_thresholds=int(np.isinf(ts).sum()),**ci));save_json(out/f'D3_{access}_stage{stage}_alpha{target}.json',dict(thresholds=[None if np.isinf(x) else float(x) for x in ts],infinite_means_never_alarm=True,reference_samples=len(reference),alpha_per_class=target/(n-1),calibration_access=access))
      roc_ops,_=alarm_ops(y,np.column_stack([np.zeros(len(y)),excess]),alarm,cal,classes[:n])
      for op in roc_ops:
       if op['mode']=='strict_equal_FP_offline_ROC' and op['target_fpr']==target:
        per=op.pop('per_attack');security.append(dict(**tags,stage=stage,alarm='D3',access=access+'_SCORE_C2_ROC_DIAGNOSTIC',per_attack=json.dumps(per),**op))
  state=torch.load(root/f'classifier_state_stage{stage}.pt',map_location='cpu');ug,ub,counts=state['states']['ordinary_ridge']
  if 'balanced_G' in state:reconstructed_balanced_G=state['balanced_G'];bc=state['balanced_C']
  else:
   if stage==0:
    assert counts[0]==counts[1], 'Cannot reconstruct unequal-count base balanced Gram from summed unweighted Gram';reconstructed_balanced_G=ug/counts[0]
   else:reconstructed_balanced_G=reconstructed_balanced_G+(ug-previous_unweighted_G)/counts[-1]
   bc=ub/counts[None,:]
  previous_unweighted_G=ug.clone();gamma=max(.01*float(torch.trace(reconstructed_balanced_G))/len(ug),1e-8);rw=torch.linalg.solve(reconstructed_balanced_G+gamma*torch.eye(len(ug),dtype=torch.double),bc);delta_W=float(abs(rw-state['weights']['balanced_ridge']).max());torch.save(dict(G=reconstructed_balanced_G.clone(),C=bc,counts=counts,W=state['weights']['balanced_ridge'],gamma=gamma,source='persisted P9 balanced state or exact equal-base-count unweighted incremental moment differences; no raw history reads',recomputed_W_max_abs_error=delta_W),out/f'BALANCED_RESUMABLE_STATE_stage{stage}.pt');parts={k:sum(t.numel()*t.element_size() for t in v) for k,v in state['states'].items()};statecost.append(dict(**tags,stage=stage,sufficient_statistic_bytes=json.dumps(parts),balanced_W_bytes=state['weights']['balanced_ridge'].numel()*8,BR_Gram_and_C_bytes=(state['weights']['balanced_ridge'].shape[0]**2+state['weights']['balanced_ridge'].numel())*8,RP_bytes=state['random_projection'].numel()*8,D1_bytes=state['D1_weight'].numel()*8 if state.get('D1_weight') is not None else 0,C1_feature_bytes=ref.nbytes if ref is not None else 0,raw_history_bytes=0,encoder_checkpoint_bytes=Path(c['base']).stat().st_size))
 for name,data in [('competition',records),('quantiles',quant),('fpr',fprs),('security',security),('cost',statecost)]:
  if data:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
 save_json(out/'CALIBRATION_ACCESS_AUDIT.json',dict(**reference_audit,gates=gates,D3_executed=D3approved,final_test_access=False));save_json(out/'COMPLETE.json',dict(status='PASS',cohort=c))
