"""Audit calibration scope/rank thresholds; deterministic integer-FP offline ROC.
No threshold or model is selected from final independent test data. ISCX excluded.
"""
from common_acceptance import *
from functools import lru_cache
from sklearn.metrics import f1_score
import torch

def calmask(f):return f.split_group_id.map(lambda x:int(hashlib.sha256(str(x).encode()).hexdigest()[:8],16)%2==0).to_numpy()
@lru_cache(maxsize=2)
def meta(data):return metadata({'data':data})
def rank_threshold(x,alpha):
 k=int(np.ceil((len(x)+1)*(1-alpha)));return float(np.sort(x)[k-1]) if 0<k<=len(x) else float('inf')
def roc_integer(y,scores,alarm,normal,held,ids,groups,target,attack_pred):
 budget=int(np.floor(target*normal.sum()));t=float(np.sort(alarm[normal])[-budget-1]);hit=alarm>t;need=budget-int(hit[normal].sum());tie_count=int(((alarm==t)&normal).sum());hashcut=None
 if need:
  hashes=np.array([int(hashlib.sha256(str(v).encode()).hexdigest()[:16],16) for v in ids],dtype=np.uint64);hashcut=np.sort(hashes[(alarm==t)&normal])[need-1];hit|=(alarm==t)&(hashes<=hashcut)
 assert int(hit[normal].sum())==budget,'Hash cutoff collision or bad FP budget'
 pred=np.where(hit,attack_pred,0);n=scores.shape[1];novel=(y>=2)&held;per=[dict(class_id=j,count=int(((y==j)&held).sum()),TPR=float(hit[(y==j)&held].mean())) for j in range(1,n)]
 return dict(mode='deterministic_integer_FP_offline_ROC',target_fpr=target,integer_FP_budget=budget,actual_FP=int(hit[normal].sum()),actual_FPR=float(hit[normal].mean()),normal_count=int(normal.sum()),normal_session_groups=len(np.unique(groups[normal])),novel_micro_TPR=float(hit[novel].mean()) if novel.any() else None,novel_macro_TPR=float(np.mean([r['TPR'] for r in per[1:]])) if len(per)>1 else None,end_to_end_macro_F1=f1_score(y[held],pred[held],labels=np.arange(n),average='macro',zero_division=0),per_attack=json.dumps(per),threshold=t,tied_normal_count=tie_count,tied_normal_selected=need,tie_priority='fixed SHA256(sample_id) first64bits; no class labels in tie priority',constant_alarm=bool(np.all(alarm==alarm[0])),interpretation='OFFLINE known-normal threshold diagnostic; not deployable calibration and not an independent FPR estimate')
def run_one(c,index):
 out=A/'safety_cohorts'/f'{index:03d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 root=Path(c['output']);audit=A.parent/'analysis'/f'cohort{index:03d}';f=meta(c['data']);sel=Path(c['base']).parent/'base_validation_ids.csv';used=set()
 if sel.exists():
  r=pd.read_csv(sel,usecols=['array_index']);used=set(f.loc[r.array_index].split_group_id)
 scope=[];ranks=[];rocs=[];checks=[];normal_ids=None
 for sf in sorted((root/'balanced_ridge').glob('predictions_stage*.npz')):
  st=int(sf.stem.rsplit('stage',1)[1]);z=np.load(sf);ids=z['array_index'];y=z['true'];s=z['scores'];n=s.shape[1];rows=f.loc[ids];cal=calmask(rows);held=~cal;normal=(y==0)&held;calnormal=(y==0)&cal;gr=rows.split_group_id.to_numpy();sampleids=rows.sample_id.to_numpy()
  if normal_ids is None:normal_ids=ids[normal]
  else:assert np.array_equal(normal_ids,ids[normal]),'Normal evaluation population changed across stages'
  calgroups=set(gr[calnormal]);heldgroups=set(gr[normal]);assert not calgroups&heldgroups
  scope.append(dict(**tags(c),stage=st,normal_count=int(normal.sum()),normal_session_groups=len(heldgroups),calibration_normal_count=int(calnormal.sum()),calibration_session_groups=len(calgroups),calibration_heldout_group_overlap=0,checkpoint_selection_manifest_available=sel.exists(),calibration_groups_used_for_checkpoint_selection=len(calgroups&used),heldout_groups_used_for_checkpoint_selection=len(heldgroups&used),strictly_independent_of_model_selection=bool(sel.exists() and not ((calgroups|heldgroups)&used)),scope='Development group-disjoint calibration/heldout. Model-selection overlap explicitly counted; not final independent test.'))
  for name in ['D0','D1']:
   alarm=s[:,1:].max(1)-s[:,0] if name=='D0' else np.load(root/f'alarms_D1_stage{st}.npz')['alarm']
   for target in [.01,.001]:rocs.append(dict(**tags(c),stage=st,alarm=name,access='C2_OFFLINE_ROC_ONLY',**roc_integer(y,s,alarm,normal,held,sampleids,gr,target,s[:,1:].argmax(1)+1)))
  # Reconstruct the exact D3 decision from saved thresholds. No model update/raw history.
  for access in ['C1','C2_OFFLINE']:
   for target in [.01,.001]:
    path=audit/f'D3_{access}_stage{st}_alpha{target}.json'
    if not path.exists():continue
    q=js(path);theta=np.array([np.inf if v is None else v for v in q['thresholds']]);margins=s[:,1:]-s[:,[0]];m=q['reference_samples'];K=n-1;alpha=target/K;minm=int(np.ceil(K/target-1));finite=np.isfinite(theta)
    if access=='C1':
     rr=pd.read_csv(audit/'C1_REFERENCE_IDS.csv');rg=len(set(rr.split_group_id));feature=np.load(audit/'C1_RETAINED_REFERENCE_FEATURES.npy');W=torch.load(root/f'classifier_state_stage{st}.pt',map_location='cpu')['weights']['balanced_ridge'].numpy();reference=feature@W[:,1:]-feature@W[:,[0]];assert len(reference)==m;assert rg==m
    else:reference=margins[calnormal];rg=len(calgroups);assert len(reference)==m
    expected=np.array([rank_threshold(reference[:,j],alpha) for j in range(K)]);assert np.array_equal(np.isfinite(expected),finite);assert np.allclose(expected[finite],theta[finite],atol=1e-10,rtol=1e-8)
    ranks.append(dict(**tags(c),stage=st,access=access,target_FPR=target,attack_candidates=K,per_class_alpha=alpha,calibration_samples=m,calibration_session_groups=rg,minimum_samples_for_finite_rank=minm,rank=int(np.ceil((m+1)*(1-alpha))),infinite_class_thresholds=int((~finite).sum()),finite_rank_feasible=m>=minm,formula_verified=True,independence_scope='C1 one representative per group; C2 correlated flows are NOT independent groups',theory='Union bound does not require independent classes; marginal rank needs exchangeability, model/calibration independence. Representative-group bound is not automatically flow-weighted FPR control.'))
    excess=margins-theta[None,:];alarm=excess.max(1);atkpred=excess.argmax(1)+1;det=alarm>0;pred=np.where(det,atkpred,0)
    np.savez_compressed(out/f'D3_{access}_stage{st}_alpha{target}.npz',array_index=ids,true=y,alarm=alarm,pred=pred,attack_pred=atkpred,thresholds=theta)
    checks.append(dict(stage=st,access=access,target_FPR=target,FP=int(det[normal].sum()),normal_count=int(normal.sum()),actual_FPR=float(det[normal].mean()),alert_rule='max(score_c-score_benign-class_threshold)>0; attack identity uses max threshold-adjusted margin, not original argmax'))
    rocs.append(dict(**tags(c),stage=st,alarm='D3',access=access+'_SCORE_C2_OFFLINE_ROC_ONLY',**roc_integer(y,s,alarm,normal,held,sampleids,gr,target,atkpred)))
 csv(out/'scope.csv',scope);csv(out/'rank.csv',ranks);csv(out/'integer_roc.csv',rocs);save(out/'threshold_checks.json',checks);save(out/'COMPLETE.json',dict(status='PASS',USTC_existing_scores_reused=c['dataset']=='USTC',no_new_encoder=True,no_final_test=True))
def summarize():
 for name,dest in [('scope.csv',A/'CALIBRATION_MODEL_SELECTION_OVERLAP.csv'),('rank.csv',H/'P9_CALIBRATION_SAMPLE_REQUIREMENT.csv'),('integer_roc.csv',H/'P9_INTEGER_FP_ROC_RESULTS.csv')]:
  parts=[pd.read_csv(p) for p in (A/'safety_cohorts').glob('*/'+name) if (p.parent/'COMPLETE.json').exists() and p.stat().st_size>1]
  if parts:csv(dest,pd.concat(parts,ignore_index=True))
 save(A/'SAFETY_AUDIT_STATUS.json',dict(status='PASS',complete=len(list((A/'safety_cohorts').glob('*/COMPLETE.json'))),C1_point1percent_negative_result_preserved=True,C2_correlated_flow_rank_not_distribution_free=True,existing_ROC='expected confusion with fractional tie handling, not necessarily deterministic realized FP count',new_ROC='exact integer normal FP budget, fixed label-free sample-ID hash priority within score ties; offline diagnostic only',ISCX_excluded_from_attack_analysis=True,USTC_score_reuse=True))
if __name__=='__main__':
 torch.set_num_threads(2)
 co=js(H/'cohorts.json')
 for i,c in enumerate(co):
  if c.get('order_control') or not c['security']:continue
  run_one(c,i);save(A/'SAFETY_PROGRESS.json',dict(last_cohort=i,complete=len(list((A/'safety_cohorts').glob('*/COMPLETE.json'))),target=120))
 summarize()
