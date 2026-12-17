"""Same-pool Flow and observed-session partitions; no capture independence claim.
No model training is launched. Raw packet replay is a distinct pending audit gate.
"""
import argparse,hashlib,json,os,traceback
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
H=Path(__file__).resolve().parent;W=H.parent.parent
SEEDS=[2026,42,3047,0,100]
SOURCES={'USTC':W/'R1_5_ustc_boundary_rebuild_v2/partitions/USTC','ISCX':W/'R1_5_task_role_partitions_v1/partitions/ISCX'}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def links(source,target,names):
 for n in names:(target/n).symlink_to(os.path.relpath(source/n,target))
def partition(groups):
 g=pd.Index(groups.unique());b=pd.util.hash_pandas_object(g,index=False,hash_key='0000000000002026').to_numpy(dtype=np.uint64)%10000
 return groups.map(pd.Series(np.where(b<6000,'train',np.where(b<8000,'validation','test')),index=g))
def prepare(dataset):
 source=SOURCES[dataset];out=H/dataset;out.mkdir(exist_ok=False);pool=out/'pool';pool.mkdir()
 previous=json.loads((H.parent/'continual_datasets'/dataset/'report.json').read_text());classes=previous['classes_in_order']
 f=pd.read_csv(source/'group_components.csv',keep_default_na=False);assert set(f.label)==set(classes);assert f.sample_id.is_unique
 f.insert(0,'array_index',np.arange(len(f)));stats=np.load(source/'stat_raw.npy',mmap_mode='r');seq=np.load(source/'sequence.npy',mmap_mode='r');assert stats.shape[0]==seq.shape[0]==len(f) and stats.ndim==seq.ndim==2
 for col in ['sample_id','session_id','source_group_id','split_group_id','source_file_id','provenance_domain_id','content_hash','raw_record_hash','record_locator']:
  assert f[col].astype(str).str.len().min()>0,col
 for start in range(0,len(f),10000):
  st=np.asarray(stats[start:start+10000]);sq=np.asarray(seq[start:start+10000]);assert np.isfinite(st).all()
  assert [hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest() for x,y in zip(st,sq)]==f.content_hash.iloc[start:start+10000].tolist()
 for col in ['content_hash','raw_record_hash']:assert f.groupby(col).label.nunique().max()==1,'cross-label duplicate input/packet list'
 gate=json.loads((source/'PARTITION_GATE.json').read_text());assert gate['status']=='PASS_PARTITIONS_AND_EVALUATION_POOLS'
 registry=[]
 for scope in gate['source_scope']:
  for s in scope.get('packet_counts',{}).get('sources',[]):registry.append(dict(family=scope.get('family'),**s))
 write(pool/'source_registry.json',registry);f.to_csv(pool/'manifest.csv',index=False);links(source,pool,['stat_raw.npy','sequence.npy'])
 hashes={n:digest(pool/n) for n in ['manifest.csv','stat_raw.npy','sequence.npy']};hashes['source_gate']=digest(source/'PARTITION_GATE.json')
 write(pool/'AUDIT.json',dict(status='PASS_ARRAY_IDENTITY_AND_INHERITED_SESSION_METADATA',rows=len(f),classes=classes,stat_shape=stats.shape,sequence_shape=seq.shape,stat_dtype=str(stats.dtype),sequence_dtype=str(seq.dtype),all_input_content_hashes_verified=True,duplicate_sample_ids=0,cross_label_exact_hash_conflicts=0,source=str(source),hashes=hashes,source_gate_training_allowed=gate['training_allowed'],new_raw_packet_replay='PENDING; upstream provenance and rebuild evidence retained, not independently repeated in this run',label_certification='inherited source/file mapping; not independently certified by this builder',capture_isolation_claim=False))
 # A joins only exact model inputs or exact complete raw packet lists.
 parent=np.arange(len(f))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=int(parent[i])
  return i
 for col in ['content_hash','raw_record_hash']:
  first={}
  for i,value in enumerate(f[col]):
   if value in first:parent[find(i)]=find(first[value])
   else:first[value]=i
 flow=pd.Series(['flowdup:'+str(find(i)) for i in range(len(f))],index=f.index)
 frames={}
 for protocol in ['A_FLOW','B_SESSION']:
  d=f.copy();d['association_group_id']=d.split_group_id
  if protocol=='A_FLOW':d['split_group_id']=flow
  d['partition']=partition(d.split_group_id);frames[protocol]=d
 # Budgets fixed from data availability only, never from model/test scores.
 base_budget=min(20000,*[int(((d.partition=='train')&(d.label==c)).sum()) for d in frames.values() for c in classes[:2]])
 assert base_budget>=5
 coverage=[]
 for protocol,d in frames.items():
  target=out/protocol;target.mkdir();d.to_csv(target/'manifest.csv',index=False);links(pool,target,['stat_raw.npy','sequence.npy'])
  counts=d.groupby(['label','partition']).agg(samples=('sample_id','size'),groups=('split_group_id','nunique'));counts.to_csv(target/'class_partition_counts.csv')
  for c in classes:
   for role in ['train','validation','test']:
    assert (c,role) in counts.index and counts.loc[(c,role),'samples']>0
   assert counts.loc[(c,'train'),'groups']>=5
  fields=['sample_id','split_group_id','content_hash','raw_record_hash']+(['session_id','source_group_id','association_group_id'] if protocol=='B_SESSION' else [])
  overlap={col:int((d.groupby(col).partition.nunique()>1).sum()) for col in fields};assert not any(overlap.values())
  exposed={col:int((d.groupby(col).partition.nunique()>1).sum()) for col in ['session_id','source_group_id','association_group_id','source_file_id','provenance_domain_id']}
  fit=d[(d.partition=='train')&d.label.isin(classes[:2])];scaler=StandardScaler();ix=fit.array_index.to_numpy()
  for j in range(0,len(ix),16384):scaler.partial_fit(np.asarray(stats[ix[j:j+16384]],dtype=np.float64))
  joblib.dump(scaler,target/'base_scaler.joblib');fit[['sample_id','array_index','label']].to_csv(target/'scaler_fit_ids.csv',index=False)
  for seed in SEEDS:
   sd=target/f'seed{seed}';sd.mkdir();rng=np.random.default_rng(seed);support=[];base=[]
   for c in classes[:2]:
    eligible=d[(d.partition=='train')&(d.label==c)];base.append(eligible.iloc[rng.choice(len(eligible),base_budget,replace=False)])
   for c in classes[2:]:
    eligible=d[(d.partition=='train')&(d.label==c)].drop_duplicates('split_group_id');n=min(20,len(eligible));assert n>=5
    support.append(eligible.iloc[rng.choice(len(eligible),n,replace=False)].assign(budget_rank=np.arange(1,n+1)))
   nested=pd.concat(support);nested.to_csv(sd/'nested_support_up_to20.csv',index=False);nested[nested.budget_rank<=5].to_csv(sd/'fixed_5shot.csv',index=False);pd.concat(base).to_csv(sd/'base_optimizer_ids.csv',index=False)
   cfg=dict(dataset=dataset,protocol=protocol,classes=classes,base_classes=classes[:2],initialization_seed=seed,split_seed=2026,shot_seed=seed,base_optimizer_samples_per_class=base_budget,incremental_shots=5,benign_replay=False,history_raw_replay=False,global_seen_class_evaluation=True,scaler='fit all base train only, then freeze',hyperparameter_selection='base validation only; no test selection',model_configuration='PENDING representative integration; do not inherit CIC class-count-specific evaluation code')
   write(sd/'config.json',cfg);write(sd/'SHA256.json',{n:digest(sd/n) for n in ['fixed_5shot.csv','base_optimizer_ids.csv','config.json','nested_support_up_to20.csv']})
  report=dict(status='PASS_PARTITION_CONSTRUCTION_PENDING_PACKET_REPLAY_AND_MODEL_INTEGRATION',training_allowed=False,rows=len(d),classes=classes,base_optimizer_samples_per_class=base_budget,scaler_fit_count=len(fit),partition_intersections=overlap,observed_overlapping_groups=exposed,capture_isolation_claim=False,session_definition='upstream observed-session/conservative association connected component; no authenticated complete application session or host independence claim',scaler_no_future_classes=True,preprocessing_no_test_fit=True,limitations=gate['limitations'])
  write(target/'report.json',report);write(target/'SHA256.json',{n:digest(target/n) for n in ['manifest.csv','base_scaler.joblib','scaler_fit_ids.csv']});coverage.append(report)
 a,b=frames.values();assert np.array_equal(a.sample_id,b.sample_id)
 for role in ['test','validation']:f.loc[(a.partition==role)&(b.partition==role),['sample_id','array_index','label']].to_csv(out/f'common_{role}_ids.csv',index=False)
 f.groupby('label').agg(samples=('sample_id','size'),session_groups=('split_group_id','nunique'),source_files=('source_file_id','nunique'),provenance_domains=('provenance_domain_id','nunique')).to_csv(out/'class_source_feasibility.csv')
 write(out/'COMPLETE.json',dict(status='PARTITIONS_COMPLETE_TRAINING_NOT_STARTED',dataset=dataset,rows=len(f),base_budget=base_budget,protocols=coverage,common_test_count=int(((a.partition=='test')&(b.partition=='test')).sum()),remaining=['new raw packet/statistic replay','independent source label evidence review','dataset-specific representative model integration before training']))
 print(dataset,'PARTITIONS COMPLETE',len(f),'base budget',base_budget,flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--datasets',nargs='+',default=['USTC','ISCX']);args=ap.parse_args();status={}
 for dataset in args.datasets:
  try:prepare(dataset);status[dataset]='PARTITIONS_COMPLETE_TRAINING_NOT_STARTED'
  except Exception as e:
   traceback.print_exc();status[dataset]=repr(e);write(H/(dataset+'_FAILURE.json'),dict(status='BLOCKED_NO_RELAXATION',error=repr(e)))
 # Existing DoH links are not a reconstructed, packet-aligned pool.
 evidence=W/'R1_5_leakage_audited_reproduction_v1/source_audit/CIC_DOH_feature_links_report.json';d=json.loads(evidence.read_text());target=H/'CIC_DOH';target.mkdir(exist_ok=True)
 write(target/'AUDIT.json',dict(status='BLOCKED_SEQUENCE_AND_SESSION_IDENTITY_UNVERIFIED',training_allowed=False,split_generated=False,evidence=str(evidence),evidence_sha256=digest(evidence),existing_pkl_rows=d['n_pkl_rows'],status_counts=d['status_counts'],limitations=d['limitations'],required=['reconstruct or match raw packets to each statistics row with TCP/UDP identity and time-window evidence','reject ambiguous mappings; never choose by desired label','recompute byte sequences and content hashes','build conservative session/duplicate components before same-pool A/B partitions']))
 status['CIC_DOH']='BLOCKED_SEQUENCE_AND_SESSION_IDENTITY_UNVERIFIED';write(H/'STATUS.json',status)
if __name__=='__main__':main()
