"""User-authorized strict SESSION protocol; never claims Capture isolation.
Same fixed samples and arrays as A. Session/tuple/exact-input/raw-list/uncertain
continuation connected components are indivisible across all three partitions.
"""
import hashlib,json,os,sys
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'class_incremental'))
from run_baseline import sha256
CLASSES=['BENIGN','PortScan','FTP-Patator','SSH-Patator','DDoS','DoS'];seeds=[2026,42,3047,0,100]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def main():
 out=H/'protocols/B_SESSION';out.mkdir(exist_ok=False);pool=H/'pool';f=pd.read_csv(pool/'manifest.csv',keep_default_na=False);assert set(f.label)==set(CLASSES) and not f.sample_id.duplicated().any();groups=pd.Index(f.split_group_id.unique());bucket=pd.util.hash_pandas_object(groups,index=False,hash_key='0000000000002026').to_numpy(dtype=np.uint64)%10000;roles=np.where(bucket<6000,'train',np.where(bucket<8000,'validation','test'));f['partition']=f.split_group_id.map(pd.Series(roles,index=groups));audit={}
 for col in ['sample_id','session_id','source_group_id','split_group_id','content_hash','raw_record_hash']:
  overlaps=int((f.groupby(col,sort=False).partition.nunique()>1).sum());audit[col]=overlaps;assert overlaps==0,col
 capture_overlap=int((f.groupby('capture_domain').partition.nunique()>1).sum());assert capture_overlap>0
 f.to_csv(out/'manifest.csv',index=False);counts=f.groupby(['label','partition']).agg(samples=('sample_id','size'),session_groups=('split_group_id','nunique'));counts.to_csv(out/'class_partition_counts.csv')
 for label in CLASSES:
  for role in ['train','validation','test']:
   n=int(counts.loc[(label,role),'samples']);assert n>=(20000 if role=='train' and label in CLASSES[:2] else 20 if role=='train' else 1)
 fit=f[(f.partition=='train')&f.label.isin(CLASSES[:2])];stats=np.load(pool/'stat_raw.npy',mmap_mode='r');seq=np.load(pool/'sequence.npy',mmap_mode='r');assert stats.shape==(len(f),77) and seq.shape==(len(f),512);scaler=StandardScaler();ids=fit.array_index.to_numpy()
 for start in range(0,len(ids),16384):scaler.partial_fit(np.asarray(stats[ids[start:start+16384]],dtype=np.float64))
 joblib.dump(scaler,out/'base_scaler.joblib');fit[['array_index','sample_id','label']].to_csv(out/'scaler_fit_ids.csv',index=False)
 for name in ['stat_raw.npy','sequence.npy']:(out/name).symlink_to(os.path.relpath(pool/name,out))
 a=H/'protocols/A_FLOW';a_rows=pd.read_csv(a/'manifest.csv',usecols=['sample_id','array_index','partition','label']);assert np.array_equal(f.sample_id,a_rows.sample_id) and np.array_equal(f.array_index,a_rows.array_index) and np.array_equal(f.label,a_rows.label);common_test=(f.partition=='test')&(a_rows.partition=='test');common_val=(f.partition=='validation')&(a_rows.partition=='validation');f.loc[common_test,['sample_id','array_index','label']].to_csv(H/'common_test_ids.csv',index=False);f.loc[common_val,['sample_id','array_index','label']].to_csv(H/'common_validation_ids.csv',index=False)
 report=dict(status='PASS_SESSION_DISJOINT_NOT_CAPTURE_DISJOINT',same_pool_as_A=True,rows=len(f),intersection_audit=audit,captures_shared_across_partitions=capture_overlap,capture_isolation_claim=False,session_scope='observed session plus conservative same-domain tuple, exact input, raw packet-list and uncertain continuation connected components from audited rebuild',complete_application_session_or_host_independence_claim=False,base_scaler_fit_count=len(fit),optimizer_base_samples_per_class=20000,incremental_shots=5,common_test_count=int(common_test.sum()),common_test_class_counts=f.loc[common_test,'label'].value_counts().to_dict(),limitations=['whole-Capture isolation remains impossible and separately BLOCKED','A/B have different train and full-test membership; common-query results also reported','preprocessing fit uses all permitted base train; counts may differ between protocols and are disclosed'])
 write(out/'report.json',report);common_hashes={name:sha256(out/name) for name in ['manifest.csv','stat_raw.npy','sequence.npy','base_scaler.joblib','scaler_fit_ids.csv']}
 a_prov=json.loads((H/'data/A_seed2026/provenance.json').read_text());assert common_hashes['stat_raw.npy']==a_prov['input_hashes']['stat_raw.npy'] and common_hashes['sequence.npy']==a_prov['input_hashes']['sequence.npy']
 for seed in seeds:
  target=H/f'data/B_seed{seed}';target.mkdir();rng=np.random.default_rng(seed);selected=[]
  for label in CLASSES[1:]:
   eligible=f[(f.partition=='train')&(f.label==label)].drop_duplicates('split_group_id');assert len(eligible)>=20;selected.append(eligible.iloc[rng.choice(len(eligible),20,replace=False)].assign(budget_rank=np.arange(1,21)))
  nested=pd.concat(selected);nested.to_csv(target/'nested_support_20.csv',index=False);nested[nested.budget_rank<=5].to_csv(target/'fixed_5shot.csv',index=False)
  for name in ['manifest.csv','stat_raw.npy','sequence.npy','base_scaler.joblib','scaler_fit_ids.csv','report.json']:(target/name).symlink_to(os.path.relpath(out/name,target))
  cfg=json.loads((H/f'data/A_seed{seed}/provenance.json').read_text())['config'].copy();cfg['dataset']='CIC_IDS_rebuilt_protocol_B_session';hashes=common_hashes.copy();hashes['fixed_5shot.csv']=sha256(target/'fixed_5shot.csv');write(target/'provenance.json',dict(config=cfg,input_hashes=hashes,source_pool=str(pool),protocol='B_SESSION',source_components_sha256=a_prov['source_components_sha256']))
 gate=json.loads((H/'DATA_GATE.json').read_text());write(H/'DATA_GATE_CAPTURE_REQUEST_SNAPSHOT.json',gate);gate.update(B='PASS_SESSION_DISJOINT_NOT_CAPTURE_DISJOINT',B_CAPTURE='BLOCKED_CAPTURE_CLASS_COVERAGE',paired_protocol_comparison_allowed=True,user_authorized_definition='strict session isolation, explicitly no capture isolation');write(H/'DATA_GATE.json',gate);write(H/'B_SESSION_READY.json',report);print('B session PASS, capture claim FALSE',flush=True);print(counts,flush=True)
if __name__=='__main__':main()
