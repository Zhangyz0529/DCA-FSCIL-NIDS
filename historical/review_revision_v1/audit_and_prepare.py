"""Fresh same-pool protocol audit. NEVER substitute session groups for captures.
A: complete flow records; exact-input/raw-packet-list duplicates kept together.
B: session AND whole-capture isolation; blocked if every class cannot occupy
train/validation/test. No class dropping, seed retries or capture subdivision.
"""
import argparse,ast,hashlib,json,os,struct,subprocess,sys,time,socket,sqlite3,zlib
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
H=Path(__file__).resolve().parent;P=H.parent;W=P.parent;sys.path.insert(0,str(P/'class_incremental'))
from run_baseline import sha256
CLASSES=['BENIGN','PortScan','FTP-Patator','SSH-Patator','DDoS','DoS'];SEEDS=[2026,42,3047,0,100]
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2));tmp.replace(p)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,default=W/'R1_5_task_role_partitions_v1/partitions/CIC_IDS');ap.add_argument('--rebuild',type=Path,default=W/'R1_5_session_rebuild_v3/full_rebuild/outputs/CIC_IDS');ap.add_argument('--resume-audit',action='store_true');a=ap.parse_args();pool=H/'pool';pool.mkdir(exist_ok=a.resume_audit);out=H/'protocols/A_FLOW';out.mkdir(parents=True,exist_ok=True);b=H/'protocols/B_SESSION_CAPTURE';b.mkdir(parents=True,exist_ok=True)
 frame=pd.read_csv(a.source/'group_components.csv',keep_default_na=False);frame.insert(0,'array_index',np.arange(len(frame)));assert set(frame.label)==set(CLASSES);assert not frame.sample_id.duplicated().any();stats=np.load(a.source/'stat_raw.npy',mmap_mode='r');seq=np.load(a.source/'sequence.npy',mmap_mode='r');assert stats.shape==(len(frame),77) and seq.shape==(len(frame),512)
 frame['capture_domain']=frame.csv_path.map(lambda s:Path(s).name.split('-')[0].lower());sources={};capture_records=[]
 for day in ['Monday','Tuesday','Wednesday','Thursday','Friday']:
  meta=json.loads((a.rebuild/day/'PACKETS_COMPLETE.json').read_text());assert meta['search_complete'] and not meta['global_errors'];sources[day.lower()]={s['file_id']:s for s in meta['sources']}
  for s in meta['sources']:capture_records.append(dict(domain=day.lower(),file_id=s['file_id'],path=s['path'],read_path=s['read_path'],expected_source_sha256=s['sha256'],read_sha256=s['read_sha256'],prefix=s['prefix']))
 pd.DataFrame(capture_records).to_csv(pool/'capture_registry.csv',index=False)
 feasibility=frame.groupby('label').agg(samples=('sample_id','size'),capture_domains=('capture_domain','nunique'),csv_source_ids=('source_file_id','nunique'),observed_sessions=('session_id','nunique'),association_components=('split_group_id','nunique')).reset_index();feasibility['minimum_capture_domains_required']=3;feasibility['three_way_class_coverage_possible']=feasibility.capture_domains>=3;feasibility.to_csv(b/'class_capture_feasibility.csv',index=False)
 blocked=feasibility.loc[~feasibility.three_way_class_coverage_possible,'label'].tolist();assert blocked,'Unexpected feasible B: implement capture/session union assignment before training, never assume pass'
 write(b/'AUDIT.json',dict(status='BLOCKED_CAPTURE_CLASS_COVERAGE',classes_blocked=blocked,required='same six classes in train/validation/test; intact captures and sessions; at least 5 incremental training samples',proof='a class with one capture can occur in at most one disjoint partition; three-way coverage needs at least three independent captures',no_capture_subdivision=True,no_class_dropping=True,no_relaxation_to_session_only=True,training_allowed=False))
 frame[['sample_id','array_index','label','capture_domain','source_file_id','csv_path','session_id','split_group_id']].to_csv(b/'unassigned_samples.csv',index=False)
 # Complete content/hash check against the actual model inputs, not metadata only.
 for start in range(0,len(frame),10000):
  end=min(len(frame),start+10000);st=np.asarray(stats[start:end]);sq=np.asarray(seq[start:end]);assert np.isfinite(st).all()
  actual=[hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest() for x,y in zip(st,sq)];assert actual==frame.content_hash.iloc[start:end].tolist(),f'content hash mismatch at {start}'
  if start%200000==0:print('content-hash audit',start,'/',len(frame),flush=True)
 # FULL source CSV label and official-statistics replay using physical CSV rows.
 meta_cols=['Flow ID','Source IP','Source Port','Destination IP','Destination Port','Protocol','Timestamp','Label'];mapping={'DoS Hulk':'DoS','DoS GoldenEye':'DoS'};csvchecks=[]
 if not (a.resume_audit and (pool/'csv_replay.json').exists()):
  for path,group in frame.groupby('csv_path',sort=False):
   index=pd.Series(group.array_index.to_numpy(),index=group.csv_row.to_numpy());assert index.index.is_unique;offset=2;checked=0
   for chunk in pd.read_csv(path,encoding='cp1252',chunksize=20000,low_memory=False):
    chunk.columns=chunk.columns.str.strip();physical=np.arange(offset,offset+len(chunk));select=index.reindex(physical);mask=select.notna().to_numpy();offset+=len(chunk)
    if not mask.any():continue
    selected=chunk.loc[mask];ix=select[mask].to_numpy(dtype=np.int64);names=[c for c in chunk.columns if c not in meta_cols];assert len(names)==77
    raw=selected[names].to_numpy(dtype=np.float64);raw=np.nan_to_num(raw,nan=0.,posinf=0.,neginf=0.).astype(np.float32);assert np.array_equal(raw,np.asarray(stats[ix])),'CSV statistics mismatch'
    labels=selected.Label.astype(str).str.strip().replace(mapping).to_numpy();assert np.array_equal(labels,frame.label.iloc[ix].to_numpy()),'CSV label mismatch';checked+=len(ix)
   assert checked==len(group);csvchecks.append(dict(csv_path=path,source_sha256=sha256(Path(path)),records_replayed=checked));print('CSV label/stat audit',Path(path).name,checked,flush=True)
 else:
  previous=json.loads((pool/'csv_replay.json').read_text());assert previous['status']=='PASS' and previous['rows']==len(frame);csvchecks=previous['files']
  for record in csvchecks:assert sha256(Path(record['csv_path']))==record['source_sha256']
 write(pool/'csv_replay.json',dict(status='PASS',rows=sum(v['records_replayed'] for v in csvchecks),files=csvchecks,nonfinite_rule='source-rebuild fixed zero replacement; no fitted preprocessing'))
 # Stratified, bounded packet replay. Full-pool equality above is exhaustive;
 # PCAP correspondence replay below is explicitly a sample (8 records/class).
 probe=frame[(frame.packet_count>=1)&(frame.packet_count<=64)].groupby('label',sort=False).sample(n=8,random_state=2026);probe.to_csv(pool/'pcap_replay_samples.csv',index=False);ids=set(probe.sample_id);lookup=probe.set_index('sample_id');pattern=pool/'pcap_replay_ids.txt';pattern.write_text('\n'.join(ids)+'\n');matched=pool/'pcap_membership_replay.jsonl'
 files=[str(a.rebuild/day/'accepted_packet_membership.jsonl') for day in ['Monday','Tuesday','Wednesday','Thursday','Friday']]
 with matched.open('w') as f:
  rc=subprocess.run(['rg','--no-filename','-F','-f',str(pattern),*files],stdout=f).returncode
 assert rc==0
 # Recover canonical flow keys from the SAME source CSV row, then query the
 # audited packet index for its link type. This supports PCAPNG mixed interfaces
 # without treating .pcap filenames as classic-PCAP containers.
 flowkeys={}
 for csvpath,g in probe.groupby('csv_path'):
  header=pd.read_csv(csvpath,encoding='cp1252',nrows=0).columns;cols=[c for c in header if c.strip() in ['Source IP','Destination IP','Source Port','Destination Port','Protocol']];offset=2;wanted={int(r.csv_row):r.sample_id for r in g.itertuples()}
  for chunk in pd.read_csv(csvpath,encoding='cp1252',usecols=cols,chunksize=20000):
   chunk.columns=chunk.columns.str.strip()
   for rownum in set(wanted)&set(range(offset,offset+len(chunk))):
    row=chunk.iloc[rownum-offset];left=(struct.unpack('!I',socket.inet_aton(str(row['Source IP'])))[0],int(row['Source Port']));right=(struct.unpack('!I',socket.inet_aton(str(row['Destination IP'])))[0],int(row['Destination Port']));key=(int(row['Protocol']),*sorted([left,right]));flowkeys[wanted[rownum]]=hashlib.sha256(json.dumps(key,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   offset+=len(chunk)
 assert set(flowkeys)==ids
 dbs={day.lower():sqlite3.connect('file:'+str(a.rebuild/day/'index.sqlite')+'?mode=ro',uri=True) for day in ['Monday','Tuesday','Wednesday','Thursday','Friday']}
 # Load only the pure frame anonymizer, without running upstream preprocessing.
 reference=W/'R1_5_session_rebuild_v2/rebuild.py';tree=ast.parse(reference.read_text());tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='anonymous_frame'];env={};exec(compile(tree,str(reference),'exec'),env);anonymous=env['anonymous_frame'];handles={};links={};seen=set();packets_checked=0
 for line in matched.open():
  m=json.loads(line);sid=m['sample_id'];assert sid in ids and sid not in seen;seen.add(sid);r=lookup.loc[sid];assert int(m['csv_row'])==int(r.csv_row) and m['csv_path']==r.csv_path and m['session_id']==r.session_id;prefix=bytearray();raw_hashes=[]
  for packet in m['packets']:
   info=sources[r.capture_domain][packet['file_id']];read=info['read_path']
   if read not in handles:handles[read]=open(read,'rb')
   indexed=dbs[r.capture_domain].execute('SELECT data FROM packets WHERE k=? AND ts=? AND file_id=? AND ordinal=?',(flowkeys[sid],packet['ts'],packet['file_id'],packet['index'])).fetchone();assert indexed is not None
   metadata=json.loads(zlib.decompress(indexed[0]));assert metadata['offset']==packet['offset'] and metadata['caplen']==packet['caplen'];link=metadata['link']
   handle=handles[read];handle.seek(packet['offset']);raw=handle.read(packet['caplen']);assert hashlib.sha256(raw).hexdigest()==packet['raw_sha256'];assert packet['session_id']==r.session_id;raw_hashes.append(packet['raw_sha256']);packets_checked+=1
   if len(prefix)<512:prefix.extend(anonymous(raw,link))
  assert len(m['packets'])==int(r.packet_count);assert bytes(prefix[:512]).ljust(512,b'\0')==np.asarray(seq[int(r.array_index)]).tobytes();digest=hashlib.sha256(json.dumps(raw_hashes,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert digest==r.raw_record_hash
 for handle in handles.values():handle.close()
 for db in dbs.values():db.close()
 assert seen==ids;write(pool/'pcap_replay.json',dict(status='PASS',records=len(seen),packets=packets_checked,selection='8/class, seed2026, packet_count<=64',scope='sampled raw PCAP offsets/hashes, session membership, anonymized first512 reconstruction; whole-capture SHA values are upstream records, not rehashed here',anonymizer_source_sha256=sha256(reference)))
 # Exact-input/raw-record duplicates are indivisible Flow units in A.
 parent=np.arange(len(frame),dtype=np.int64)
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=int(parent[i])
  return i
 for col in ['content_hash','raw_record_hash']:
  first={}
  for i,v in enumerate(frame[col]):
   old=first.get(v)
   if old is None:first[v]=i
   else:parent[find(i)]=find(old)
 roots=np.array([find(i) for i in range(len(frame))]);frame['association_group_id']=frame.split_group_id;frame['split_group_id']=['flowdup:'+str(i) for i in roots];groups=pd.Index(frame.split_group_id.unique());buckets=pd.util.hash_pandas_object(groups,index=False,hash_key='0000000000002026').to_numpy(dtype=np.uint64)%10000;roles=np.where(buckets<6000,'train',np.where(buckets<8000,'validation','test'));frame['partition']=frame.split_group_id.map(pd.Series(roles,index=groups))
 for col in ['sample_id','content_hash','raw_record_hash','split_group_id']:assert frame.groupby(col,sort=False).partition.nunique().max()==1
 overlaps={col:int((frame.groupby(col,sort=False).partition.nunique()>1).sum()) for col in ['session_id','source_group_id','association_group_id','capture_domain']};frame.to_csv(out/'manifest.csv',index=False);frame.groupby(['label','partition']).agg(samples=('sample_id','size'),flow_groups=('split_group_id','nunique')).to_csv(out/'class_partition_counts.csv')
 # Preserve exactly one common pool and raw arrays; no historical result import.
 frame.drop(columns=['partition','split_group_id']).rename(columns={'association_group_id':'split_group_id'}).to_csv(pool/'manifest.csv',index=False)
 for name in ['stat_raw.npy','sequence.npy']:
  (pool/name).symlink_to(os.path.relpath(a.source/name,pool));(out/name).symlink_to(os.path.relpath(pool/name,out))
 fit=frame[(frame.partition=='train')&frame.label.isin(CLASSES[:2])];scaler=StandardScaler();ix=fit.array_index.to_numpy()
 for start in range(0,len(ix),16384):scaler.partial_fit(np.asarray(stats[ix[start:start+16384]],dtype=np.float64))
 joblib.dump(scaler,out/'base_scaler.joblib');fit[['array_index','sample_id','label']].to_csv(out/'scaler_fit_ids.csv',index=False)
 report=dict(status='PASS_FLOW_PROTOCOL_ONLY',source_path=str(a.source),rows=len(frame),classes=CLASSES,protocol_B='BLOCKED_CAPTURE_CLASS_COVERAGE',content_hash_all_rows_verified=True,csv_labels_and_statistics_all_rows_verified=True,pcap_alignment_sample=48,flow_duplicate_groups_disjoint=True,overlapping_groups_in_A=overlaps,base_scaler_fit_count=len(fit),limitations=['A deliberately allows related sessions/captures across sets','B cannot be replaced by session-only association groups','source capture scope excludes upstream rejected/ambiguous records; not complete original CIC collection'])
 write(out/'report.json',report)
 for seed in SEEDS:
  target=H/f'data/A_seed{seed}';target.mkdir(parents=True);rng=np.random.default_rng(seed);selection=[]
  for label in CLASSES[1:]:
   eligible=frame[(frame.partition=='train')&(frame.label==label)].drop_duplicates('split_group_id');assert len(eligible)>=20;selection.append(eligible.iloc[rng.choice(len(eligible),20,replace=False)].assign(budget_rank=np.arange(1,21)))
  nested=pd.concat(selection);nested.to_csv(target/'nested_support_20.csv',index=False);nested[nested.budget_rank<=5].to_csv(target/'fixed_5shot.csv',index=False)
  for name in ['manifest.csv','stat_raw.npy','sequence.npy','base_scaler.joblib','scaler_fit_ids.csv','report.json']:(target/name).symlink_to(os.path.relpath(out/name,target))
  cfg=dict(dataset='CIC_IDS_rebuilt_protocol_A',classes=CLASSES,base_classes=2,incremental_shots=5,initialization_seed=seed,embed_dim=256,representation_dim=256,batch_size=32,base_epochs=6,learning_rate=.0005,base_training_cap_per_class=20000,optimizer='AdamW weight_decay .00001',router='ordinary softmax temperature1; contrastive temperature .1 distinct',incremental_epochs=40)
  hashes={name:sha256(target/name) for name in ['manifest.csv','stat_raw.npy','sequence.npy','base_scaler.joblib','scaler_fit_ids.csv','fixed_5shot.csv']};write(target/'provenance.json',dict(config=cfg,input_hashes=hashes,source_pool=str(pool),source_components_sha256=sha256(a.source/'group_components.csv')))
 write(H/'DATA_GATE.json',dict(A='PASS',B='BLOCKED_CAPTURE_CLASS_COVERAGE',paired_protocol_comparison_allowed=False,protocol_A_representative_training_allowed=True,source_pool=str(pool),audit=report));print('A ready; B blocked without relaxation',flush=True)
if __name__=='__main__':main()
