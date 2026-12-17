"""P8 development-only evaluators and explicit state accounting."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.nn import functional as F
from sklearn.metrics import precision_recall_fscore_support,confusion_matrix
H=Path(__file__).resolve().parent;P=H.parent;Q=P/'DCA_v3_P7_staged_v1';sys.path[:0]=[str(P/'review_revision_v1'),str(P/'class_incremental'),str(P)]
from models import build
from run_baseline import Access,sha256
from run_dca_incremental import batches

def getcohort(index,file=None):return json.loads(Path(file or H/'cohorts.json').read_text())[index]
def unit(x):return F.normalize(x.double(),dim=1)
def encode(model,access,rows,device):
 zs=[];ys=[]
 with torch.inference_mode():
  for x,s,y,_ in batches(access,rows,32,device):zs.append(unit(torch.cat([model.left_tower(x),model.right_tower(s)],1)));ys.append(y)
 return torch.cat(zs),torch.cat(ys)
def setup(c,device):
 torch.set_num_threads(3);cp=torch.load(c['base'],map_location='cpu');cp['config']=dict(cp['config']);cp['config']['classes']=c.get('class_order',cp['config']['classes']);access=Access(Path(c['data']),cp['config'],sys.stdout);m=build(access.stats.shape[1],cp['config'],device=device,base_state=cp['model']);m.eval()
 for p in m.parameters():p.requires_grad_(False)
 assert json.loads((Path(c['cache'])/'validation/COMPLETE.json').read_text())['base_checkpoint_sha256']==sha256(Path(c['base']))
 v=access.frame[access.frame.partition=='validation'].copy();ids=np.load(Path(c['cache'])/'validation/array_index.npy',mmap_mode='r');assert np.array_equal(ids,v.array_index);truth=np.array([cp['config']['classes'].index(x) for x in v.label]);cal=v.split_group_id.map(lambda x:int(hashlib.sha256(str(x).encode()).hexdigest()[:8],16)%2==0).to_numpy();cache=[np.load(Path(c['cache'])/'validation'/f'{k}.npy',mmap_mode='r') for k in ['stat','seq']]
 return cp,access,m,v,truth,cal,cache

def metrics(y,s,classes,normal=True):
 p=s.argmax(1);pr,re,f1,n=precision_recall_fscore_support(y,p,labels=range(len(classes)),zero_division=0);return dict(global_macro_f1=float(f1.mean()),novel_macro_f1=float(f1[2:].mean()) if len(classes)>2 else None,novel_macro_precision=float(pr[2:].mean()) if len(classes)>2 else None,novel_macro_recall=float(re[2:].mean()) if len(classes)>2 else None,base_macro_f1=float(f1[:2].mean()),benign_fpr=float((p[y==0]!=0).mean()) if normal else None,classwise=[dict(name=cl,precision=float(pr[i]),recall=float(re[i]),f1=float(f1[i]),true_count=int(n[i]),predicted_count=int((p==i).sum())) for i,cl in enumerate(classes)],confusion_matrix=confusion_matrix(y,p,labels=range(len(classes))).tolist())

def alarm_ops(y,s,alarm,cal,classes,fixed_thresholds=None):
 held=~cal;normal=(y==0)&held;atkpred=s[:,1:].argmax(1)+1;rows=[];thresholds={}
 for target in [.01,.001]:
  tc=float(np.quantile(alarm[(y==0)&cal],1-target,method='higher'));thresholds[str(target)]=tc;budget=int(np.floor(target*normal.sum()));td=float(np.sort(alarm[normal])[-budget-1]);modes=[('offline_stage_recalibration',tc),('strict_equal_FP_offline_ROC',td)]
  if fixed_thresholds is not None:modes.append(('fixed_base_calibration',fixed_thresholds[str(target)]))
  for mode,t in modes:
   weight=(alarm>t).astype(float);tie=0.
   if mode=='strict_equal_FP_offline_ROC':tie=float((budget-int(weight[normal].sum()))/int((alarm[normal]==t).sum()));assert 0<=tie<=1;weight[alarm==t]=tie
   cm=np.zeros((len(classes),len(classes)));np.add.at(cm,(y[held],atkpred[held]),weight[held]);np.add.at(cm,(y[held],np.zeros(int(held.sum()),dtype=int)),1-weight[held]);den=cm.sum(0)+cm.sum(1);f1=np.divide(2*cm.diagonal(),den,out=np.zeros_like(den),where=den>0);per=[dict(name=classes[k],count=int(((y==k)&held).sum()),attack_tpr=float(weight[(y==k)&held].mean())) for k in range(1,len(classes))];novel=(y>=2)&held
   rows.append(dict(mode=mode,target_fpr=target,threshold=float(t),actual_fpr=float(weight[normal].mean()),false_positives=float(weight[normal].sum()),benign_count=int(normal.sum()),calibration_benign_count=int(((y==0)&cal).sum()),novel_count=int(novel.sum()),novel_micro_tpr=float(weight[novel].mean()) if novel.any() else None,novel_macro_tpr=float(np.mean([r['attack_tpr'] for r in per[1:]])) if len(per)>1 else None,overall_attack_tpr=float(weight[(y>0)&held].mean()),end_to_end_macro_f1=float(f1.mean()),per_attack=per,ROC_tie_probability=tie,scope='DEVELOPMENT validation session-group calibration/heldout, never final independent test',calibration_access='stored base-phase scalar threshold; no old calibration reads required' if mode=='fixed_base_calibration' else 'offline evaluator reads historical BENIGN validation scores; NOT strict online no-history calibration',F1_definition='observed confusion' if mode!='strict_equal_FP_offline_ROC' else 'F1 of interpolated expected confusion; diagnostic only'))
 return rows,thresholds

def cached_chunks(cache,positions,device,size=4096):
 for start in range(0,len(positions),size):
  ix=positions[start:start+size];yield unit(torch.cat([torch.as_tensor(np.array(z[ix]),device=device) for z in cache],1))
def save_json(p,x):p.write_text(json.dumps(x,indent=2))
