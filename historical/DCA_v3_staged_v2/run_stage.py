"""Frozen concat balanced Ridge + optional independent bounded expert correction.
No old training sample/feature replay. Current class LOO prototypes compete against
all seen Ridge scores and frozen old corrections. No loss beyond current-class CE.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent;P=H.parent;sys.path[:0]=[str(P/'review_revision_v1'),str(P/'class_incremental'),str(P)]
from models import build
from run_baseline import Access,sha256
from run_dca_incremental import batches
from universal_model import FeatureRecalibration_SE,DynamicSoftThresholding
from evaluation import evaluate
CANON=['BENIGN','PortScan','FTP-Patator','SSH-Patator','DDoS','DoS']
def space(st,sq):return F.normalize(torch.cat([st,sq],1).double(),dim=1)
class Branch(nn.Module):
 def __init__(self,d,kind):
  super().__init__();self.kind=kind
  if kind=='dual':self.tfm=FeatureRecalibration_SE(d);self.dsc=DynamicSoftThresholding(d)
  else:
   self.adapter=nn.Sequential(nn.Linear(d,d//2),nn.BatchNorm1d(d//2),nn.ReLU(),nn.Linear(d//2,d));self.gain=nn.Parameter(torch.zeros(d))
 def forward(self,st,sq):
  if self.kind=='dual':clean=.5*(self.tfm(sq)+sq+self.dsc(sq))
  else:clean=sq+self.adapter(sq)*(1+torch.tanh(self.gain))
  return space(st,clean)
def digest(m):return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
def correction(z,z0,mu,anchor):return .1*torch.tanh(((z0-anchor).square().sum(-1)-(z-mu).square().sum(-1))/.1)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--cache',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--device',required=True);ap.add_argument('--draw',type=int,choices=[0,1],default=0);ap.add_argument('--adapter',choices=['none','ordinary','dual'],default='none');ap.add_argument('--order',choices=['A','R'],default='A');ap.add_argument('--steps',type=int,default=40);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(3);torch.manual_seed(a.seed);dev=torch.device(a.device);cp=torch.load(a.base,map_location='cpu');cfg=cp['config'].copy()
 if a.order=='R':assert cfg['classes'][:2]==CANON[:2];cfg['classes']=['BENIGN','PortScan','DoS','DDoS','SSH-Patator','FTP-Patator']
 access=Access(a.data,cfg,sys.stdout);model=build(access.stats.shape[1],cfg,device=dev,base_state=cp['model']);model.eval()
 for p in model.parameters():p.requires_grad_(False)
 initial=digest(model);baseids=pd.read_csv(a.base.parent/'optimizer_training_ids.csv');assert set(baseids.label)==set(cfg['classes'][:2]) and (baseids.partition=='train').all();baseids.to_csv(a.output/'base_training_ids.csv',index=False)
 nested=pd.read_csv(a.data/'nested_support_20.csv');selected=[]
 for c in cfg['classes'][2:]:
  if a.draw==0:part=nested[(nested.label==c)&(nested.budget_rank<=5)].copy()
  else:part=access.frame[(access.frame.partition=='train')&(access.frame.label==c)].sample(5,random_state=a.seed+91000+CANON.index(c)).copy()
  assert len(part)==5 and part.sample_id.is_unique and (part.partition=='train').all();selected.append(part)
 support=pd.concat(selected);support.to_csv(a.output/'support_ids.csv',index=False)
 val=access.frame[access.frame.partition=='validation'];cache={k:np.load(a.cache/'validation'/f'{k}.npy',mmap_mode='r') for k in ['stat','seq','array_index']};assert np.array_equal(cache['array_index'],val.array_index.to_numpy());assert json.loads((a.cache/'validation/COMPLETE.json').read_text())['base_checkpoint_sha256']==sha256(a.base)
 truth=np.array([cfg['classes'].index(c) for c in val.label]);cal=val.split_group_id.map(lambda x:int(hashlib.sha256(str(x).encode()).hexdigest()[:8],16)%2==0).to_numpy();dim=cfg['embed_dim']*2;G=torch.zeros(dim+1,dim+1,dtype=torch.float64,device=dev);C=torch.zeros(dim+1,6,dtype=torch.float64,device=dev);experts=[];mu=[];anchors=[];records=[];invariance=[];previous=None;oldhash=[]
 for stage in range(5):
  access.advance(stage);rows=baseids if stage==0 else support[support.label==cfg['classes'][stage+1]];assert stage==0 or len(rows)==5;rows.to_csv(a.output/f'actual_training_stage{stage}.csv',index=False);allowed=[0,1] if stage==0 else [stage+1];local={};current=[]
  with torch.inference_mode():
   for x,s,y,_ in batches(access,rows,32,dev):
    st=model.left_tower(x);sq=model.right_tower(s);z=space(st,sq);aug=torch.cat([z,torch.ones(len(z),1,dtype=torch.float64,device=dev)],1)
    for c in allowed:
     use=y==c;v=aug[use]
     if c not in local:local[c]=[0,torch.zeros_like(G),torch.zeros(dim+1,dtype=torch.float64,device=dev)]
     local[c][0]+=len(v);local[c][1]+=v.T@v;local[c][2]+=v.sum(0)
    if stage:current.append((st.clone(),sq.clone()))
  for c,(n,g,s) in local.items():G+=g/n;C[:,c]+=s/n
  nseen=stage+2;lam=max(.01*float(torch.trace(G))/len(G),1e-8);W=torch.linalg.solve(G+lam*torch.eye(len(G),device=dev,dtype=torch.float64),C[:,:nseen])
  losses=[]
  if stage and a.adapter!='none':
   torch.manual_seed(a.seed+10000*stage);branch=Branch(cfg['embed_dim'],a.adapter).to(dev);branch.eval();opt=torch.optim.AdamW(branch.parameters(),lr=.0005,weight_decay=1e-5)
   # Clone outside inference mode to permit gradient propagation through adapter.
   st=torch.cat([v[0] for v in current]);sq=torch.cat([v[1] for v in current]);z0=space(st,sq);fixed=torch.cat([z0,torch.ones(5,1,device=dev,dtype=torch.float64)],1)@W
   with torch.no_grad():
    for j,b in enumerate(experts):fixed[:,j+2]+=correction(b(st,sq),z0,mu[j],anchors[j])
   for step in range(a.steps):
    opt.zero_grad();z=branch(st,sq);loo=(z.sum(0,keepdim=True)-z)/4;anchor=(z0.sum(0,keepdim=True)-z0)/4;logits=fixed.clone();logits[:,-1]+=correction(z,z0,loo,anchor);loss=F.cross_entropy(logits/.1,torch.full((5,),nseen-1,dtype=torch.long,device=dev));assert torch.isfinite(loss);loss.backward();opt.step();losses.append(float(loss.detach()))
   with torch.no_grad():mu.append(branch(st,sq).mean(0).detach());anchors.append(z0.mean(0).detach())
   for p in branch.parameters():p.requires_grad_(False)
   experts.append(branch);oldhash.append(digest(branch))
  del current,local
  positions=np.flatnonzero(truth<nseen);scores=[];corrections=[]
  with torch.inference_mode():
   for start in range(0,len(positions),1024):
    pos=positions[start:start+1024];st=torch.from_numpy(np.array(cache['stat'][pos])).to(dev);sq=torch.from_numpy(np.array(cache['seq'][pos])).to(dev);z0=space(st,sq);score=torch.cat([z0,torch.ones(len(pos),1,device=dev,dtype=torch.float64)],1)@W;delta=torch.zeros_like(score)
    for j,b in enumerate(experts):delta[:,j+2]=correction(b(st,sq),z0,mu[j],anchors[j])
    scores.append((score+delta).cpu().numpy());corrections.append(delta.cpu().numpy())
  scores=np.concatenate(scores);deltas=np.concatenate(corrections);ids=np.asarray(cache['array_index'][positions]);y=truth[positions];m,ops=evaluate(y,scores,cfg['classes'],cal[positions]);m.update(stage=stage,adapter=a.adapter,draw=a.draw,seed=a.seed,training_loss_first=losses[0] if losses else None,training_loss_last=losses[-1] if losses else None);(a.output/f'metrics_stage{stage}.json').write_text(json.dumps(m));(a.output/f'operating_points_stage{stage}.json').write_text(json.dumps(ops));np.savez_compressed(a.output/f'predictions_stage{stage}.npz',array_index=ids,true=y,pred=scores.argmax(1),scores=scores,expert_corrections=deltas);records.append({k:v for k,v in m.items() if not isinstance(v,(list,dict))})
  drift=0.
  if previous is not None:
   oldids,oldcor=previous;newpos=np.searchsorted(ids,oldids);drift=float(np.max(abs(deltas[newpos,:oldcor.shape[1]]-oldcor)));assert drift<1e-6,drift
  assert all(digest(b)==oldhash[i] for i,b in enumerate(experts));assert digest(model)==initial
  invariance.append(dict(stage=stage,old_expert_correction_max_abs_drift=drift,old_expert_weights_unchanged=True,public_representation_unchanged=True,ridge_head_note='Ridge is legitimately re-solved when current aggregate arrives; total old-class scores are NOT claimed invariant'));previous=(ids,deltas)
  torch.save(dict(config=cfg,base_sha256=sha256(a.base),G=G.cpu(),C=C.cpu(),W=W.cpu(),expert_states=[b.state_dict() for b in experts],expert_mu=[v.cpu() for v in mu],expert_anchor=[v.cpu() for v in anchors],adapter=a.adapter,stage=stage,score_rule='Ridge + .1*tanh((anchor_sqdist-expert_sqdist)/.1)'),a.output/f'checkpoint_stage{stage}.pt');print(stage,m['global_macro_f1'],m['novel_macro_f1'],flush=True)
 pd.DataFrame(records).to_csv(a.output/'comparison.csv',index=False);(a.output/'invariance.json').write_text(json.dumps(invariance,indent=2));ordinary=Branch(cfg['embed_dim'],'ordinary');dual=Branch(cfg['embed_dim'],'dual');counts={k:sum(p.numel() for p in b.parameters()) for k,b in [('ordinary',ordinary),('dual',dual)]};assert counts['ordinary']==counts['dual'];(a.output/'provenance.json').write_text(json.dumps(dict(seed=a.seed,draw=a.draw,adapter=a.adapter,device=a.device,classes=cfg['classes'],base_sha256=sha256(a.base),script_sha256=sha256(Path(__file__)),steps=a.steps,beta=.1,tau=.1,CE_temperature=.1,learning_rate=.0005,parameter_counts=counts,BN_policy='all frozen eval including new branches; new branch affine parameters train',test_access=False,historical_raw_replay=False,stored_historical_features=False,state='aggregate G,C plus model parameters and class prototype/anchor; no sample features',calibration='offline validation split-group hash parity, same as P3; not formal online calibration'),indent=2));(a.output/'COMPLETE.json').write_text('{"status":"PASS","test_access":false}')
if __name__=='__main__':main()
