"""Paired six-epoch base-only representation study, no future labels or inputs.
B0 CE; B1 CE + .5 CE(stat) + .5 CE(seq); B2 masked reconstruction;
B3 three masked reconstruction epochs then three CE epochs.
Masked reconstruction uses base-only normalized stats and original byte tokens.
Selection: base validation NLL (CE) or fixed-mask reconstruction MSE (SSL).
"""
import argparse,json,sys,time,random
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
H=Path(__file__).resolve().parent;P=H.parent;sys.path[:0]=[str(P/'review_revision_v1'),str(P/'class_incremental'),str(P)]
from run_baseline import Access,sha256
from run_dca_incremental import batches
from models import build,from_towers

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['B0','B1','B2','B3'],required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--device',required=True);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--base',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--epochs',type=int,default=6);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(3);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);dev=torch.device(a.device)
 cfg=torch.load(a.base,map_location='cpu')['config'].copy();cfg.update(seed=a.seed,base_variant=a.variant,base_epochs=a.epochs,base_selection='base validation NLL for CE; fixed-mask reconstruction for SSL; never future validation classes',development_only=True)
 access=Access(a.data,cfg,sys.stdout);train=pd.read_csv(a.base.parent/'optimizer_training_ids.csv');assert train.sample_id.is_unique and (train.partition=='train').all() and set(train.label)==set(cfg['classes'][:2]);train.to_csv(a.output/'optimizer_training_ids.csv',index=False)
 val=access.frame[(access.frame.partition=='validation')&access.frame.label.isin(cfg['classes'][:2])].groupby('label',sort=False).head(4096);val.to_csv(a.output/'base_validation_ids.csv',index=False)
 m=build(access.stats.shape[1],cfg,device=dev);d=cfg['embed_dim'];head=nn.Linear(d,2).to(dev);hs=nn.Linear(d,2).to(dev);hq=nn.Linear(d,2).to(dev);ds=nn.Linear(d,access.stats.shape[1]).to(dev);dq=nn.Linear(d,access.seqs.shape[1]).to(dev)
 allparams=list(m.parameters())+list(head.parameters())+list(hs.parameters())+list(hq.parameters())+list(ds.parameters())+list(dq.parameters());opt=torch.optim.AdamW(allparams,lr=cfg['learning_rate'],weight_decay=1e-5);history=[];best=float('inf');selected=None
 def objective(x,s,y,ssl,generator,include_aux=True):
  if ssl:
   sm=torch.rand(x.shape,device=dev,generator=generator)<.2;qm=torch.rand(s.shape,device=dev,generator=generator)<.2
   st=m.left_tower(x.masked_fill(sm,0));sq=m.right_tower(s.masked_fill(qm,0));ls=(ds(st)-x.clamp(-10,10)).square();lq=(dq(sq)-s.float()/255).square();return (ls*sm).sum()/sm.sum().clamp_min(1)+(lq*qm).sum()/qm.sum().clamp_min(1)
  st=m.left_tower(x);sq=m.right_tower(s);z=from_towers(m,st,sq);loss=F.cross_entropy(head(z),y)
  if a.variant=='B1' and include_aux:loss=loss+.5*F.cross_entropy(hs(st),y)+.5*F.cross_entropy(hq(sq),y)
  return loss
 for epoch in range(a.epochs):
  ssl=a.variant=='B2' or (a.variant=='B3' and epoch<a.epochs//2)
  if a.variant=='B3' and epoch==a.epochs//2:
   best=float('inf');opt=torch.optim.AdamW(allparams,lr=cfg['learning_rate'],weight_decay=1e-5)
  start=time.monotonic();m.train();total=0;n=0;steps=0;gen=torch.Generator(device=dev).manual_seed(a.seed+1000+epoch)
  for x,s,y,_ in batches(access,train,cfg['batch_size'],dev,True,a.seed+epoch):
   opt.zero_grad();loss=objective(x,s,y,ssl,gen);assert torch.isfinite(loss);loss.backward();opt.step();steps+=1;total+=float(loss.detach())*len(y);n+=len(y)
  m.eval();values=[];vg=torch.Generator(device=dev).manual_seed(a.seed+900000)
  with torch.inference_mode():
   for x,s,y,_ in batches(access,val,cfg['batch_size'],dev):values.append((float(objective(x,s,y,ssl,vg,include_aux=False)),len(y)))
  value=sum(v*n for v,n in values)/sum(n for v,n in values);history.append(dict(epoch=epoch+1,phase='masked_reconstruction' if ssl else 'supervised',train_loss=total/n,optimizer_steps=steps,encoder_view_passes=steps,base_validation_objective=value,elapsed_seconds=time.monotonic()-start));(a.output/'history.json').write_text(json.dumps(history,indent=2));print(history[-1],flush=True)
  if value<best:
   best=value;selected=epoch+1;torch.save(dict(stage=0,task_count=1,model=m.state_dict(),head=head.state_dict(),aux_stat=hs.state_dict(),aux_sequence=hq.state_dict(),decoder_stat=ds.state_dict(),decoder_sequence=dq.state_dict(),config=cfg),a.output/'checkpoint_stage0.pt')
 (a.output/'provenance.json').write_text(json.dumps(dict(seed=a.seed,variant=a.variant,config=cfg,source_base_sha256=sha256(a.base),script_sha256=sha256(Path(__file__)),training_unique=len(train),future_class_inputs=False,test_access=False,epochs=a.epochs,mask_probability=.2,stats_reconstruction_target_clip=[-10,10],sequence_reconstruction_target='original byte /255; mask token 0 (may also be a real byte)',ssl_fusion_policy='fusion/gate/projection receive no SSL gradients; report B2 projected scores as untrained-map diagnostic',training_budget='same six passes of identical unique base IDs; B3 splits three SSL plus three CE; compute differs and is timed',selection='base-only validation; B0/B1/B3 share fusion CE NLL selection; B1 auxiliary supervision is training only; B3 selects only supervised phase'),indent=2));(a.output/'COMPLETE.json').write_text(json.dumps(dict(status='PASS',selected_epoch=selected,epochs_run=a.epochs,test_access=False)))
if __name__=='__main__':main()
