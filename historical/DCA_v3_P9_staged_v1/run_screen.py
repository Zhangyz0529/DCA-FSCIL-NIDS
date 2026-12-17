"""Shared frozen-backbone classifier adaptations; base-only head selection.
No backbone training. Kernel anchors are explicitly retained feature mapping
weights, NOT aggregate-only storage, and never replayed as training examples.
"""
import argparse,time
from common import *

METHODS=['ordinary_ridge','AIR_sharedRP']
def moments(x,y,n,balanced):
 g=torch.zeros(x.shape[1],x.shape[1],device=x.device,dtype=torch.double);b=torch.zeros(x.shape[1],n,device=x.device,dtype=torch.double);counts=torch.bincount(y,minlength=n).double()
 for k in torch.unique(y).tolist():
  z=x[y==k];fac=1/len(z) if balanced else 1;g+=fac*(z.T@z);b[:,k]=fac*z.sum(0)
 return g,b,counts

def solve(g,b,gamma):return torch.linalg.solve(g+gamma*torch.eye(len(g),device=g.device,dtype=g.dtype),b)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--cohort',type=int,required=True);ap.add_argument('--cohorts',type=Path);ap.add_argument('--device',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic();c=getcohort(a.cohort,a.cohorts);dev=torch.device(a.device);cp,access,m,v,truth,calall,cache=setup(c,dev);classes=cp['config']['classes'];states={};selected={};records=[];security=[];cost=[];counter=[];base_thresholds={};baseW=None;normal_mu=None;normal_inv=None;baserows=None;rp=None;centers=None;sigma=None;prev=None;balancedG=None;balancedC=None;count_history=[]
 def features(z):
  return dict(ordinary_ridge=torch.cat([z,torch.ones(len(z),1,device=dev,dtype=torch.double)],1),AIR_sharedRP=F.relu(z@rp),RanPAC_sharedRP=F.relu(z@rp),GKEAL_sharedKernel=torch.exp(-torch.cdist(z,centers).square()/(2*sigma*sigma)))
 for stage in range(len(classes)-1):
  access.advance(stage);n=stage+2
  if 'statistics' in c:rows=pd.read_csv(Path(c['statistics'])/f'actual_training_stage{stage}.csv')
  elif stage==0:rows=pd.read_csv(Path(c['base']).parent/'optimizer_training_ids.csv')
  else:rows=pd.read_csv(c['support_ids']);rows=rows[rows.label==classes[stage+1]]
  assert (rows.partition=='train').all() and rows.sample_id.is_unique and set(rows.label)==set(classes[:2] if stage==0 else [classes[stage+1]])
  assert stage==0 or len(rows)==5
  rows.to_csv(a.output/f'actual_training_stage{stage}.csv',index=False);z,y=encode(m,access,rows,dev)
  if stage==0:
   baserows=rows;gen=torch.Generator(device=dev).manual_seed(c['seed']+60000);rp=torch.randn(z.shape[1],1024,generator=gen,device=dev,dtype=torch.double)
   trainmask=torch.as_tensor(rows.split_group_id.map(lambda q:int(hashlib.sha256(str(q).encode()).hexdigest()[:8],16)%5!=0).to_numpy(),device=dev);has_split=all(bool(((y==k)&trainmask).any()) and bool(((y==k)&~trainmask).any()) for k in range(2))
   source=trainmask if has_split else torch.ones(len(z),dtype=torch.bool,device=dev);indices=[]
   for k in range(2):
    ix=torch.where((y==k)&source)[0];indices.append(ix[torch.randperm(len(ix),generator=gen,device=dev)[:min(256,len(ix))]])
   indices=torch.cat(indices);centers=z[indices].clone();dist=torch.pdist(centers);positive=dist[dist>0];sigma=float(positive.median()) if len(positive) else 1.;assert sigma>0;rows.iloc[indices.cpu().numpy()].to_csv(a.output/'kernel_anchor_ids.csv',index=False);save_json(a.output/'HPO_BASE_SPLIT.json',dict(method='training-only group-hash 80/20, frozen encoder already trained on all legal base optimizer rows',available=has_split,candidate_alphas=[.0001,.01,1.],selection='lowest base-holdout onehot MSE; lock absolute gamma after base. No future validation/model selection',mapping='Gaussian RP 1024 shared AIR/RanPAC; Gaussian kernel up to512 base-only feature anchors, median base-only bandwidth; official simplified GKEAL without image augment/concatenation',anchors_are_retained_feature_vectors=True,strict_aggregate_only_GKEAL_compatible=False))
   if c['security']:
    bz=z[y==0];normal_mu=bz.mean(0);cov=bz.T@bz/len(bz)-normal_mu[:,None]@normal_mu[None,:];shrink=.9*cov+.1*torch.trace(cov)/len(cov)*torch.eye(len(cov),device=dev,dtype=torch.double);eps=max(float(torch.trace(cov))/len(cov)*1e-8,1e-12);normal_inv=torch.linalg.solve(shrink+eps*torch.eye(len(cov),device=dev,dtype=torch.double),torch.eye(len(cov),device=dev,dtype=torch.double));assert torch.isfinite(normal_inv).all()
  mapped=features(z)
  for method in METHODS:
   x=mapped[method];balanced=method=='AIR_sharedRP';g,b,counts=moments(x,y,n,balanced)
   if stage==0:
    options=[]
    for alpha in ([.0001,.01,1.] if has_split else [.01]):
     tx=x[trainmask] if has_split else x;ty=y[trainmask] if has_split else y;tg,tb,tn=moments(tx,ty,2,balanced);k=2/float((1/tn).sum()) if balanced else 1.;tg*=k;tb*=k;gam=alpha*float(torch.trace(tg))/len(tg);ww=solve(tg,tb,max(gam,1e-12));q=x[~trainmask] if has_split else x;target=F.one_hot(y[~trainmask] if has_split else y,2).double();loss=float((q@ww-target).square().mean());options.append(dict(alpha=alpha,loss=loss))
    alpha=min(options,key=lambda o:o['loss'])['alpha'];k=2/float((1/counts).sum()) if balanced else 1.;gamma=max(alpha*k*float(torch.trace(g))/len(g),1e-12);selected[method]=dict(alpha=alpha,gamma=gamma,base_only_candidates=options);states[method]=[g,b,counts]
   else:
    oldg,oldb,oldcount=states[method];newb=torch.zeros(len(oldb),n,device=dev,dtype=torch.double);newb[:,:n-1]=oldb;states[method]=[oldg+g,newb+b,torch.cat([oldcount,counts[-1:]])]
  aug=mapped['ordinary_ridge'];gg,cc,nn=moments(aug,y,n,True)
  if stage==0:balancedG=gg;balancedC=cc
  else:
   tmp=torch.zeros(len(cc),n,device=dev,dtype=torch.double);tmp[:,:n-1]=balancedC;balancedG+=gg;balancedC=tmp+cc
  lam=max(.01*float(torch.trace(balancedG))/len(balancedG),1e-8);brW=solve(balancedG,balancedC,lam)
  if 'statistics' in c:
   ref=torch.load(Path(c['statistics'])/f'checkpoint_stage{stage}.pt',map_location=dev);assert ref['base_sha256']==sha256(Path(c['base']));assert torch.allclose(ref['G'],balancedG,atol=1e-6,rtol=1e-5);brW=ref['W']
  if stage==0:baseW=brW.clone()
  Ws={'balanced_ridge':brW}
  for method,(g,b,cnt) in states.items():
   k=n/float((1/cnt).sum()) if method=='AIR_sharedRP' else 1.;Ws[method]=solve(k*g,k*b,selected[method]['gamma'])
  positions=np.flatnonzero(truth<n);target=truth[positions];cal=calall[positions];ids=v.array_index.to_numpy()[positions];collected={name:[] for name in Ws};alarms={key:[] for key in ['D1','D2']} if c['security'] else {};frozen_old=[];head_drift=[]
  with torch.inference_mode():
   for q in cached_chunks(cache,positions,dev,2048):
    fm=features(q);aa=fm['ordinary_ridge'];bs=aa@brW
    for name,W in Ws.items():collected[name].append((bs if name=='balanced_ridge' else fm[name]@W).cpu().numpy())
    if c['security']:alarms['D1'].append((aa@baseW[:,1]-aa@baseW[:,0]).cpu().numpy());delta=q-normal_mu;alarms['D2'].append(((delta@normal_inv)*delta).sum(1).cpu().numpy())
    if prev is not None:frozen_old.append((aa@prev).cpu().numpy())
  stage_scores={name:np.concatenate(parts) for name,parts in collected.items()};bs=stage_scores['balanced_ridge']
  if 'statistics' in c:
   src=np.load(Path(c['statistics'])/f'predictions_stage{stage}.npz');assert np.array_equal(src['array_index'],ids);assert np.allclose(src['scores'],bs,atol=1e-6,rtol=1e-5);bs=src['scores'];stage_scores['balanced_ridge']=bs
  for name,scores in stage_scores.items():
   out=a.output/name;out.mkdir(exist_ok=True);mm=metrics(target,scores,classes[:n],c['security']);save_json(out/f'metrics_stage{stage}.json',mm);np.savez_compressed(out/f'predictions_stage{stage}.npz',array_index=ids,true=target,pred=scores.argmax(1),scores=scores);records.append(dict(method=name,stage=stage,**{k:val for k,val in mm.items() if not isinstance(val,(list,dict))}))
   if c['security']:
    ops,_=alarm_ops(target,scores,scores[:,1:].max(1)-scores[:,0],cal,classes[:n]);security.extend(dict(method=name,alarm='max_margin_classifier_reference',stage=stage,**op) for op in ops)
  if c['security']:
   current_alarms={'D0':bs[:,1:].max(1)-bs[:,0],**{k:np.concatenate(parts) for k,parts in alarms.items()}}
   for key,alarm in current_alarms.items():
    if stage==0:_,base_thresholds[key]=alarm_ops(target,bs,alarm,cal,classes[:n])
    ops,threshold=alarm_ops(target,bs,alarm,cal,classes[:n],base_thresholds[key]);security.extend(dict(method='balanced_ridge',alarm=key,stage=stage,**op) for op in ops);np.savez_compressed(a.output/f'alarms_{key}_stage{stage}.npz',array_index=ids,alarm=alarm)
    if key in ['D1','D2']:assert all(abs(threshold[t]-base_thresholds[key][t])<1e-8 for t in threshold),'frozen detector calibration drift'
  if prev is not None:
   before=np.concatenate(frozen_old);cf=dict(old_scores_no_new=before,updated_old_scores_no_new=bs[:,:n-1],frozen_old_plus_new=np.column_stack([before,bs[:,-1]]),full_updated=bs)
   for name,scores in cf.items():
    old=target<n-1;prr,rrr,fff,nnn=precision_recall_fscore_support(target[old],scores[old].argmax(1),labels=list(range(n-1)),zero_division=0);counter.append(dict(stage=stage,condition=name,historical_global_macro_f1=float(fff.mean()),historical_accuracy=float((scores[old].argmax(1)==target[old]).mean()),old_score_max_abs_drift=float(abs(bs[old,:n-1]-before[old]).max()),old_score_mean_abs_drift=float(abs(bs[old,:n-1]-before[old]).mean()),new_candidate_selected_rate=float((scores[old].argmax(1)==n-1).mean()) if scores.shape[1]==n else 0.));np.savez_compressed(a.output/f'counterfactual_{name}_stage{stage}.npz',array_index=ids,true=target,pred=scores.argmax(1),scores=scores)
  prev=brW.clone();cost.append(dict(stage=stage,weights={k:w.numel()*w.element_size() for k,w in Ws.items()},CL_states={k:sum(t.numel()*t.element_size() for t in s) for k,s in states.items()},RP_bytes=rp.numel()*rp.element_size(),kernel_anchor_bytes=centers.numel()*centers.element_size(),kernel_anchors_retained=len(centers),D1_bytes=baseW.numel()*baseW.element_size() if c['security'] else 0,D2_bytes=(normal_mu.numel()+normal_inv.numel())*8 if c['security'] else 0,raw_history=False));torch.save(dict(config=cp['config'],balanced_G=balancedG.cpu(),balanced_C=balancedC.cpu(),balanced_counts=states['ordinary_ridge'][2].cpu(),states={k:[t.cpu() for t in state] for k,state in states.items()},weights={k:w.cpu() for k,w in Ws.items()},random_projection=rp.cpu(),kernel_centers=centers.cpu(),sigma=sigma,D1_weight=baseW.cpu() if c['security'] else None,D2_mean=normal_mu.cpu() if c['security'] else None,D2_inverse=normal_inv.cpu() if c['security'] else None,base_thresholds=base_thresholds),a.output/f'classifier_state_stage{stage}.pt');del z,y,mapped;print('stage',stage,'complete',flush=True)
 pd.DataFrame(records).to_csv(a.output/'comparison.csv',index=False);pd.DataFrame(counter).to_csv(a.output/'SCORE_COMPETITION_DECOMPOSITION.csv',index=False);save_json(a.output/'security.json',security);save_json(a.output/'STATE_COST.json',cost);save_json(a.output/'selection.json',selected);save_json(a.output/'provenance.json',dict(cohort=c,device=a.device,seconds=time.monotonic()-started,adaptation='Shared frozen traffic backbone; AIR/RanPAC Gaussian RP1024, GKEAL kernel at most512; base-only gamma selection frozen thereafter. Not full original image-paper methods.',raw_history_replay=False,feature_anchors_GKEAL=True,test_access=False));save_json(a.output/'COMPLETE.json',dict(status='PASS'))
if __name__=='__main__':main()
