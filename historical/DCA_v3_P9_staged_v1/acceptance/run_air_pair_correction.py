"""Correct only AIR support draw1 with draw0's saved map/base state/gamma.
Reuse aggregate base moments. Only each arriving class's fixed five training
samples are encoded. Never re-read historical raw training samples or final test.
"""
import sys,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from common import *
H=Path(__file__).resolve().parent.parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--cohort',type=int,required=True);p.add_argument('--device',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();allc=json.loads((H/'cohorts.json').read_text());c=allc[a.cohort];ref=next(x for x in allc if all(x[k]==c[k] for k in ['dataset','sequence','variant','seed']) and x['draw']==0);assert c['draw']==1;a.output.mkdir(parents=True,exist_ok=False);dev=torch.device(a.device);started=time.monotonic();cp,access,m,v,truth,cal,cache=setup(c,dev);classes=cp['config']['classes'];reference=Path(ref['output']);oldroot=Path(c['output']);assert sha256(Path(c['base']))==sha256(Path(ref['base']));assert sha256(Path(c['data'])/'base_scaler.joblib')==sha256(Path(ref['data'])/'base_scaler.joblib');r0=pd.read_csv(reference/'actual_training_stage0.csv');r1=pd.read_csv(oldroot/'actual_training_stage0.csv');assert set(r0.sample_id)==set(r1.sample_id)
 state=torch.load(reference/'classifier_state_stage0.pt',map_location=dev);G,C,counts=[x.clone() for x in state['states']['AIR_sharedRP']];rp=state['random_projection'];selection=json.loads((reference/'selection.json').read_text())['AIR_sharedRP'];gamma=selection['gamma'];records=[];root=a.output/'AIR_sharedRP';root.mkdir()
 for stage in range(len(classes)-1):
  access.advance(stage);n=stage+2
  if stage==0:
   r0.to_csv(a.output/'base_training_ID_audit_only.csv',index=False)
  else:
   rows=pd.read_csv(oldroot/f'actual_training_stage{stage}.csv');assert len(rows)==5 and rows.sample_id.is_unique and (rows.partition=='train').all() and set(rows.label)=={classes[stage+1]};rows.to_csv(a.output/f'actual_training_stage{stage}.csv',index=False);z,y=encode(m,access,rows,dev);X=F.relu(z@rp);G+=X.T@X/len(X);cc=torch.zeros(len(C),n,device=dev,dtype=torch.double);cc[:,:n-1]=C;cc[:,-1]=X.mean(0);C=cc;counts=torch.cat([counts,torch.tensor([len(X)],device=dev,dtype=torch.double)])
  k=n/float((1/counts).sum());W=torch.linalg.solve(k*G+gamma*torch.eye(len(G),device=dev,dtype=torch.double),k*C);positions=np.flatnonzero(truth<n);parts=[]
  with torch.inference_mode():
   for q in cached_chunks(cache,positions,dev,2048):parts.append((F.relu(q@rp)@W).cpu().numpy())
  scores=np.concatenate(parts);mm=metrics(truth[positions],scores,classes[:n],c['security']);save_json(root/f'metrics_stage{stage}.json',mm);np.savez_compressed(root/f'predictions_stage{stage}.npz',array_index=v.array_index.to_numpy()[positions],true=truth[positions],pred=scores.argmax(1),scores=scores);torch.save(dict(G=G.cpu(),C=C.cpu(),counts=counts.cpu(),W=W.cpu(),random_projection=rp.cpu(),gamma=gamma,config=cp['config']),a.output/f'classifier_stage{stage}.pt');records.append(dict(method='AIR_sharedRP',stage=stage,**{k:v for k,v in mm.items() if not isinstance(v,(list,dict))}));print('stage',stage,'PASS',flush=True)
 pd.DataFrame(records).to_csv(a.output/'comparison.csv',index=False);save_json(a.output/'provenance.json',dict(reference=ref,original_draw1=c,correction='same saved RP and base-selected gamma/base aggregate as draw0; draw1 incremental support unchanged',base_raw_reencoded=False,historical_raw_replay=False,final_test_access=False,elapsed_seconds=time.monotonic()-started));save_json(a.output/'COMPLETE.json',dict(status='PASS'))
if __name__=='__main__':main()
