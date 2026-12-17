"""CPU microbenchmark with a saved CIC model and real cached input records."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='3'
import sys,json,time,platform,resource
from pathlib import Path
import numpy as np, torch, joblib
ROOT=Path(__file__).resolve().parent.parent; OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'review_revision_v1'),str(ROOT),str(ROOT/'class_incremental')]
from models import build
sys.path.insert(0,str(ROOT/'DCA_v3_P9_staged_v1'))
from analyze_cohort import rank_threshold

def measure(fn,warmup=5,repeats=30):
 for _ in range(warmup):fn()
 a=[]
 for _ in range(repeats):
  t=time.perf_counter_ns();fn();a.append((time.perf_counter_ns()-t)/1e6)
 return {'warmup':warmup,'repeats':repeats,'median_ms':float(np.median(a)),'p95_ms':float(np.quantile(a,.95)),'mean_ms':float(np.mean(a))}

def main():
 torch.set_num_threads(3); c=json.loads((ROOT/'DCA_v3_P9_staged_v1/cohorts.json').read_text())[0]; cp=torch.load(c['base'],map_location='cpu',weights_only=False); data=Path(c['data']); stats=np.load(data/'stat_raw.npy',mmap_mode='r'); seq=np.load(data/'sequence.npy',mmap_mode='r'); ix=np.load(Path(c['cache'])/'validation/array_index.npy',mmap_mode='r')[:32]; scaler=joblib.load(data/'base_scaler.joblib'); x=torch.tensor(scaler.transform(np.asarray(stats[ix],dtype=np.float32)).astype(np.float32)); s=torch.tensor(np.asarray(seq[ix],dtype=np.float32).reshape(-1,16,32).mean(axis=2)/255.)
 model=build(stats.shape[1],cp['config'],device='cpu',base_state=cp['model']);model.eval(); weights=torch.load(Path(c['output'])/'classifier_state_stage4.pt',map_location='cpu',weights_only=False)['weights']['balanced_ridge'].numpy(); z=np.load(ROOT/'DCA_v3_P9_staged_v1/analysis/cohort000/C1_RETAINED_REFERENCE_FEATURES.npy'); G=None; previous=None
 for stage in range(5):
  state=torch.load(Path(c['output'])/f'classifier_state_stage{stage}.pt',map_location='cpu',weights_only=False); ug,ub,counts=state['states']['ordinary_ridge']; G=ug/counts[0] if stage==0 else G+(ug-previous)/counts[-1]; previous=ug.clone()
 C=(ub/counts[None,:]).numpy(); G=G.numpy(); reg=max(.01*float(np.trace(G))/len(G),1e-8); raw=G+reg*np.eye(len(G))
 def encode(batch):
  with torch.inference_mode(): return model.left_tower(x[:batch]),model.right_tower(s[:batch])
 def alarm():
  with torch.inference_mode():
   a,b=encode(1); v=torch.nn.functional.normalize(torch.cat([a,b],1).double(),dim=1).numpy(); score=np.column_stack([v,np.ones(len(v))])@weights;return (score[:,1:]-score[:,[0]]).max(1)
 result={'platform':platform.platform(),'processor':'Intel Xeon E5-2697 v4 @ 2.30GHz','device':'CPU','torch_threads':3,'blas_threads':1,'input':'32 preprocessed actual validation flow records; preprocessing and IO excluded','clock':'perf_counter_ns; synchronous CPU','encoder_batch1':measure(lambda:encode(1)), 'encoder_batch32':measure(lambda:encode(32)), 'alarm_batch1':measure(alarm), 'ridge_solve_stage4':measure(lambda:np.linalg.solve(raw,C),warmup=2,repeats=10), 'd3_recalibration_1024':measure(lambda:[rank_threshold(v,.001/5) for v in (z@weights[:,1:]-(z@weights[:,[0]])).T]), 'reference_bytes':int(z.nbytes),'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'peak_rss_scope':'entire benchmark process including loaded model, runtime and arrays; not isolated inference'}
 result['encoder_batch32']['flows_per_second']=32/(result['encoder_batch32']['median_ms']/1000)
 (OUT/'cpu_benchmark.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
