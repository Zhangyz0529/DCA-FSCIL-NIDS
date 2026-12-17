"""Read-only P9 evidence access, atomic acceptance outputs; never load final test arrays."""
import json,hashlib,os,time
from pathlib import Path
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent.parent
A=Path(__file__).resolve().parent

def js(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def tensor_sha(t):
 a=t.detach().cpu().contiguous().numpy();return hashlib.sha256(str((a.shape,str(a.dtype))).encode()+a.tobytes()).hexdigest()
def save(p,obj):
 p=Path(p);tmp=p.with_name(p.name+'.acceptance.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)));tmp.replace(p)
def csv(p,rows):
 p=Path(p);df=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows);tmp=p.with_name(p.name+'.acceptance.tmp');df.to_csv(tmp,index=False);tmp.replace(p)
def tags(c):return {k:c[k] for k in ['dataset','sequence','variant','seed','draw']}
def metadata(c):
 f=pd.read_csv(Path(c['data'])/'manifest.csv',usecols=['array_index','sample_id','label','partition','split_group_id'],dtype={'sample_id':str,'split_group_id':str});return f[f.partition=='validation'].set_index('array_index')
