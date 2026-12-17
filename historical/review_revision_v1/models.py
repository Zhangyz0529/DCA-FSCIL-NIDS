"""Controlled variants of the original dual tower; no external-method claims."""
import sys
from pathlib import Path
import torch
from torch import nn
H=Path(__file__).resolve().parent;sys.path[:0]=[str(H.parent),str(H.parent/'class_incremental')]
from universal_model import UniversalDSTANet
from comparison_models import ComparisonEngine
METHODS=['frozen','bottleneck','matched_bottleneck','dual_ce','dual_full','shared','uniform','finetune','lora']
class LoRALinear(nn.Module):
 def __init__(self,base,rank=8):
  super().__init__();self.base=base;self.rank=rank;self.a=nn.Parameter(torch.empty(rank,base.in_features));self.b=nn.Parameter(torch.zeros(base.out_features,rank));nn.init.kaiming_uniform_(self.a,a=5**.5)
  for p in base.parameters():p.requires_grad_(False)
 def forward(self,x):return self.base(x)+(x@self.a.T@self.b.T)/self.rank

def build(stat_dim,cfg,method='dual_ce',tasks=1,device='cpu',base_state=None):
 m=UniversalDSTANet(stat_dim=stat_dim,embed_dim=cfg['embed_dim'],enc_type='local_global')
 if method in ['bottleneck','matched_bottleneck','uniform']:
  m.fusion_block=ComparisonEngine(cfg['embed_dim'],variant=method if method!='uniform' else 'dual',routing='uniform' if method=='uniform' else 'softmax')
 if base_state is not None:m.load_state_dict(base_state)
 if method=='lora':m.projection_head[-1]=LoRALinear(m.projection_head[-1],8)
 m.to(device)
 for _ in range(tasks-1):m.fusion_block.add_new_task_experts(torch.device(device))
 return m

def configure(m,method,stage):
 if method in ['frozen','lora','finetune','shared']:expand=False
 else:expand=True
 for p in m.parameters():p.requires_grad_(False)
 if method=='finetune':
  for p in m.parameters():p.requires_grad_(True)
 elif method=='lora':m.projection_head[-1].a.requires_grad_(True);m.projection_head[-1].b.requires_grad_(True)
 elif method!='frozen':
  for name,p in m.named_parameters():
   shared=name.startswith(('modality_attention.','projection_head.','fusion_block.router.'))
   expert=name.startswith((f'fusion_block.se_experts.{stage if expand else 0}.',f'fusion_block.dst_experts.{stage if expand else 0}.'))
   if shared or expert:p.requires_grad_(True)
  if method in ['uniform','shared']:
   for p in m.fusion_block.router.parameters():p.requires_grad_(False)
 m.eval() # ALL BatchNorm statistics fixed, including new experts; no Dropout.
 return [p for p in m.parameters() if p.requires_grad]

def from_towers(m,stat,seq):
 import torch.nn.functional as F
 clean=m.fusion_block(seq);w=m.modality_attention(torch.cat([stat,clean],1));return F.normalize(m.projection_head(torch.cat([stat*w[:,0:1],clean*w[:,1:2]],1)),dim=1)

def squared_distance(z,p):return (z.double()[:,None]-p.double()[None]).square().sum(-1)

def ewc_penalty(m,fisher,refs):
 out=next(m.parameters()).new_zeros(())
 for name,p in m.named_parameters():
  if not p.requires_grad or name not in fisher:continue
  old=refs[name];slices=tuple(slice(0,n) for n in old.shape);assert len(p.shape)==len(old.shape) and all(a>=b for a,b in zip(p.shape,old.shape));out=out+(fisher[name].to(p)*((p[slices]-old.to(p))**2)).sum()
 return out

def stable_scl(z,tau=.1):
 import torch.nn.functional as F
 if len(z)<2:return z.sum()*0
 logits=F.normalize(z,dim=1)@F.normalize(z,dim=1).T/tau;mask=~torch.eye(len(z),dtype=torch.bool,device=z.device);logp=logits-torch.logsumexp(logits.masked_fill(~mask,float('-inf')),1,keepdim=True);return -logp[mask].mean()


def expand_paired(m,seed,stage):
 """New experts have paired seeds; common router rows independent of variant."""
 device=next(m.parameters()).device;torch.manual_seed(seed+10000*stage);torch.cuda.manual_seed_all(seed+10000*stage);assert m.fusion_block.num_tasks==stage;m.fusion_block.add_new_task_experts(device);inherited=m.fusion_block.router[2];old_rows=2*stage;torch.manual_seed(seed+20000*stage);torch.cuda.manual_seed_all(seed+20000*stage);replacement=nn.Linear(m.embed_dim//4,2*(stage+1)).to(device)
 with torch.no_grad():replacement.weight[:old_rows].copy_(inherited.weight[:old_rows]);replacement.bias[:old_rows].copy_(inherited.bias[:old_rows])
 m.fusion_block.router[2]=replacement
