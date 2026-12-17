"""DCA architecture experiment under fixed-budget class-incremental protocol.

Old prototypes remain frozen in their historical feature spaces. Router and projection
updates may cause drift; this is a diagnostic, not a prototype-alignment solution.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from run_baseline import Access, sha256

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from universal_model import UniversalDSTANet


def batches(access, rows, size, device, shuffle=False, seed=0):
    order=np.arange(len(rows))
    if shuffle:np.random.default_rng(seed).shuffle(order)
    indices=rows.array_index.to_numpy();labels=rows.label.to_numpy()
    for pos in range(0,len(order),size):
        use=order[pos:pos+size];ix=indices[use]
        x=access.scaler.transform(np.asarray(access.stats[ix],dtype=np.float32)).astype(np.float32)
        s=np.asarray(access.seqs[ix],dtype=np.int64)
        y=np.array([access.classes.index(v) for v in labels[use]],dtype=np.int64)
        yield torch.from_numpy(x).to(device),torch.from_numpy(s).to(device),torch.from_numpy(y).to(device),ix


def loo(z, history):
    cur=(z.sum(0,keepdim=True)-z)/(len(z)-1)
    old=(z[:,None,:]-history[None,:,:]).square().sum(-1)
    new=(z-cur).square().sum(-1,keepdim=True)
    return F.cross_entropy(-10*torch.cat([old,new],dim=1),torch.full((len(z),),len(history),device=z.device,dtype=torch.long))


def features(model,x,s):return model(x,s)


def infer(access,model,proto,stage,output,batch,device):
    model.eval();rows=access.testing();ys=[];preds=[];ids=[]
    before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};p_before=proto.detach().cpu().clone()
    with torch.inference_mode():
        for x,s,y,ix in batches(access,rows,batch,device):
            z=features(model,x,s);logits=-torch.cdist(z,proto).square();assert logits.shape[1]==stage+2
            ys.append(y.cpu().numpy());preds.append(logits.argmax(1).cpu().numpy());ids.append(ix)
    assert all(torch.equal(before[k],v.detach().cpu()) for k,v in model.state_dict().items()) and torch.equal(p_before,proto.cpu())
    y=np.concatenate(ys);pred=np.concatenate(preds);ids=np.concatenate(ids);cls=access.classes[:stage+2];lab=list(range(len(cls)))
    metrics={'classes':cls,'macro_f1':f1_score(y,pred,labels=lab,average='macro',zero_division=0),'weighted_f1':f1_score(y,pred,labels=lab,average='weighted',zero_division=0),'accuracy':accuracy_score(y,pred),'confusion_matrix':confusion_matrix(y,pred,labels=lab).tolist(),'classification':classification_report(y,pred,labels=lab,target_names=cls,output_dict=True,zero_division=0),'task_recall':{cls[j]:float((pred[y==j]==j).mean()) for j in lab},'benign_to_attack':float((pred[y==0]!=0).mean()),'attack_to_benign':float((pred[y!=0]==0).mean())}
    np.savez_compressed(output/f'predictions_stage{stage}.npz',array_index=ids,true=y,pred=pred)
    (output/f'metrics_stage{stage}.json').write_text(json.dumps(metrics,indent=2)+'\n');return metrics


def freeze_backbone(model):
    for p in model.left_tower.parameters():p.requires_grad_(False)
    for p in model.right_tower.parameters():p.requires_grad_(False)
    model.left_tower.eval();model.right_tower.eval()
    for m in list(model.fusion_block.se_experts)[:-1]+list(model.fusion_block.dst_experts)[:-1]:m.eval()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=512);p.add_argument('--embed-dim',type=int,default=64);p.add_argument('--base-epochs',type=int,default=1);p.add_argument('--incremental-epochs',type=int,default=40);p.add_argument('--seed',type=int,default=2026);p.add_argument('--threads',type=int,default=8);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(args.threads);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    device=torch.device(args.device);config=json.loads((HERE/'protocol.json').read_text());config.update({'model':'original universal_model.UniversalDSTANet LocalGlobal','embed_dim':args.embed_dim,'base_epochs':args.base_epochs,'batch_size':args.batch_size,'initialization_seed':args.seed,'incremental_epochs':args.incremental_epochs,'incremental_loss':'leave-one-out prototype cross entropy, 10x distance logits','incremental_optimizer':'Adam lr=0.001','ewc':'not enabled in this initial run','scl':'not enabled in this initial run','ib_penalty':'not enabled in this initial run','historical_prototype_policy':'persistent frozen prototypes, no correction; representation drift is possible','router':'ordinary softmax','device':str(device)})
    data=HERE.parent/'continual_datasets/CIC_IDS';baseline_prov=json.loads((HERE/'runs/cic_ids_seq_b_seed2026/provenance.json').read_text());
    for name,expected in baseline_prov['input_hashes'].items():
        if sha256(data/name)!=expected:raise ValueError('Input hash mismatch: '+name)
    prov={'config':config,'source_sha256':sha256(Path(__file__)),'dca_model_sha256':sha256(HERE.parent/'universal_model.py'),'data_provenance_sha256':sha256(HERE/'runs/cic_ids_seq_b_seed2026/provenance.json'),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(device)};(args.output/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    with (args.output/'access.jsonl').open('w') as log:
        access=Access(data,config,log);access.advance(0);base=access.training();model=UniversalDSTANet(stat_dim=77,embed_dim=args.embed_dim,enc_type='local_global').to(device);head=nn.Linear(args.embed_dim,2).to(device);opt=torch.optim.Adam(list(model.parameters())+list(head.parameters()),lr=0.001);history=[]
        for epoch in range(args.base_epochs):
            model.train();head.train();loss_sum=0;n=0
            for x,s,y,_ in batches(access,base,args.batch_size,device,True,args.seed+epoch):
                opt.zero_grad();loss=F.cross_entropy(head(features(model,x,s)),y);loss.backward();opt.step();loss_sum+=float(loss.detach())*len(y);n+=len(y)
                if n%(args.batch_size*200)==0: print('epoch',epoch,'samples',n,'/',len(base),flush=True)
            print('base epoch',epoch,'mean loss',loss_sum/n,flush=True)
        model.eval();sums=torch.zeros(2,args.embed_dim,dtype=torch.float64,device=device);counts=[0,0]
        with torch.inference_mode():
            for x,s,y,_ in batches(access,base,args.batch_size,device):
                z=features(model,x,s).double()
                for k in range(2):sums[k]+=z[y==k].sum(0);counts[k]+=int((y==k).sum())
        proto=(sums/torch.tensor(counts,device=device)[:,None]).float();results=[];losses=[]
        for stage in range(len(config['classes'])-1):
            if stage:
                access.advance(stage);rows=access.training();model.fusion_block.add_new_task_experts(device);freeze_backbone(model);opt=torch.optim.Adam(filter(lambda p:p.requires_grad,model.parameters()),lr=0.001);x,s,y,_=next(batches(access,rows,5,device));assert len(y)==5 and torch.all(y==stage+1)
                for epoch in range(args.incremental_epochs):
                    model.train();freeze_backbone(model);opt.zero_grad();z=features(model,x,s);loss=loo(z,proto.detach());loss.backward();grad=sum(float(p.grad.norm()) for p in model.parameters() if p.requires_grad and p.grad is not None);assert np.isfinite(float(loss)) and grad>0;opt.step()
                model.eval()
                with torch.inference_mode():new=features(model,x,s).mean(0,keepdim=True)
                proto=torch.cat([proto,new],0);counts.append(5);losses.append({'stage':stage,'loss':float(loss.detach()),'gradient_norm_sum':grad})
            checkpoint={'stage':stage,'model':model.state_dict(),'prototypes':proto.detach().cpu(),'counts':counts.copy(),'config':config,'task_count':model.fusion_block.num_tasks};torch.save(checkpoint,args.output/f'checkpoint_stage{stage}.pt')
            results.append(infer(access,model,proto,stage,args.output,args.batch_size,device));print('stage',stage,'macro_f1',results[-1]['macro_f1'],flush=True)
            (args.output/'training_log.json').write_text(json.dumps(losses,indent=2)+'\n')
        (args.output/'task_recall_matrix.json').write_text(json.dumps({'classes':config['classes'],'matrix':[[r['task_recall'].get(c) for c in config['classes']] for r in results]},indent=2)+'\n');(args.output/'COMPLETE.json').write_text(json.dumps({'status':'complete','stages':len(results)})+'\n')
if __name__=='__main__':main()
