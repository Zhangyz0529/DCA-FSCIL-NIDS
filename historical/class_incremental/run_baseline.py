"""Fixed-representation continual baseline with audited data access and global evaluation."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'continual_datasets' / 'CIC_IDS'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


class Access:
    def __init__(self, data, config, log):
        self.config, self.log = config, log
        self.frame = pd.read_csv(data / 'manifest.csv', usecols=['array_index','sample_id','label','partition','split_group_id'], dtype={'sample_id':str,'label':str,'partition':str,'split_group_id':str})
        self.shots = pd.read_csv(data / 'fixed_5shot.csv', usecols=['array_index','sample_id','label','partition'])
        self.stats = np.load(data/'stat_raw.npy', mmap_mode='r')
        self.seqs = np.load(data/'sequence.npy', mmap_mode='r')
        self.scaler = joblib.load(data/'base_scaler.joblib')
        self.classes = config['classes']
        if len(self.frame) != len(self.stats) or len(self.stats) != len(self.seqs):
            raise ValueError('Manifest and array sizes differ')
        if not np.array_equal(self.frame.array_index.to_numpy(), np.arange(len(self.frame))):
            raise ValueError('Array order does not match manifest')
        fit = pd.read_csv(data/'scaler_fit_ids.csv', usecols=['sample_id','array_index','label'])
        base = self.frame[(self.frame.partition=='train') & self.frame.label.isin(self.classes[:2])]
        if not np.array_equal(fit.array_index.to_numpy(), base.array_index.to_numpy()) or not np.array_equal(fit.sample_id.to_numpy(), base.sample_id.to_numpy()):
            raise ValueError('Scaler fit IDs do not match permitted base training samples')
        if int(self.scaler.n_samples_seen_) != len(base):
            raise ValueError('Scaler fit count differs')
        if self.shots.sample_id.duplicated().any():
            raise ValueError('Duplicate fixed shot ID')
        joined = self.shots.merge(self.frame, on=['array_index','sample_id','label','partition'], validate='one_to_one')
        for c in self.classes[2:]:
            x = joined[(joined.label==c) & (joined.partition=='train')]
            if len(x) != config['incremental_shots']:
                raise ValueError('Invalid shot selection: '+c)
        self.current_stage = -1

    def advance(self, stage):
        if stage != self.current_stage+1:
            raise ValueError('Stages must be visited once in order')
        self.current_stage = stage

    def training(self):
        stage=self.current_stage
        if stage == 0:
            rows=self.frame[(self.frame.partition=='train') & self.frame.label.isin(self.classes[:2])]
        elif 1 <= stage <= len(self.classes)-2:
            c=self.classes[stage+1]
            ids=self.shots.loc[self.shots.label==c,'array_index']
            rows=self.frame[self.frame.array_index.isin(ids)]
            if len(rows)!=5 or set(rows.label)!={c} or set(rows.partition)!={'train'}:
                raise ValueError('Invalid current-task training samples')
        else:
            raise ValueError('Invalid stage')
        self.log.write(json.dumps({'stage':stage,'kind':'train','sample_count':len(rows),'sample_ids_sha256':hashlib.sha256('\n'.join(sorted(rows.sample_id)).encode()).hexdigest(),'classes':sorted(rows.label.unique().tolist())})+'\n');self.log.flush()
        return rows

    def testing(self):
        seen=self.classes[:self.current_stage+2]
        rows=self.frame[(self.frame.partition=='test') & self.frame.label.isin(seen)]
        if set(rows.label)!=set(seen): raise ValueError('Missing test class')
        return rows

    def batches(self, rows, batch_size, shuffle=False, seed=0):
        order=np.arange(len(rows))
        if shuffle: np.random.default_rng(seed).shuffle(order)
        idx=rows.array_index.to_numpy(); labels=rows.label.to_numpy()
        for start in range(0,len(order),batch_size):
            use=order[start:start+batch_size]; ix=idx[use]
            st=self.scaler.transform(np.asarray(self.stats[ix],dtype=np.float32)).astype(np.float32)
            # Sequence tower uses 16 fixed contiguous byte-position means; this is a simple baseline.
            seq=np.asarray(self.seqs[ix],dtype=np.float32).reshape(-1,16,32).mean(axis=2)/255.0
            y=np.array([self.classes.index(c) for c in labels[use]],dtype=np.int64)
            yield torch.from_numpy(st),torch.from_numpy(seq),torch.from_numpy(y),ix


class Model(nn.Module):
    def __init__(self, stat_dim, dim):
        super().__init__()
        self.stat=nn.Sequential(nn.Linear(stat_dim,64),nn.ReLU(),nn.Linear(64,dim//2),nn.ReLU())
        self.seq=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,dim//2),nn.ReLU())
        self.head=nn.Linear(dim,2)
    def features(self,st,seq):
        return F.normalize(torch.cat((self.stat(st),self.seq(seq)),dim=1),dim=1)
    def forward(self,st,seq): return self.head(self.features(st,seq))


def state_hash(model, prototypes, counts):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    h.update(prototypes.detach().cpu().numpy().tobytes());h.update(json.dumps(counts,sort_keys=True).encode())
    return h.hexdigest()


def evaluate(access, model, prototypes, counts, stage, output, batch_size, device):
    before=state_hash(model,prototypes,counts); model.eval(); rows=access.testing(); all_y=[];all_pred=[];all_ix=[]
    with torch.no_grad():
        for st,seq,y,ix in access.batches(rows,batch_size):
            z=model.features(st.to(device),seq.to(device)); logits=-torch.cdist(z,prototypes.to(device)).square()
            if logits.shape[1]!=stage+2: raise AssertionError('Wrong candidate count')
            all_y.append(y.numpy());all_pred.append(logits.argmax(1).cpu().numpy());all_ix.append(ix)
    if state_hash(model,prototypes,counts)!=before: raise AssertionError('Evaluation changed protected state')
    y=np.concatenate(all_y);pred=np.concatenate(all_pred);ix=np.concatenate(all_ix);classes=access.classes[:stage+2];labels=list(range(len(classes)))
    cm=confusion_matrix(y,pred,labels=labels)
    result={'stage':stage,'classes':classes,'macro_f1':f1_score(y,pred,labels=labels,average='macro',zero_division=0),'weighted_f1':f1_score(y,pred,labels=labels,average='weighted',zero_division=0),'accuracy':accuracy_score(y,pred),'classification':classification_report(y,pred,labels=labels,target_names=classes,output_dict=True,zero_division=0),'benign_to_attack':float((pred[y==0]!=0).mean()),'attack_to_benign':float((pred[y!=0]==0).mean()),'task_recall':{classes[j]:float((pred[y==j]==j).mean()) for j in labels},'confusion_matrix':cm.tolist(),'zero_division':0}
    np.savez_compressed(output/f'predictions_stage{stage}.npz',array_index=ix,true=y,pred=pred)
    (output/f'metrics_stage{stage}.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=DATA);p.add_argument('--output',type=Path,required=True);p.add_argument('--config',type=Path,default=HERE/'protocol.json');p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=4);args=p.parse_args()
    config=json.loads(args.config.read_text());args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads);seed=config['initialization_seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.use_deterministic_algorithms(True)
    device=torch.device(args.device)
    provenance={'config':config,'input_hashes':{name:sha256(args.data/name) for name in ['manifest.csv','fixed_5shot.csv','stat_raw.npy','sequence.npy','base_scaler.joblib','scaler_fit_ids.csv','report.json']},'source_sha256':sha256(Path(__file__)),'torch_version':torch.__version__,'numpy_version':np.__version__,'device':str(device)}
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    with (args.output/'access.jsonl').open('w') as log:
        access=Access(args.data,config,log);model=Model(access.stats.shape[1],config['representation_dim']).to(device);optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate']);batch=config['batch_size'];access.advance(0);base=access.training()
        for epoch in range(config['base_epochs']):
            model.train();losses=[]
            for st,seq,y,_ in access.batches(base,batch,shuffle=True,seed=seed+epoch):
                optimizer.zero_grad();loss=F.cross_entropy(model(st.to(device),seq.to(device)),y.to(device));loss.backward();optimizer.step();losses.append(loss.item())
            print('base epoch',epoch,'mean batch loss',float(np.mean(losses)),flush=True)
        model.eval()
        for param in model.parameters():param.requires_grad_(False)
        prototypes=[];counts=[];results=[]
        for stage in range(len(config['classes'])-1):
            if stage>0: access.advance(stage);rows=access.training()
            else: rows=base
            sums=torch.zeros((2 if stage==0 else 1,config['representation_dim']),dtype=torch.float64); nums=[0]*len(sums)
            with torch.no_grad():
                for st,seq,y,_ in access.batches(rows,batch):
                    z=model.features(st.to(device),seq.to(device)).cpu().double()
                    for k,category in enumerate(range(2) if stage==0 else [stage+1]):
                        selected=z[y==category];sums[k]+=selected.sum(0);nums[k]+=len(selected)
            if min(nums)<=0:raise AssertionError('Empty prototype')
            prototypes.extend([(sums[i]/nums[i]).float() for i in range(len(nums))]);counts.extend(nums)
            proto=torch.stack(prototypes)
            checkpoint={'stage':stage,'config':config,'model':model.state_dict(),'prototypes':proto,'counts':counts.copy()}
            path=args.output/f'checkpoint_stage{stage}.pt';torch.save(checkpoint,path)
            loaded=torch.load(path,map_location='cpu');recovered=Model(access.stats.shape[1],config['representation_dim']);recovered.load_state_dict(loaded['model']);recovered.eval()
            if state_hash(model,proto,counts)!=state_hash(recovered,loaded['prototypes'],loaded['counts']):raise AssertionError('Checkpoint restore differs')
            results.append(evaluate(access,model,proto,counts,stage,args.output,batch,device))
            print('stage',stage,'macro_f1',results[-1]['macro_f1'],flush=True)
        matrix=[[r['task_recall'].get(c,None) for c in config['classes']] for r in results]
        (args.output/'task_recall_matrix.json').write_text(json.dumps({'definition':'per-class recall after prediction over all seen classes','classes':config['classes'],'matrix':matrix},indent=2)+'\n')
        (args.output/'COMPLETE.json').write_text(json.dumps({'status':'complete','stages':len(results),'prototype_bytes':int(proto.nelement()*proto.element_size()),'count_bytes':len(counts)*8},indent=2)+'\n')

if __name__=='__main__': main()
