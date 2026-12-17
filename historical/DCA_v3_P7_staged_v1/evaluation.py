"""Global multiclass predictions and offline validation-group alarm diagnostics."""
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,f1_score,confusion_matrix

def avg(v):return float(np.mean(v)) if len(v) else None
def evaluate(y,s,classes,cal):
 p=s.argmax(1);n=s.shape[1];pr,re,f1,support=precision_recall_fscore_support(y,p,labels=list(range(n)),zero_division=0);novel=list(range(2,n));m=dict(global_macro_f1=float(f1.mean()),novel_macro_f1=float(f1[2:].mean()) if novel else None,novel_macro_recall=float(re[2:].mean()) if novel else None,benign_fpr=float((p[y==0]!=0).mean()),binary_attack_recall=float((p[y>0]!=0).mean()),classwise=[dict(label=c,name=classes[c],precision=float(pr[c]),recall=float(re[c]),f1=float(f1[c]),true_count=int(support[c]),predicted_count=int((p==c).sum())) for c in range(n)],confusion_matrix=confusion_matrix(y,p,labels=list(range(n))).tolist())
 alarm=s[:,1:].max(1)-s[:,0];held=~cal;ops=[]
 for target in [.01,.001]:
  threshold=float(np.quantile(alarm[(y==0)&cal],1-target,method='higher'));det=alarm>threshold;attack=(y>0)&held;new=(y>=2)&held;per=[dict(label=c,name=classes[c],count=int(((y==c)&held).sum()),binary_alarm_tpr=avg(det[(y==c)&held]),correct_class_recall=avg(p[(y==c)&held]==c)) for c in range(1,n)]
  ops.append(dict(target_fpr=target,threshold=threshold,actual_heldout_fpr=avg(det[(y==0)&held]),benign_count=int(((y==0)&held).sum()),calibration_benign_count=int(((y==0)&cal).sum()),attack_count=int(attack.sum()),novel_attack_count=int(new.sum()),overall_attack_tpr=avg(det[attack]),base_attack_tpr=avg(det[(y==1)&held]),novel_micro_tpr=float(det[new].mean()) if new.any() else None,novel_macro_tpr=avg([v['binary_alarm_tpr'] for v in per[1:] if v['binary_alarm_tpr'] is not None]) if novel else None,per_attack=per,scope='OFFLINE_VALIDATION_GROUP_CALIBRATION_AND_HELDOUT_NOT_TEST',alarm_definition='max attack score - BENIGN score > fixed calibration quantile'))
 return m,ops
