from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parent
new=pd.read_csv(P/'reference_sensitivity_rows.csv');new=new[(new['size']==1024)&new.alarm.isin(['D0','D3'])].copy();new['access']='C1';old=pd.read_csv(ROOT/'PAPER_FIGURE_REVISION_v3/source_evidence/results/R07_OPERATIONAL_ONLY.csv');old=old[(old.alarm.isin(['D0','D3']))&(old.access=='C1')&(old.stage>0)];keys=['dataset','sequence','seed','variant','draw','stage','target_fpr','alarm','access'];m=new.merge(old,on=keys,validate='one_to_one');fields=[('false_positives','false_positives'),('actual_fpr','actual_fpr'),('novel_macro_tpr','novel_macro_tpr'),('novel_micro_tpr','novel_micro_tpr'),('gated_macro_f1','end_to_end_macro_f1')];summary=[]
for a,b in fields:
 x=m[a+'_x'] if a==b else m[a];y=m[b+'_y'] if a==b else m[b];diff=(x-y).abs();summary.append({'metric':a,'matched_rows':len(m),'valid':int(diff.notna().sum()),'max_abs_difference':float(diff.max()),'failures_above_1e-10':int((diff>1e-10).sum())})
report=pd.DataFrame(summary);report.to_csv(P/'baseline_1024_validation.csv',index=False);print(report.to_string(index=False));assert report['failures_above_1e-10'].eq(0).all()
