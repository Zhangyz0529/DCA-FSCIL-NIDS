"""Check packaged aggregate evidence without accessing model or raw inputs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
 d=pd.read_csv(ROOT/'results/sensitivity/reference_sensitivity_rows.csv')
 if len(d)!=16200:raise ValueError('reference rows != 16200')
 if d.groupby('dataset').cohort_id.nunique().to_dict()!={'CIC_IDS2017':90,'USTC':30}:raise ValueError('unexpected cohort counts')
 final=d[d.stage.eq(d.dataset.map({'CIC_IDS2017':4,'USTC':3}))].copy()
 final['finite_rate']=final.finite_thresholds/final.threshold_count
 keys=['dataset','alarm','target_fpr','size','seed']; metrics=['actual_fpr','novel_macro_tpr','novel_micro_tpr','gated_macro_f1','finite_rate','reference_bytes']
 computed=final.groupby(keys)[metrics].mean().reset_index()
 saved=pd.read_csv(ROOT/'results/sensitivity/reference_sensitivity_seed_blocks.csv')
 joined=computed.merge(saved,on=keys,validate='one_to_one',suffixes=('_computed','_saved'))
 if len(joined)!=len(computed) or len(joined)!=len(saved):raise ValueError('seed-block key mismatch')
 for m in metrics:
  if not np.allclose(joined[m+'_computed'],joined[m+'_saved'],atol=1e-10,rtol=1e-10):raise ValueError('seed blocks differ: '+m)
 ops=pd.read_csv(ROOT/'results/sensitivity/full_stage_operations_augmented.csv')
 if len(ops)!=4500 or ops.duplicated(['dataset','sequence','variant','seed','draw','stage','target_fpr','mode_key']).any():raise ValueError('operational count/key failure')
 if (ops.origin=='gate_bypassed_exploratory_replay').sum()!=96:raise ValueError('replay provenance count failure')
 validation=pd.read_csv(ROOT/'results/sensitivity/baseline_1024_validation.csv')
 if not (validation.matched_rows.eq(1752).all() and validation['failures_above_1e-10'].eq(0).all()):raise ValueError('baseline audit report unexpected')
 print(f'PASS: {len(d)} reference rows, {len(joined)} seed blocks, {len(ops)} operational rows, 96 replay rows; historical 1024 audit summary 1752')
 print('The 1752-item comparison is a saved audit summary; original predictions are not packaged and were not recomputed here.')
if __name__=='__main__':main()
