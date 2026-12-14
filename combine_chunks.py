# -*- coding: utf-8 -*-
"""Combine four _eval_chunk_worker.py outputs into the full result.json."""
import hashlib,json,platform,time
from pathlib import Path
import numpy as np,pandas as pd

def auc_score(y,s):
    order=np.argsort(s,kind='mergesort');r=np.empty(len(s));r[order]=np.arange(1,len(s)+1)
    _,inv,cnt=np.unique(s,return_inverse=True,return_counts=True);avg=(np.bincount(inv,weights=r)/cnt)[inv]
    p=int((y==1).sum());n=len(y)-p
    return float((avg[y==1].sum()-p*(p+1)/2)/(p*n))

def main():
    test=pd.read_csv('test_public.csv');y=test.label.to_numpy();probs=np.empty(len(test));preds=np.empty(len(test),dtype=np.int8)
    train_times=[];test_times=[]
    for start in (0,10000,20000,30000):
        d=json.loads(Path('_chunk_{}.json'.format(start)).read_text(encoding='utf-8'))
        end=d['end'];probs[start:end]=d['probabilities'];preds[start:end]=d['predictions']
        train_times.append(d['train_s']);test_times.append(d['test_s'])
    auc=auc_score(y,probs);acc=float((preds==y).mean());train_s=float(np.mean(train_times));test_s=float(np.sum(test_times));lat=float(np.sqrt(train_s*test_s))
    result={'assignment':'ML2026-Assignment-3','evaluation':'full public set; four isolated 10,000-row chunks; 10 forward threads per chunk',
      'timestamp':time.strftime('%Y-%m-%dT%H:%M:%S'),'test_file':{'name':'test_public.csv','rows':len(test),'md5':hashlib.md5(Path('test_public.csv').read_bytes()).hexdigest()},
      'metrics':{'auc':round(auc,6),'accuracy':round(acc,6)},'training_time_s':round(train_s,3),'prediction_time_s':round(test_s,3),'latency_s':round(lat,3),
      'training_time_note':'mean of four deterministic identical training runs; chunked inference time summed',
      'code_sha256':{n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ('model.py','solution.py')},
      'python_version':platform.python_version(),'platform':platform.platform(),
      'chunk_runs':{'training_time_s':train_times,'prediction_time_s':test_times}}
    Path('result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
