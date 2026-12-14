import argparse,json,time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from solution import Solution
p=argparse.ArgumentParser();p.add_argument('--start',type=int,required=True);p.add_argument('--end',type=int,required=True);p.add_argument('--out',required=True);a=p.parse_args()
tr=pd.read_csv('train.csv');te=pd.read_csv('test_public.csv').iloc[a.start:a.end]
s=Solution();t=time.perf_counter();s.fit(tr.drop(columns=['label','id']),tr.label.to_numpy());train_s=time.perf_counter()-t
X=te.drop(columns=['label','id']); probs=[];preds=[];t=time.perf_counter()
with ThreadPoolExecutor(max_workers=10) as pool:
 for start in range(0,len(X),500):
  batch=X.iloc[start:start+500].to_dict('records');fs=[pool.submit(s.forward,x) for x in batch]
  for f in fs:
   r=f.result();probs.append(r['probability']);preds.append(r['prediction'])
test_s=time.perf_counter()-t
with open(a.out,'w') as f:json.dump({'start':a.start,'end':a.end,'train_s':train_s,'test_s':test_s,'probabilities':probs,'predictions':preds},f)
print(json.dumps({'start':a.start,'end':a.end,'train_s':round(train_s,3),'test_s':round(test_s,3)}))
