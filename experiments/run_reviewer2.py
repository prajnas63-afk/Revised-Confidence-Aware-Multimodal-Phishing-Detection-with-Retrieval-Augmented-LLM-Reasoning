import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
Path("results/new").mkdir(parents=True,exist_ok=True)
import sys,re,json,hashlib,ipaddress
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.features.feature_pipeline import build_feature_matrix
D=pd.read_csv(str(Path(__file__).resolve().parents[1]/'data'/'combined_dataset.csv'));X,y=build_feature_matrix(D,verbose=False)
def group(r):
 u=r['url'];t=r['text']
 if isinstance(u,str) and u.strip():
  try:
   host=(urlsplit(u if '://' in u else 'http://'+u).hostname or '').lower()
   parts=host.split('.')
   # hostname grouping is conservative when public suffix unavailable; 2 labels may merge unrelated co.uk
   return 'domain:'+('.'.join(parts[-2:]) if len(parts)>1 else host)
  except Exception:pass
 if isinstance(t,str) and t.strip():
  normalized=re.sub(r'https?://\S+',' URL ',t.lower())
  normalized=re.sub(r'\d+','0',normalized)
  normalized=re.sub(r'\s+',' ',normalized).strip()
  return 'text:'+hashlib.sha256(normalized.encode()).hexdigest()[:20]
 return 'unavailable:'+str(r['id'])
groups=np.array([group(r) for _,r in D.iterrows()]);
print('n',len(D),'groups',len(set(groups)),'class',np.bincount(y),'domain groups',sum(g.startswith('domain:') for g in set(groups)))
ri,rj=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
sg=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
folds=list(sg.split(X,y,groups));
print('folds',[(len(te),np.bincount(y[te],minlength=2).tolist()) for tr,te in folds]);
# use the first fold, fixed in advance; no test-label-based fold selection
tr,te=folds[0]
def run(a,b):
 out={}
 for name,clf in [('RandomForest',RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=-1)),('LogisticRegression',LogisticRegression(C=5,class_weight='balanced',max_iter=500,random_state=42))]:
  model=Pipeline([('s',StandardScaler()),('c',clf)]);model.fit(X[a],y[a]);pred=model.predict(X[b]);prob=model.predict_proba(X[b])[:,1]
  out[name]={'accuracy':accuracy_score(y[b],pred),'precision':precision_score(y[b],pred,zero_division=0),'recall':recall_score(y[b],pred,zero_division=0),'f1':f1_score(y[b],pred,zero_division=0),'auc':roc_auc_score(y[b],prob) if len(np.unique(y[b]))==2 else None,'confusion_matrix':confusion_matrix(y[b],pred,labels=[0,1]).tolist()}
 return out
results={'dataset':{'n':len(D),'class_counts':np.bincount(y).tolist(),'source_label_counts':pd.crosstab(D.source,D.label).to_dict(),'group_count':len(set(groups)),'image_path_nonmissing':int(D.image_path.notna().sum())},'random':{'train':len(ri),'test':len(rj),'test_labels':np.bincount(y[rj]).tolist(),'overlap_groups':len(set(groups[ri])&set(groups[rj])),'metrics':run(ri,rj)},'group_aware':{'train':len(tr),'test':len(te),'test_labels':np.bincount(y[te]).tolist(),'overlap_groups':len(set(groups[tr])&set(groups[te])),'metrics':run(tr,te)}}
# all folds metrics
results['group_cv']={}
for name in ['RandomForest','LogisticRegression']:
 vals=[]
 for a,b in folds:
  if len(np.unique(y[b]))<2:continue
  vals.append(run(a,b)[name])
 results['group_cv'][name]={'evaluated_folds':len(vals),'f1_mean':float(np.mean([v['f1'] for v in vals])),'f1_std':float(np.std([v['f1'] for v in vals])),'fold_f1':[v['f1'] for v in vals]}
p='results/new/reviewer1_comment2_results.json';Path(p).write_text(json.dumps(results,indent=2,default=str));print(json.dumps(results,indent=2,default=str))
