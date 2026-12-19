import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
Path("results/new").mkdir(parents=True,exist_ok=True)
import sys,json,hashlib,re
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.features.feature_pipeline import build_feature_matrix
D=pd.read_csv(str(Path(__file__).resolve().parents[1]/'data'/'combined_dataset.csv')); X,y=build_feature_matrix(D,verbose=False)
def group(r):
 u=r['url'];t=r['text']
 if isinstance(u,str) and u.strip():
  try:
   h=(urlsplit(u if '://' in u else 'http://'+u).hostname or '').lower();parts=h.split('.')
   return 'domain:'+('.'.join(parts[-2:]) if len(parts)>1 else h)
  except Exception: pass
 if isinstance(t,str) and t.strip():
  norm=re.sub(r'https?://\S+',' URL ',t.lower());norm=re.sub(r'\d+','0',norm);norm=re.sub(r'\s+',' ',norm).strip()
  return 'text:'+hashlib.sha256(norm.encode()).hexdigest()[:20]
 return 'missing:'+str(r['id'])
g=np.array([group(r) for _,r in D.iterrows()]); ids=np.arange(len(y))
# first outer fold held out, then first inner fold calibration, no selection on test labels
outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
trainval,test=next(outer.split(X,y,g))
inner=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=73)
tr0,ca0=next(inner.split(X[trainval],y[trainval],g[trainval]));train=trainval[tr0];cal=trainval[ca0]
model=Pipeline([('s',StandardScaler()),('c',RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=-1))]);model.fit(X[train],y[train]);pc=model.predict_proba(X[cal])[:,1];pt=model.predict_proba(X[test])[:,1]
# Threshold-control MDP: each episode evaluates one proposed global threshold on calibration set only.
# Q-learning over finite actions (thresholds), state is fixed; gamma=0 (bandit special case).
# Reward = calibration F1; explore with epsilon-greedy; fixed seed.
thresholds=np.round(np.arange(.25,.751,.025),3);q=np.zeros(len(thresholds));counts=np.zeros(len(thresholds),dtype=int)
rng=np.random.default_rng(42);episodes=500;alpha=.15
for episode in range(episodes):
 epsilon=max(.05,1.0-episode/350)
 a=int(rng.integers(len(thresholds))) if rng.random()<epsilon else int(np.argmax(q))
 reward=f1_score(y[cal],(pc>=thresholds[a]).astype(int),zero_division=0)
 q[a]+=alpha*(reward-q[a]);counts[a]+=1
# deterministic selection by calibration F1 across actions, not by test set
cal_scores=np.array([f1_score(y[cal],(pc>=t).astype(int),zero_division=0) for t in thresholds])
grid_best=float(thresholds[np.argmax(cal_scores)])
# verify selected matches Q-learning converged action; otherwise document both
q_selected=float(thresholds[np.argmax(q)]);selected=q_selected
def metrics(p,truth,t):
 pred=(p>=t).astype(int)
 return dict(accuracy=float(accuracy_score(truth,pred)),precision=float(precision_score(truth,pred,zero_division=0)),recall=float(recall_score(truth,pred,zero_division=0)),f1=float(f1_score(truth,pred,zero_division=0)),auc=float(roc_auc_score(truth,p)),confusion_matrix=confusion_matrix(truth,pred,labels=[0,1]).tolist())
res={'warning':'New calibration-only threshold optimization experiment on Random Forest probabilities; NOT the original manuscript RL/agent implementation.','dataset_n':len(y),'groups':len(set(g)),'split':{'train':len(train),'calibration':len(cal),'test':len(test),'class_train':np.bincount(y[train],minlength=2).tolist(),'class_calibration':np.bincount(y[cal],minlength=2).tolist(),'class_test':np.bincount(y[test],minlength=2).tolist(),'overlap_train_cal':len(set(g[train])&set(g[cal])),'overlap_train_test':len(set(g[train])&set(g[test])),'overlap_cal_test':len(set(g[cal])&set(g[test]))},'thresholds':{'baseline':.5,'qlearning_argmax':q_selected,'calibration_grid_best_not_used':grid_best,'qlearning_episodes':episodes,'alpha':alpha,'gamma':0,'candidate_count':len(thresholds)},'calibration':{'fixed':metrics(pc,y[cal],.5),'optimized':metrics(pc,y[cal],selected)},'test':{'fixed':metrics(pt,y[test],.5),'optimized':metrics(pt,y[test],selected)},'threshold_grid':[{'threshold':float(t),'cal_f1':float(v),'q':float(q[i]),'visits':int(counts[i])} for i,(t,v) in enumerate(zip(thresholds,cal_scores))]}
Path('results/new/threshold_calibration_results.json').write_text(json.dumps(res,indent=2));pd.DataFrame([{'evaluation':part,'threshold_type':typ,'threshold':.5 if typ=='fixed' else selected,**m} for part in ('calibration','test') for typ,m in res[part].items()]).to_csv('results/new/threshold_calibration_metrics.csv',index=False)
print(json.dumps({k:v for k,v in res.items() if k!='threshold_grid'},indent=2))

for name,inds,prob in [("calibration",cal,pc),("test",test,pt)]:
 pd.DataFrame({"row":inds,"label":y[inds],"probability":prob}).to_csv("results/new/rf_"+name+"_scores.csv",index=False)
