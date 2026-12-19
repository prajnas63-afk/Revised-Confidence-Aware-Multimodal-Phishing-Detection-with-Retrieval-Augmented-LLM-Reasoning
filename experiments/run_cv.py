import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
Path("results/new").mkdir(parents=True,exist_ok=True)
import sys, numpy as np,pandas as pd, sklearn,hashlib,json
from pathlib import Path
from sklearn.model_selection import train_test_split,StratifiedKFold
from sklearn.base import clone
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.features.feature_pipeline import build_feature_matrix
from src.models.classifiers import build_models
from src.eval.cross_validation import build_pipelines
out=Path('results/new'); D=pd.read_csv(str(Path(__file__).resolve().parents[1]/'data'/'combined_dataset.csv')); X,y=build_feature_matrix(D,verbose=False)
print('features',X.shape,'nonzero visual',np.count_nonzero(X[:,32:]),flush=True)
tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
rows=[]; held=[]; splits=[]; scores=pd.DataFrame({"row":te,"label":y[te]})
for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(X[tr],y[tr]),1):
 for i in tr[b]:splits.append({'row':i,'fold':fold})
for name,model in build_models().items():
 if name=='RandomForest':model.set_params(clf__n_jobs=2)
 for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(X[tr],y[tr]),1):
  m=clone(model).fit(X[tr[a]],y[tr[a]]); p=m.predict(X[tr[b]]); t=y[tr[b]]
  rows.append(dict(model=name,fold=fold,accuracy=accuracy_score(t,p),precision=precision_score(t,p),recall=recall_score(t,p),f1=f1_score(t,p)))
 m=clone(model).fit(X[tr],y[tr]);p=m.predict(X[te]);t=y[te];held.append(dict(model=name,accuracy=accuracy_score(t,p),precision=precision_score(t,p),recall=recall_score(t,p),f1=f1_score(t,p),auc=roc_auc_score(t,m.predict_proba(X[te])[:,1]),cm=confusion_matrix(t,p).tolist()))
 scores[name]=m.predict_proba(X[te])[:,1]; scores.to_csv(out/"heldout_scores.csv",index=False)
 print(name,rows[-1],flush=True)
 df=pd.DataFrame(rows);df.to_csv(out/'cv_folds.csv',index=False);s=df.groupby('model').agg(accuracy=('accuracy','mean'),precision=('precision','mean'),recall=('recall','mean'),f1=('f1','mean'),sd=('f1',lambda a:np.std(a,ddof=0)));s['upper_bound']=2*s.precision*s.recall/(s.precision+s.recall);assert (s.f1<=s.upper_bound+1e-12).all();s.to_csv(out/'cv_summary.csv');pd.DataFrame(held).to_csv(out/'heldout.csv',index=False)
pd.DataFrame(splits).to_csv(out/'cv_split_ids.csv',index=False);pd.DataFrame({'row':np.arange(len(y)),'partition':np.where(np.isin(np.arange(len(y)),tr),'train','test')}).to_csv(out/'random_split.csv',index=False)
print(s.to_string(),flush=True)
