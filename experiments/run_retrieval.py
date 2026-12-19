import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
Path("results/new").mkdir(parents=True,exist_ok=True)
import sys, re, hashlib, json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.features.feature_pipeline import build_feature_matrix, extract_url_features,extract_text_features,extract_image_features
sys.modules["sentence_transformers"] = None
sys.modules["faiss"] = None
from src.agent.detection_agent import PhishingAgent
print("imports done",flush=True)
from urllib.parse import urlsplit
D=pd.read_csv(str(Path(__file__).resolve().parents[1]/'data'/'combined_dataset.csv')).fillna(''); X,y=build_feature_matrix(D,verbose=False)
def group(r):
 u=r['url'];t=r['text']
 if isinstance(u,str) and u.strip():
  try:
   h=(urlsplit(u if '://' in u else 'http://'+u).hostname or '').lower();p=h.split('.');return 'domain:'+('.'.join(p[-2:]) if len(p)>1 else h)
  except Exception:pass
 if isinstance(t,str) and t.strip():
  norm=re.sub(r'https?://\S+',' URL ',t.lower());norm=re.sub(r'\d+','0',norm);norm=re.sub(r'\s+',' ',norm).strip()
  return 'text:'+hashlib.sha256(norm.encode()).hexdigest()[:20]
 return 'missing:'+str(r['id'])
g=np.array([group(r) for _,r in D.iterrows()]);outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
trainval,test=next(outer.split(X,y,g));inner=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=73)
tr0,ca0=next(inner.split(X[trainval],y[trainval],g[trainval]));train=trainval[tr0];cal=trainval[ca0]
model=Pipeline([('s',StandardScaler()),('c',RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42,n_jobs=2))]);model.fit(X[train],y[train])
print("model done",flush=True)
def norm_content(r):
 u=str(r['url']).strip().lower();t=str(r['text']).strip().lower();return re.sub(r'\s+',' ',u+' '+t).strip()
cal_test_hash={hashlib.sha256(norm_content(D.iloc[i]).encode()).hexdigest() for i in np.r_[cal,test] if norm_content(D.iloc[i])}
cal_test_groups=set(g[np.r_[cal,test]])
index_rows=[];seen=set();removed_exact=0;removed_empty=0;removed_group=0;removed_within=0
for i in train:
 row=D.iloc[i];s=norm_content(row)
 if not s:removed_empty+=1;continue
 h=hashlib.sha256(s.encode()).hexdigest()
 if g[i] in cal_test_groups:removed_group+=1;continue
 if h in cal_test_hash:removed_exact+=1;continue
 if h in seen:removed_within+=1;continue
 seen.add(h);index_rows.append(i)
texts=[(str(D.iloc[i]['url'])+' '+str(D.iloc[i]['text'])[:300]).strip() for i in index_rows]
vec=TfidfVectorizer(max_features=5000,ngram_range=(1,2)); mat=vec.fit_transform(texts);labels=y[index_rows]
class FrozenRag:
 def rag_score(self,url='',text=''):
  q=f'{url} {text[:200]}'.strip()
  if not q:return 0.0,[]
  sims=(vec.transform([q]) @ mat.T).toarray().ravel();idx=np.argsort(sims)[::-1][:5]
  ph=[j for j in idx if labels[j]==1]
  if not ph:return 0.1,[]
  return float(min(1.,sims[ph[0]]*(len(ph)/len(idx))*2)),[]
class NoRag:
 def rag_score(self,url='',text=''):return 0.0,[]
# Agent code computes weighted heuristic score plus RF; disable API and use identical frozen classifier.
agent_yes=PhishingAgent(api_key='DISABLED',rag=FrozenRag(),sklearn_model=model)
agent_no=PhishingAgent(api_key='DISABLED',rag=NoRag(),sklearn_model=model)
def score(ag,inds):
 out=[]
 for i in inds:
  r=D.iloc[i];out.append(ag._run_heuristics(str(r.url),str(r.text),'','').final_score)
 return np.array(out)
print("index done",flush=True)
t0=time.time();c_yes=score(agent_yes,cal);c_no=score(agent_no,cal)
print("calibration scored",flush=True)
shared_grid=np.round(np.arange(.05,.951,.01),3)
shared_objective=[(f1_score(y[cal],c_yes>=t)+f1_score(y[cal],c_no>=t))/2 for t in shared_grid]
print("frozen shared threshold",shared_grid[np.argmax(shared_objective)],flush=True)
p_yes=score(agent_yes,test);p_no=score(agent_no,test)
def metric(prob,threshold=.62):
 pred=(prob>=threshold).astype(int);truth=y[test]
 return dict(accuracy=float(accuracy_score(truth,pred)),precision=float(precision_score(truth,pred,zero_division=0)),recall=float(recall_score(truth,pred,zero_division=0)),f1=float(f1_score(truth,pred,zero_division=0)),roc_auc=float(roc_auc_score(truth,prob)),false_positive=int(((pred==1)&(truth==0)).sum()),false_negative=int(((pred==0)&(truth==1)).sum()),confusion_matrix=confusion_matrix(truth,pred,labels=[0,1]).tolist(),predicted_phishing=int(pred.sum()))
result={'description':'NEW leakage-controlled classifier+heuristics+TF-IDF RAG score ablation; no external LLM, no image content, no 24 curated entries; NOT full manuscript RAG/LLM ablation','dataset_size':len(D),'train':len(train),'calibration':len(cal),'test':len(test),'groups':len(set(g)),'train_test_group_overlap':len(set(g[train])&set(g[test])),'train_cal_group_overlap':len(set(g[train])&set(g[cal])),'index_records':len(index_rows),'index_exclusions':{'empty':removed_empty,'exact_evaluation_overlap':removed_exact,'group_overlap':removed_group,'duplicate_within_index':removed_within},'index_exact_overlap_with_evaluation':len(seen&cal_test_hash),'retrieval_backend':'TF-IDF cosine, 1-2grams, max_features=5000','top_k':5,'threshold':.62,'with_rag':metric(p_yes),'without_rag':metric(p_no),'elapsed_seconds':time.time()-t0,'class_counts':{'train':np.bincount(y[train],minlength=2).tolist(),'cal':np.bincount(y[cal],minlength=2).tolist(),'test':np.bincount(y[test],minlength=2).tolist()}}
# Calibration-only thresholds, independently optimized for each arm (no test labels in selection).
threshold_grid=np.round(np.arange(0.05,0.951,0.01),3)
def choose_threshold(p):
 f=[f1_score(y[cal],(p>=t).astype(int),zero_division=0) for t in threshold_grid]
 return float(threshold_grid[int(np.argmax(f))]),float(max(f))
t_yes,cal_f1_yes=choose_threshold(c_yes);t_no,cal_f1_no=choose_threshold(c_no)
result['calibration_only_comparison']={'with_rag':{'selected_threshold':t_yes,'calibration_f1':cal_f1_yes,**metric(p_yes,t_yes)},'without_rag':{'selected_threshold':t_no,'calibration_f1':cal_f1_no,**metric(p_no,t_no)}}
result['calibration_only_comparison']['note']='Thresholds separately selected on calibration set for each arm, then frozen on identical test records; test labels never used for selection.'
Path('results/new/reproduced_rag_results.json').write_text(json.dumps(result,indent=2));pd.DataFrame([{'configuration':key,'protocol':'fixed_0.62',**result[key]} for key in ('with_rag','without_rag')]+[{'configuration':key,'protocol':'calibration_selected',**result['calibration_only_comparison'][key]} for key in ('with_rag','without_rag')]).to_csv('results/new/reproduced_rag_ablation.csv',index=False)
print(json.dumps(result,indent=2))
shared=np.array([(f1_score(y[cal],c_yes>=t)+f1_score(y[cal],c_no>=t))/2 for t in threshold_grid]); t=float(threshold_grid[np.argmax(shared)])
rows=[dict(configuration='with_retrieval',threshold=t,**metric(p_yes,t)),dict(configuration='without_retrieval',threshold=t,**metric(p_no,t))]
pd.DataFrame(rows).to_csv('results/new/shared_threshold.csv',index=False)
for name,inds,a,b in [('test',test,p_yes,p_no),('calibration',cal,c_yes,c_no)]:
 pd.DataFrame({'row':inds,'label':y[inds],'with_retrieval':a,'without_retrieval':b}).to_csv('results/new/'+name+'_scores.csv',index=False)
print('SHARED',rows)

pd.DataFrame({"row":np.arange(len(y)),"partition":np.select([np.isin(np.arange(len(y)),train),np.isin(np.arange(len(y)),cal)],["train","calibration"],default="test")}).to_csv("results/new/group_split.csv",index=False)
pd.DataFrame({"row":index_rows}).to_csv("results/new/retrieval_index_rows.csv",index=False)
