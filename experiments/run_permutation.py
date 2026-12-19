import os, sys, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score,accuracy_score
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
Path("results/new/reviewer4").mkdir(parents=True,exist_ok=True)
from src.features.feature_pipeline import build_feature_matrix
from src.models.classifiers import build_models
ALL_FEATURE_NAMES = ['URL length', 'Number of dots', 'Number of hyphens', 'Has @ symbol', 'Digit ratio', 'Has IP address', 'Suspicious TLD', 'Has HTTPS', 'Subdomain count', 'Path depth', 'Phishing keywords', 'URL entropy', 'Trusted domain', 'Brand in subdomain', 'URL shortener', 'Login/signin in URL', 'Verify/secure in URL', 'Urgency word ratio', 'Credential request', 'Brand impersonation', 'Generic salutation', 'Suspicious phrases', 'Uppercase ratio', 'Exclamation marks', 'Has links', 'Link count', 'Digit density', 'IP in text', 'Grammar errors', 'Text length', 'Avg sentence length', 'Long text flag', 'Aspect ratio', 'Brightness', 'Contrast', 'Red color ratio', 'Form structure score', 'Logo region contrast', 'Suspicious layout', 'Edge density', 'Dark theme', 'Warning colors']
D=pd.read_csv('data/combined_dataset.csv')
X,y=build_feature_matrix(D,verbose=False)
split=pd.read_csv('results/archived/random_split.csv')
tr=split.loc[split.partition=='train','row'].to_numpy()
te=split.loc[split.partition=='test','row'].to_numpy()
from sklearn.model_selection import train_test_split
tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
assert set(tr)==set(split.loc[split.partition=="train","row"]) and set(te)==set(split.loc[split.partition=="test","row"])
model=build_models()['RandomForest'].set_params(clf__n_jobs=1)
model.fit(X[tr],y[tr])
pred=model.predict(X[te]);print('accuracy',accuracy_score(y[te],pred),'f1',f1_score(y[te],pred),'nonzero images',np.count_nonzero(X[:,32:]),flush=True)
for score in ['accuracy']:
 r=permutation_importance(model,X[te],y[te],scoring=score,n_repeats=10,random_state=42,n_jobs=1)
 names=ALL_FEATURE_NAMES.copy();names[29]='Word count (normalized)';names[17]='Urgency keyword score';names[19]='Brand match score';names[23]='Exclamation mark count (normalized)'
 d=pd.DataFrame({'column':range(42),'feature':names,'modality':['URL']*17+['Text']*15+['Image']*10,'importance':r.importances_mean,'sd':r.importances_std}).sort_values('importance',key=abs,ascending=False)
 print(score,d.head(10).to_string(index=False),flush=True)
 print(d.groupby('modality').importance.apply(lambda v: abs(v).sum())/abs(d.importance).sum(),flush=True)
 d.to_csv('results/new/reviewer4/permutation_'+score+'.csv',index=False)
