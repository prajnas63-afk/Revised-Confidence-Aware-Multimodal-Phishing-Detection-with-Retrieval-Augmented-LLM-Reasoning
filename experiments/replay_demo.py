import argparse, ast, os, sys, hashlib
from pathlib import Path
import numpy as np,pandas as pd, joblib
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
Path('results/new/reviewer4').mkdir(parents=True,exist_ok=True)
parser=argparse.ArgumentParser(description='Replay trusted local demo artifacts only; no network or API calls.')
parser.add_argument('--artifacts',type=Path,required=True,help='Directory containing the original trusted model_best.pkl and rag_tfidf.pkl')
args=parser.parse_args()
sys.modules['sentence_transformers']=None;sys.modules['faiss']=None
from src.rag.rag_retriever import PhishingRAG
from src.agent.detection_agent import PhishingAgent
archive=args.artifacts.resolve()
for p in [archive/'model_best.pkl',archive/'rag_tfidf.pkl']:print(p.name,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
assert hashlib.sha256((archive/'model_best.pkl').read_bytes()).hexdigest()=='d4de5e6199360b50860b5731d9f3b77db013f0f1126d4cd3940df0aec1a93d7b'
assert hashlib.sha256((archive/'rag_tfidf.pkl').read_bytes()).hexdigest()=='3862d183ef8810033916fdb7df2789650e6d6a0fae6d11438e990444d49b830e'
m=joblib.load(archive/'model_best.pkl')
print(m,flush=True)
rag=PhishingRAG(top_k=5);rag.TFIDF_PATH=archive/'rag_tfidf.pkl';assert rag.load()
print("index",len(rag.meta),flush=True)
src=ast.parse(Path('main.py').read_text());demo=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='step_demo');demos=ast.literal_eval(next(n.value for n in demo.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='demos' for t in n.targets)))
agent=PhishingAgent(api_key='',rag=rag,sklearn_model=m)
rows=[]
for d in demos:
 x=agent._run_heuristics(d['url'],d['text'],'','')
 rows.append(dict(case=d['name'],url_score=x.url_score,text_score=x.text_score,image_score=x.image_score,rag_score=x.rag_score,model_probability=x.model_prob,final_score=x.final_score,verdict=agent._classify(x.final_score),llm_invoked=False,routing_eligible=.15<=x.final_score<=.85))
df=pd.DataFrame(rows); print(df.to_string(index=False));df.to_csv('results/new/reviewer4/demo_replayed.csv',index=False)
