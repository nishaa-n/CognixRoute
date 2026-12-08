"""Corpus-fitted latent semantic index, cached by exact authorised chunk contents.
No provider calls or model downloads. BM25 remains the fallback for tiny corpora.
"""
from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
@lru_cache(maxsize=4)
def fit(texts):
 v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,max_features=16000,strip_accents='unicode')
 try:x=v.fit_transform(texts)
 except ValueError:return None
 if min(x.shape)<3:return (v,None,normalize(x))
 s=TruncatedSVD(n_components=min(64,x.shape[0]-1,x.shape[1]-1),random_state=781)
 return v,s,normalize(s.fit_transform(x))
def scores(query,texts):
 if not texts:return [],'empty'
 from .local_embeddings import scores as local_scores
 local=local_scores(query,texts) if len(texts)>=3 else None
 if local is not None:return local
 # Bounded index training protects the local dashboard; large libraries retain BM25.
 if len(texts)>3000:return [0.0]*len(texts),'BM25 fallback: selected corpus exceeds local semantic index limit'
 model=fit(tuple(texts))
 if model is None:return [0.0]*len(texts),'BM25 fallback: no semantic vocabulary'
 v,s,x=model;q=v.transform([query]);q=normalize(s.transform(q)) if s else normalize(q)
 values=(x@q.T)
 values=values.toarray().ravel() if hasattr(values,'toarray') else np.asarray(values).ravel()
 return [max(0.0,min(1.0,float(a))) for a in values], 'corpus-fitted TF-IDF latent semantic analysis' if s else 'TF-IDF cosine (small corpus)'
