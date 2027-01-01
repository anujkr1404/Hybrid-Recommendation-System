"""Sparse, explainable item-based recommendations; no neural network."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse

METHODS = ("Popularity", "Collaborative", "Content", "Hybrid")

def top_neighbors(matrix, k=80, shrink=0, block=192):
    """Find sparse cosine neighbors of rows without a dense square matrix."""
    from sklearn.preprocessing import normalize
    matrix = matrix.tocsr().astype(np.float32)
    normalized = normalize(matrix, axis=1, copy=True)
    trans = normalized.T.tocsr()
    raw_trans = matrix.T.tocsr() if shrink else None
    data, rows, cols = [], [], []
    for start in range(0, matrix.shape[0], block):
        end = min(start + block, matrix.shape[0])
        sim = (normalized[start:end] @ trans).tocsr()
        if shrink:
            count = (matrix[start:end] @ raw_trans).tocsr()
            count.data = count.data / (count.data + shrink)
            sim = sim.multiply(count).tocsr()
        for i in range(end-start):
            a,b = sim.indptr[i:i+2]
            idx, val = sim.indices[a:b], sim.data[a:b]
            keep = (idx != start+i) & (val > 0)
            idx, val = idx[keep], val[keep]
            if len(val) > k:
                take = np.argpartition(val, -k)[-k:]
                idx, val = idx[take], val[take]
            rows.extend([start+i]*len(idx)); cols.extend(idx); data.extend(val)
    return sparse.csr_matrix((np.asarray(data,dtype=np.float32),(rows,cols)),shape=(matrix.shape[0],matrix.shape[0]))

def normalize_score(a):
    a = np.asarray(a,dtype=np.float32).ravel()
    m = a.max(initial=0)
    return a/m if m>0 else a

class Recommender:
    def __init__(self, popularity, collaborative, content, weights=(.6,.3,.1)):
        self.popularity = normalize_score(popularity)
        self.collaborative = collaborative.tocsr()
        self.content = content.tocsr()
        self.weights = tuple(weights)
        if self.collaborative.shape != self.content.shape or self.collaborative.shape != (len(self.popularity),len(self.popularity)):
            raise ValueError("Artifact dimensions do not match")
    def components(self, liked):
        liked = np.unique(np.asarray(liked,dtype=int))
        if len(liked):
            cf = normalize_score(np.asarray(self.collaborative[liked].sum(axis=0)))
            cb = normalize_score(np.asarray(self.content[liked].sum(axis=0)))
        else:
            cf = cb = np.zeros_like(self.popularity)
        return self.popularity,cf,cb
    def score(self, parts, method="Hybrid", weights=None):
        pop,cf,cb = parts
        if method == "Popularity": return pop.copy()
        if method == "Collaborative": return cf if cf.any() else pop.copy()
        if method == "Content": return cb if cb.any() else pop.copy()
        if method != "Hybrid": raise ValueError(method)
        w = np.asarray(weights if weights is not None else self.weights)
        active = np.array([cf.any(),cb.any(),True])
        w = w * active
        if w.sum() == 0: return pop.copy()
        w = w / w.sum()
        return w[0]*cf + w[1]*cb + w[2]*pop
    def rank(self, score, seen=(), k=10):
        if k <= 0: return np.array([],dtype=int)
        score = np.asarray(score,dtype=np.float64).copy()
        score += 1e-7 * self.popularity
        seen = np.asarray(list(seen),dtype=int)
        if len(seen): score[seen] = -np.inf
        k = min(k,int(np.isfinite(score).sum()))
        if not k: return np.array([],dtype=int)
        top = np.argpartition(score,-k)[-k:]
        return top[np.lexsort((top,-self.popularity[top],-score[top]))]
    def recommend(self, liked=(), seen=(), method="Hybrid", k=10):
        parts = self.components(liked)
        return self.rank(self.score(parts,method),set(seen)|set(liked),k),parts
    @classmethod
    def load(cls, folder):
        folder=Path(folder)
        config=json.loads((folder/"metrics.json").read_text())
        return cls(np.load(folder/"popularity.npy"), sparse.load_npz(folder/"collaborative.npz"),
                   sparse.load_npz(folder/"content.npz"), config["hybrid_weights"])

def ranking_metrics(recommended, relevant, k):
    relevant=set(relevant)
    hits=np.asarray([i in relevant for i in recommended[:k]],dtype=float)
    discounts=1/np.log2(np.arange(2,len(hits)+2))
    ideal=(1/np.log2(np.arange(2,min(k,len(relevant))+2))).sum()
    return np.array([hits.sum()/k, hits.sum()/len(relevant) if relevant else 0,
                     (hits*discounts).sum()/ideal if ideal else 0])
