import numpy as np
import pandas as pd
from scipy import sparse
from recsys.recommender import Recommender,top_neighbors,ranking_metrics
from recsys.train import temporal_split
def model():
    return Recommender([10,8,2,1],sparse.csr_matrix([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]]),sparse.csr_matrix([[0,0,0,1],[0,0,1,0],[0,1,0,0],[1,0,0,0]]))
def test_cold_start():
    m=model()
    for method in ("Popularity","Collaborative","Content","Hybrid"):
        assert list(m.recommend(method=method,k=2)[0])==[0,1]
def test_exclude_seen():
    assert list(model().recommend([0],[1],k=10)[0])==[2,3]
def test_cf_and_content():
    m=model()
    assert m.recommend([0],method="Collaborative",k=1)[0][0]==2
    assert m.recommend([0],method="Content",k=1)[0][0]==3
def test_metrics():
    np.testing.assert_allclose(ranking_metrics([1,2],[1,2],2),[1,1,1])
    np.testing.assert_allclose(ranking_metrics([3,4],[1,2],2),[0,0,0])
def test_neighbors():
    x=sparse.csr_matrix([[1,1,0],[1,1,0],[0,0,1]])
    s=top_neighbors(x,k=1,shrink=10)
    assert s[0,1]>0 and s[0,0]==0 and s[0,2]==0
def test_temporal_split():
    d=pd.DataFrame({"timestamp":range(100)})
    a,b,c,*_=temporal_split(d)
    assert len(a)+len(b)+len(c)==100 and a.timestamp.max()<b.timestamp.min() and b.timestamp.max()<c.timestamp.min()
def test_all_seen():
    assert len(model().recommend([0],[1,2,3],k=3)[0])==0
