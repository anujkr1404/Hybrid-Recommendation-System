"""Fictional test-only interaction fixtures."""
import numpy as np
import pandas as pd

def example_data():
    """Small explicitly fictional dataset for exercising the full upload workflow."""
    rng=np.random.default_rng(12)
    genres=["Drama","Comedy","Science Fiction","Action"]
    items=pd.DataFrame([{"movieId":f"M{i:03d}","title":f"{genres[i%4]} Film {i+1}","genre":genres[i%4],"release_year":1995+i%25,
                         "synopsis":f"A fictional {genres[i%4].lower()} story about discovery and adventure."} for i in range(32)])
    rows=[]
    for u in range(80):
        liked=u%4
        possible=np.arange(32)
        weights=np.where(possible%4==liked,5,1).astype(float); weights/=weights.sum()
        ids=rng.choice(possible,8,replace=False,p=weights)
        for t,i in enumerate(ids):
            rows.append({"userId":f"U{u:03d}","movieId":items.iloc[i].movieId,"rating":5 if i%4==liked else 4,
                         "timestamp":1700000000+(t*3600)+(u*5)})
    return pd.DataFrame(rows),items
