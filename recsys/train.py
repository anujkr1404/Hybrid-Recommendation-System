"""Train sparse recommenders on Amazon Reviews 2023 Video Games ratings."""
import argparse, gzip, json, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from recsys.recommender import Recommender, top_neighbors, ranking_metrics, METHODS

ROOT=Path(__file__).resolve().parents[1]
def text_value(value):
    if isinstance(value,dict): return " ".join(str(k)+" "+text_value(v) for k,v in value.items())
    if isinstance(value,list): return " ".join(text_value(v) for v in value)
    return str(value) if value is not None else ""

def load_dataset(folder):
    r=pd.read_csv(folder/"Video_Games.csv.gz",usecols=["user_id","parent_asin","rating","timestamp"])
    r["rating"]=pd.to_numeric(r.rating,errors="coerce")
    r["timestamp"]=pd.to_numeric(r.timestamp,errors="coerce")
    r=r.dropna().loc[lambda d:d.rating.between(1,5)].sort_values("timestamp").drop_duplicates(["user_id","parent_asin"],keep="last")
    wanted=set(r.parent_asin)
    items={}
    fields=["title","categories","features","description","store","details"]
    with gzip.open(folder/"meta_Video_Games.jsonl.gz","rt") as f:
        for line in f:
            d=json.loads(line); key=d.get("parent_asin")
            if key not in wanted: continue
            images=d.get("images") or []
            image=next((i.get("large") for i in images if isinstance(i,dict) and i.get("large")),"")
            items[key]={"item_id":key,"title":d.get("title") or key,
                        "category":" / ".join(d.get("categories") or []),
                        "store":d.get("store") or "", "price":d.get("price"),
                        "image":image,"description":text_value(d.get("description"))[:500],
                        "text":" ".join(text_value(d.get(field)) for field in fields)}
    catalog=pd.DataFrame([items[k] for k in sorted(wanted & set(items))])
    idx={key:i for i,key in enumerate(catalog.item_id)}
    r=r[r.parent_asin.isin(idx)].copy()
    r["item"]=r.parent_asin.map(idx).astype("int32")
    return r,catalog

def temporal_split(r):
    val_cut,test_cut=r.timestamp.quantile([.8,.9]).tolist()
    return r[r.timestamp<val_cut],r[(r.timestamp>=val_cut)&(r.timestamp<test_cut)],r[r.timestamp>=test_cut],int(val_cut),int(test_cut)

def histories(r, positive=False):
    if positive: r=r[r.rating>=4]
    return {u:list(map(int,s)) for u,s in r.groupby("user_id",sort=False).item}

def evaluate(model, history, targets, limit, seed, k, weights, exclude_seed=None):
    liked,seen=histories(history,True),histories(history)
    truth=histories(targets,True)
    eligible=sorted(u for u in truth if liked.get(u) and set(truth[u])-set(seen[u]))
    if exclude_seed is not None and len(eligible)>limit:
        excluded=set(np.random.default_rng(exclude_seed).choice(eligible,min(limit,len(eligible)),replace=False))
        eligible=[u for u in eligible if u not in excluded]
    rng=np.random.default_rng(seed)
    users=rng.choice(eligible,min(limit,len(eligible)),replace=False).tolist() if eligible else []
    names=list(METHODS[:3])+[f"Hybrid {i}" for i in range(len(weights))]
    totals={name:np.zeros(3) for name in names}
    unique={name:set() for name in names}
    for user in users:
        actual=set(truth[user])-set(seen[user])
        parts=model.components(liked[user])
        for name in names:
            if name.startswith("Hybrid"):
                scores=model.score(parts,"Hybrid",weights[int(name.split()[-1])])
            else: scores=model.score(parts,name)
            rec=model.rank(scores,seen[user],k)
            totals[name]+=ranking_metrics(rec,actual,k); unique[name].update(rec.tolist())
    if not users: raise RuntimeError("No eligible users for evaluation")
    return {name:dict(zip(["precision","recall","ndcg","catalog_coverage"],
              [*(totals[name]/len(users)),len(unique[name])/len(model.popularity)])) for name in names},len(users),len(eligible)

def collaborative_matrix(r,n,neighbors):
    pos=r[r.rating>=4]
    u=pd.Categorical(pos.user_id)
    interactions=sparse.csr_matrix((np.ones(len(pos),dtype=np.float32),(u.codes,pos.item)),shape=(len(u.categories),n))
    return top_neighbors(interactions.T,k=neighbors,shrink=10)

def popularity(r,n,half_life=None):
    pos=r[r.rating>=4]
    weights=np.ones(len(pos),dtype=np.float32)
    if half_life is not None:
        age=(r.timestamp.max()-pos.timestamp.to_numpy())/(1000*86400)
        weights=np.exp2(-age/half_life)
    return np.log1p(np.bincount(pos.item,weights=weights,minlength=n)).astype(np.float32)

def fit(data_folder, output, neighbors, eval_users, k):
    output.mkdir(parents=True,exist_ok=True)
    print("Loading ratings and product metadata",flush=True)
    r,catalog=load_dataset(data_folder)
    train,val,test,c1,c2=temporal_split(r)
    n=len(catalog)
    print(f"Cleaned {len(r):,} ratings from {r.user_id.nunique():,} users; {n:,} rated products",flush=True)
    print(f"Chronological split: {len(train):,} train, {len(val):,} validation, {len(test):,} test",flush=True)
    print("Fitting item-to-item collaborative filtering",flush=True)
    cf=collaborative_matrix(train,n,neighbors)
    print("Fitting TF-IDF content similarities",flush=True)
    tfidf=TfidfVectorizer(min_df=2,max_features=30000,ngram_range=(1,2),stop_words="english",dtype=np.float32,sublinear_tf=True)
    content_vec=tfidf.fit_transform(catalog.text)
    cb=top_neighbors(content_vec,k=neighbors)
    print("Selecting popularity recency on validation",flush=True)
    half_lives=[None,180,365,730]
    weights=[(.6,.3,.1),(.8,.15,.05),(.4,.5,.1),(.2,.7,.1),(.5,.2,.3),(.9,.1,0),(.1,.9,0),(.15,.15,.7),(.3,.1,.6)]
    trials=[]
    for half in half_lives:
        candidate=Recommender(popularity(train,n,half),cf,cb)
        result,vn,ve=evaluate(candidate,train,val,eval_users,17,k,weights)
        trials.append((half,result))
    half,validation=max(trials,key=lambda t:t[1]["Popularity"]["ndcg"])
    best=max(range(len(weights)),key=lambda i:validation[f"Hybrid {i}"]["ndcg"])
    print("Selected popularity half-life:",half,"days; hybrid weights:",weights[best],flush=True)
    print("Refitting collaborative and popularity models on training + validation",flush=True)
    history=pd.concat([train,val],ignore_index=True)
    cf=collaborative_matrix(history,n,neighbors)
    pop=popularity(history,n,half)
    model=Recommender(pop,cf,cb,weights[best])
    print("Evaluating final configuration on a separate held-out test user sample",flush=True)
    testing,tn,te=evaluate(model,history,test,eval_users,43,k,[weights[best]],exclude_seed=41)
    validation["Hybrid"]=validation[f"Hybrid {best}"]
    testing["Hybrid"]=testing.pop("Hybrid 0")
    config={"ratings":len(r),"users":int(r.user_id.nunique()),"items":n,"train":len(train),"validation":len(val),"test":len(test),
            "validation_cutoff_ms":c1,"test_cutoff_ms":c2,"k":k,"neighbors":neighbors,"rating_threshold":4,
            "validation_sample_users":vn,"validation_eligible_users":ve,"test_sample_users":tn,"test_eligible_users":te,
            "hybrid_weights":weights[best],"popularity_half_life_days":half,"popularity_validation_trials":{str(h):v["Popularity"] for h,v in trials},"test_seed":43,"excluded_exploratory_seed":41,"validation_metrics":validation,"test_metrics":testing,"weight_candidates":weights,
            "metadata_fields":["title","categories","features","description","store","details"],"tfidf_features":len(tfidf.vocabulary_)}
    print("Saving model artifacts and catalog",flush=True)
    np.save(output/"popularity.npy",pop)
    sparse.save_npz(output/"collaborative.npz",cf)
    sparse.save_npz(output/"content.npz",cb)
    catalog.drop(columns="text").to_json(output/"catalog.json",orient="records")
    profiles=histories(history,True); reviewed=histories(history)
    ids=sorted(u for u in profiles if len(profiles[u])>=4)
    rng=np.random.default_rng(19)
    sample=rng.choice(ids,min(100,len(ids)),replace=False)
    (output/"profiles.json").write_text(json.dumps([{"name":f"Shopper {i+1:03d}","liked":profiles[u],"seen":reviewed[u]} for i,u in enumerate(sample)]))
    (output/"metrics.json").write_text(json.dumps(config,indent=2))
    print(json.dumps(testing,indent=2),flush=True)
    return config

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"dataset")
    p.add_argument("--output",type=Path,default=ROOT/"artifacts")
    p.add_argument("--neighbors",type=int,default=80)
    p.add_argument("--eval-users",type=int,default=1000)
    p.add_argument("--k",type=int,default=10)
    a=p.parse_args()
    t=time.monotonic(); fit(a.dataset,a.output,a.neighbors,a.eval_users,a.k)
    print(f"Completed in {(time.monotonic()-t):.1f} seconds",flush=True)
