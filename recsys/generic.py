"""Domain-independent, locally trained recommender for user-mapped tabular data."""
from dataclasses import dataclass, asdict
from io import BytesIO
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from recsys.recommender import Recommender, top_neighbors
from recsys.train import temporal_split, histories, evaluate, collaborative_matrix, popularity

LIMIT_ROWS=2_000_000
LIMIT_ITEMS=50_000
ID_ALIASES={
    "user":("userid","user","customerid","customer","reviewerid","memberid","shopperid","accountid"),
    "item":("itemid","item","productid","product","movieid","gameid","parentasin","asin","sku","bookid","trackid"),
    "rating":("rating","score","stars","interactionvalue","quantity","count","implicit","value"),
    "timestamp":("timestamp","eventtime","datetime","date","createdat","reviewdate","time","interactiondate"),
    "title":("title","name","productname","movietitle","gametitle","itemname","description"),
    "category":("category","categories","genre","genres","type","department","brand")
}

@dataclass(frozen=True)
class Mapping:
    user:str
    item:str
    rating:str|None=None
    timestamp:str|None=None
    metadata_id:str|None=None
    title:str|None=None
    category:str|None=None
    text:tuple=()
    categorical:tuple=()
    numeric:tuple=()
    threshold:float=4.0

def flatten(v):
    if isinstance(v,dict): return " ".join(str(k)+" "+flatten(x) for k,x in v.items())
    if isinstance(v,(list,tuple,np.ndarray)): return " ".join(flatten(x) for x in v)
    if v is None or (isinstance(v,float) and not np.isfinite(v)) or v is pd.NA: return ""
    return str(v).strip()

def read_table(data:bytes,name:str):
    """Read data only (no executable pickle formats). CSV identifiers stay strings."""
    name=name.lower()
    buf=BytesIO(data)
    if name.endswith((".csv",".csv.gz",".tsv",".tsv.gz")):
        sep="\t" if ".tsv" in name else ","
        df=pd.read_csv(buf,sep=sep,compression="gzip" if name.endswith(".gz") else None,dtype=str,nrows=LIMIT_ROWS+1)
    elif name.endswith((".jsonl",".ndjson",".jsonl.gz",".ndjson.gz")):
        df=pd.read_json(buf,lines=True,compression="gzip" if name.endswith(".gz") else None,nrows=LIMIT_ROWS+1,convert_dates=False,dtype=False)
    elif name.endswith(".json"):
        df=pd.read_json(buf,convert_dates=False,dtype=False)
    elif name.endswith(".parquet"):
        df=pd.read_parquet(buf)
    else:
        raise ValueError("Choose CSV, TSV, JSON, JSONL or Parquet.")
    if not isinstance(df,pd.DataFrame) or df.empty: raise ValueError("The file has no tabular records.")
    if len(df)>LIMIT_ROWS: raise ValueError(f"Local demo limit: {LIMIT_ROWS:,} rows per table. Prepare a smaller dataset.")
    df.columns=[str(c).strip() for c in df.columns]
    if any(not c for c in df.columns) or not df.columns.is_unique:
        raise ValueError("Column names must be unique and nonempty.")
    return df

def suggest(columns,role):
    normalized={re.sub(r"[^a-z0-9]","",str(c).lower()):c for c in columns}
    return next((normalized[a] for a in ID_ALIASES[role] if a in normalized),None)

def types_for_features(df,exclude):
    result={"text":[],"categorical":[],"numeric":[]}
    for col in df.columns:
        if col in exclude: continue
        s=df[col].dropna().head(1000).map(flatten)
        s=s[s!=""]
        if s.empty or s.nunique()<2: continue
        key=re.sub(r"[^a-z0-9]","",col.lower())
        if key.endswith("id") or key in {"asin","sku","url","image","email","username","userid","rating","ratingnumber","averagerating","reviewcount","timestamp","reviewtext","reviewbody","eventtime","purchasedate","interactionvalue","score","count","quantity"}:
            continue
        if key in {"title","name","productname","movietitle","description","features","summary","overview","plot","synopsis"}:
            result["text"].append(col)
        elif key in {"category","categories","genre","genres","brand","store","platform","manufacturer","department","type"}:
            result["categorical"].append(col)
        elif pd.to_numeric(s,errors="coerce").notna().mean()>=.9:
            result["numeric"].append(col)
        elif s.str.len().mean()>35 or s.nunique()/len(s)>.5:
            result["text"].append(col)
        else: result["categorical"].append(col)
    return result

def parse_time(s):
    """Handle ISO dates and Unix seconds/milliseconds/microseconds/nanoseconds."""
    ss=s.map(flatten)
    numeric=pd.to_numeric(ss,errors="coerce")
    if numeric.notna().mean()>=.8:
        mag=float(numeric.dropna().abs().median()) if numeric.notna().any() else 0
        unit="ns" if mag>=1e17 else "us" if mag>=1e14 else "ms" if mag>=1e11 else "s"
        dt=pd.to_datetime(numeric,unit=unit,errors="coerce",utc=True)
    else:
        dt=pd.to_datetime(ss,format="mixed",errors="coerce",utc=True)
    # Explicitly convert to milliseconds regardless of pandas internal datetime resolution.
    return dt.map(lambda v: np.nan if pd.isna(v) else v.timestamp()*1000)

def prepare(interactions, metadata, mapping):
    m=mapping
    required=[m.user,m.item]+([m.rating] if m.rating else [])+([m.timestamp] if m.timestamp else [])
    if len(set(required))!=len(required) or any(c not in interactions for c in required):
        raise ValueError("Map distinct, existing user, item, feedback and timestamp columns.")
    source=metadata if metadata is not None else interactions
    meta_id=m.metadata_id if metadata is not None else m.item
    if meta_id not in source: raise ValueError("Map the item ID in the catalog table.")
    groups=[*m.text,*m.categorical,*m.numeric]
    forbidden={meta_id} if metadata is not None else set(required)
    if len(groups)!=len(set(groups)) or any(c in forbidden or c not in source for c in groups):
        raise ValueError("Select distinct item-level content features. Do not use IDs, ratings, user data or timestamps.")
    for display in (m.title,m.category):
        if display and (display not in source or display in forbidden):
            raise ValueError("Choose item-level display columns, rather than interaction IDs or labels.")
    d=pd.DataFrame({"user_id":interactions[m.user].map(flatten),"item_id":interactions[m.item].map(flatten)})
    if m.rating:
        vals=pd.to_numeric(interactions[m.rating],errors="coerce")
        d["rating"]=np.where(vals>=m.threshold,5,1)
        d.loc[vals.isna()|~np.isfinite(vals),"rating"]=np.nan
    else: d["rating"]=5
    d["timestamp"]=parse_time(interactions[m.timestamp]) if m.timestamp else np.arange(len(d),dtype=np.float64)
    original=len(d)
    d=d[(d.user_id!="")&(d.item_id!="")].dropna()
    invalid=original-len(d)
    before=len(d)
    if m.timestamp: d=d.sort_values("timestamp",kind="stable")
    d=d.drop_duplicates(["user_id","item_id"],keep="last")
    duplicates=before-len(d)
    if d.user_id.nunique()<2 or d.item_id.nunique()<3:
        raise ValueError("Use at least two users and three distinct items after cleaning.")
    if not (d.rating>=4).any(): raise ValueError("No positive interactions. Lower your feedback threshold or map a correct feedback column.")
    item_ids=sorted(d.item_id.unique().tolist())
    if len(item_ids)>LIMIT_ITEMS: raise ValueError(f"Local demo limit: {LIMIT_ITEMS:,} interacted items. Filter the dataset to a category or segment.")
    chosen=list(dict.fromkeys([c for c in [m.title,m.category,*groups] if c]))
    src=source[[meta_id,*chosen]].copy()
    src[meta_id]=src[meta_id].map(flatten)
    src=src[src[meta_id].isin(item_ids)]
    for c in chosen:
        src[c]=src[c].map(flatten).replace("",None)
    # Stable first available item metadata, not interaction outcome aggregation.
    src=src.groupby(meta_id,sort=False)[chosen].first() if chosen else src.drop_duplicates(meta_id).set_index(meta_id)
    missing_meta=len(set(item_ids)-set(src.index))
    item_frame=src.reindex(item_ids).fillna("")
    catalog=pd.DataFrame({"item_id":item_ids})
    catalog["title"]=[str(v) or key for v,key in zip(item_frame[m.title],item_ids)] if m.title else item_ids
    catalog["category"]=item_frame[m.category].astype(str).replace("","Catalog item").to_numpy() if m.category else "Catalog item"
    catalog["image"]=""  # Uploaded URLs are not automatically fetched.
    item_index={key:i for i,key in enumerate(item_ids)}
    d["item"]=d.item_id.map(item_index).astype(np.int32)
    stats={"source_rows":original,"invalid_rows":invalid,"duplicate_rows":duplicates,"missing_metadata":missing_meta,"positive_events":int((d.rating>=4).sum())}
    return d,catalog,item_frame,stats

def feature_matrix(frame,mapping):
    n=len(frame)
    blocks=[]
    if mapping.text:
        texts=frame[list(mapping.text)].apply(lambda row:" ".join(map(flatten,row.values)),axis=1)
        try:
            vec=TfidfVectorizer(max_features=30000,ngram_range=(1,2),sublinear_tf=True,dtype=np.float32,min_df=1,strip_accents="unicode")
            block=vec.fit_transform(texts)
            blocks.append(block)
        except ValueError as e:
            if "empty vocabulary" not in str(e): raise
    if mapping.categorical:
        rows=[{} for _ in range(n)]
        for c in mapping.categorical:
            values=frame[c].map(flatten)
            # Cap extremely high-cardinality categories and retain meaningful shared values.
            frequent=set(values[values!=""].value_counts().head(1000).index)
            for i,v in enumerate(values):
                if v in frequent: rows[i][c+"="+v[:200]]=1.0
        if any(rows): blocks.append(normalize(DictVectorizer(dtype=np.float32).fit_transform(rows)))
    if mapping.numeric:
        rows=[{} for _ in range(n)]
        for c in mapping.numeric:
            vals=pd.to_numeric(frame[c],errors="coerce")
            if vals.nunique()<2: continue
            codes=pd.qcut(vals,q=min(10,vals.nunique()),labels=False,duplicates="drop")
            for i,v in enumerate(codes):
                if not pd.isna(v): rows[i][c+"_quantile="+str(int(v))]=1.0
        if any(rows): blocks.append(normalize(DictVectorizer(dtype=np.float32).fit_transform(rows)))
    return normalize(sparse.hstack(blocks,format="csr")) if blocks else sparse.csr_matrix((n,1),dtype=np.float32)

def random_user_split(d,seed=17):
    """Hold out two positive items for users with >=3 positives, retain other history."""
    rng=np.random.default_rng(seed)
    val=[];test=[]
    for _,group in d[d.rating>=4].groupby("user_id",sort=True):
        if len(group)>=3:
            a,b=rng.choice(group.index,2,replace=False)
            val.append(a);test.append(b)
    return d.drop(index=val+test), d.loc[val],d.loc[test]

def safe_evaluate(model,history,targets,k,weights,seed):
    try: return evaluate(model,history,targets,1000,seed,k,weights)
    except RuntimeError as e:
        if str(e)!="No eligible users for evaluation": raise
        return {},0,0

def fit_custom(interactions,metadata,mapping,name="Uploaded dataset",progress=lambda x:None):
    progress("Validating the mapped columns and cleaning interactions")
    d,catalog,features,stats=prepare(interactions,metadata,mapping)
    d=d.reset_index(drop=True)
    n=len(catalog);k=min(10,n-1);neighbors=min(80,n-1)
    if mapping.timestamp:
        train,val,test,*_=temporal_split(d)
        if train.empty: raise ValueError("Timestamp split has no training rows. Check the timestamp mapping or choose no timestamp.")
        split="Chronological 80/10/10"
    else:
        train,val,test=random_user_split(d)
        split="Per-user seeded random holdout (no timestamp)"
    if not (train.rating>=4).any():
        raise ValueError("No positive feedback in the training period. Check your threshold or dataset coverage.")
    progress("Building collaborative and content similarities")
    cf=collaborative_matrix(train,n,neighbors)
    vectors=feature_matrix(features,mapping)
    content=top_neighbors(vectors,k=neighbors) if vectors.nnz else sparse.csr_matrix((n,n),dtype=np.float32)
    if not content.nnz: stats["content_warning"]="Selected content fields have no shared usable features; content uses popularity fallback."
    pop=popularity(train,n)
    model=Recommender(pop,cf,content)
    weights=[(.5,.3,.2),(.7,.2,.1),(.3,.6,.1),(.15,.15,.7),(.3,.2,.5)]
    progress("Selecting hybrid weights on the validation split")
    validation,vn,ve=safe_evaluate(model,train,val,k,weights,17)
    best=max(range(len(weights)),key=lambda i:validation[f"Hybrid {i}"]["ndcg"]) if validation else 0
    if validation: validation["Hybrid"]=validation[f"Hybrid {best}"]
    history=pd.concat([train,val],ignore_index=True)
    progress("Refitting on earlier interactions and evaluating held-out feedback")
    cf=collaborative_matrix(history,n,neighbors)
    pop=popularity(history,n)
    model=Recommender(pop,cf,content,weights[best])
    testing,tn,te=safe_evaluate(model,history,test,k,[weights[best]],43)
    if testing: testing["Hybrid"]=testing.pop("Hybrid 0")
    positive=histories(history,True);seen=histories(history)
    ids=sorted(positive)
    rng=np.random.default_rng(19)
    selected=rng.choice(ids,min(100,len(ids)),replace=False) if ids else []
    profiles=[{"name":f"Shopper {i+1:03d}","liked":positive[u],"seen":seen[u]} for i,u in enumerate(selected)]
    metrics={"dataset_name":name,"ratings":len(d),"users":int(d.user_id.nunique()),"items":n,
             "train":len(train),"validation":len(val),"test":len(test),"k":k,
             "validation_sample_users":vn,"validation_eligible_users":ve,
             "test_sample_users":tn,"test_eligible_users":te,
             "hybrid_weights":weights[best],"validation_metrics":validation,"test_metrics":testing,
             "split_strategy":split,"mapping":asdict(mapping),"data_quality":stats,
             "feature_dimensions":vectors.shape[1],"popularity_half_life_days":None}
    progress("Training and evaluation finished")
    return model,catalog,profiles,metrics
