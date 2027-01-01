"""Prepare five public recommendation datasets from locally downloaded originals."""
import json,gzip
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
from recsys.generic import flatten, read_table,prepare,Mapping
ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/"dataset"/"additional-datasets"

def read_zip(z,name,sep="\t",encoding="utf-8",**kw):
    with z.open(name) as f: return pd.read_csv(f,sep=sep,encoding=encoding,dtype=str,**kw)
def core(r,min_user=3,min_item=2):
    while True:
        before=len(r)
        r=r[r.user_id.map(r.user_id.value_counts())>=min_user]
        r=r[r.item_id.map(r.item_id.value_counts())>=min_item]
        if len(r)==before: return r
def save(folder,name,d,m,mapping,source,notes):
    p=DIR/folder
    d=d.dropna(subset=["user_id","item_id"])
    d["user_id"]=d.user_id.astype(str)
    d["item_id"]=d.item_id.astype(str)
    m["item_id"]=m.item_id.astype(str)
    m=m[m.item_id.isin(d.item_id)].drop_duplicates("item_id")
    d=d[d.item_id.isin(m.item_id)].drop_duplicates(["user_id","item_id"],keep="last")
    cfg={"user":"user_id","item":"item_id","metadata_id":"item_id","title":"title",**mapping}
    d.to_csv(p/"interactions.csv",index=False)
    m.to_csv(p/"items.csv",index=False)
    (p/"mapping.json").write_text(json.dumps(cfg,indent=2))
    clean,cat,_,stats=prepare(read_table((p/"interactions.csv").read_bytes(),"interactions.csv"),read_table((p/"items.csv").read_bytes(),"items.csv"),Mapping(**cfg))
    counts={"interactions":len(clean),"users":int(clean.user_id.nunique()),"items":len(cat),"positive_events":stats["positive_events"],"missing_metadata":stats["missing_metadata"]}
    (p/"README.md").write_text(f"# {name}\n\nSource: {source}\n\n{notes}\n\nUpload `interactions.csv` and `items.csv`. Mapping is in `mapping.json`.\n\nVerified: {counts['interactions']:,} interactions, {counts['users']:,} users, {counts['items']:,} items, {counts['missing_metadata']} missing metadata joins.\n\nSource data is for local evaluation; consult the original license before redistributing.\n")
    print("READY",folder,counts,flush=True)
    return {"id":folder,"name":name,"path":folder,"counts":counts,"source":source}
def lastfm():
    p=DIR/"lastfm"
    with ZipFile(p/"source.zip") as z:
        d=read_zip(z,"user_artists.dat").rename(columns={"userID":"user_id","artistID":"item_id","weight":"listen_count"})
        m=read_zip(z,"artists.dat").rename(columns={"id":"item_id","name":"title"})[["item_id","title"]]
        tags=read_zip(z,"tags.dat",encoding="latin-1").rename(columns={"tagValue":"tag"})
        tagged=read_zip(z,"user_taggedartists.dat").rename(columns={"artistID":"item_id"})
        tagged=tagged.merge(tags,on="tagID",how="inner")
        counts=tagged.groupby(["item_id","tag"]).size().reset_index(name="n").sort_values("n",ascending=False)
        txt=counts.groupby("item_id").head(12).groupby("item_id").tag.agg(" ".join)
        m=m.merge(txt.rename("tags"),on="item_id",how="left")
        (p/"SOURCE_README.txt").write_bytes(z.read("readme.txt"))
    d=d[pd.to_numeric(d.listen_count,errors="coerce")>0]
    return save("lastfm","Last.fm Music",d,m,{"rating":None,"timestamp":None,"text":["title","tags"],"categorical":[],"numeric":[]},"https://grouplens.org/datasets/hetrec-2011/","Each user–artist play-count record is treated as implicit positive feedback; listen count is retained as context. Community artist tags are item descriptions; no audio or tracks are downloaded. No interaction timestamps are supplied.")
def delicious():
    p=DIR/"delicious"
    with ZipFile(p/"source.zip") as z:
        d=read_zip(z,"user_taggedbookmarks-timestamps.dat").rename(columns={"userID":"user_id","bookmarkID":"item_id"})[["user_id","item_id","timestamp"]]
        d["timestamp"]=pd.to_numeric(d.timestamp,errors="coerce")
        d=d.dropna().sort_values("timestamp").drop_duplicates(["user_id","item_id"],keep="last")
        m=read_zip(z,"bookmarks.dat",encoding="utf-8",encoding_errors="replace",on_bad_lines="skip").rename(columns={"id":"item_id","urlPrincipal":"domain"})[["item_id","title","domain"]]
        tags=read_zip(z,"tags.dat",encoding="utf-8",encoding_errors="replace").rename(columns={"id":"tagID","value":"tag"})
        tagged=read_zip(z,"bookmark_tags.dat").rename(columns={"bookmarkID":"item_id"})
        tagged=tagged.merge(tags,on="tagID",how="inner")
        tagged["tagWeight"]=pd.to_numeric(tagged.tagWeight,errors="coerce").fillna(0)
        txt=tagged.sort_values("tagWeight",ascending=False).groupby("item_id").head(12).groupby("item_id").tag.agg(" ".join)
        m=m.merge(txt.rename("tags"),on="item_id",how="left")
        (p/"SOURCE_README.txt").write_bytes(z.read("readme.txt"))
    d=core(d[d.item_id.isin(m.item_id)],3,2)
    return save("delicious","Delicious Web Bookmarks",d,m,{"rating":None,"timestamp":"timestamp","text":["title","tags"],"categorical":["domain"],"numeric":[]},"https://grouplens.org/datasets/hetrec-2011/","Real tagged bookmarks, collapsed to the latest user/bookmark interaction. Retained a local repeated-interaction subset (minimum 3 per user and 2 per item, iteratively) to fit the catalog limit. Bookmark domains and tags are metadata; sites are not visited.")
def books():
    p=DIR/"book-crossing"
    with ZipFile(p/"source.zip") as z:
        d=read_zip(z,"BX-Book-Ratings.csv",sep=";",encoding="latin-1",on_bad_lines="skip").rename(columns={"User-ID":"user_id","ISBN":"item_id","Book-Rating":"rating"})
        m=read_zip(z,"BX-Books.csv",sep=";",encoding="latin-1",on_bad_lines="skip").rename(columns={"ISBN":"item_id","Book-Title":"title","Book-Author":"author","Year-Of-Publication":"year","Publisher":"publisher"})[["item_id","title","author","year","publisher"]]
    d["rating"]=pd.to_numeric(d.rating,errors="coerce")
    d=d[d.rating.between(1,10)&d.item_id.isin(m.item_id)].drop_duplicates(["user_id","item_id"])
    d=core(d,5,5)
    m["year"]=pd.to_numeric(m.year,errors="coerce").where(lambda x:x.between(1000,2027))
    return save("book-crossing","Book-Crossing Books",d,m,{"rating":"rating","timestamp":None,"title":"title","category":"publisher","text":["title","author"],"categorical":["publisher"],"numeric":["year"],"threshold":7},"https://cdn.freecodecamp.org/project-data/books/book-crossings.zip","Book-Crossing research dataset by Ziegler et al., acquired from the freeCodeCamp education distribution. Explicit ratings 1–10 only; excluded ambiguous 0 implicit ratings, invalid rows and duplicates; retained an iterative 5-core subset. No user demographics are imported. No timestamp available.")
def amazon(folder,cat,name):
    p=DIR/folder
    d=pd.read_csv(p/"source_ratings.csv.gz",dtype={"user_id":str,"parent_asin":str}).rename(columns={"parent_asin":"item_id"})
    wanted=set(d.item_id)
    rows={}
    with gzip.open(p/"source_metadata.jsonl.gz","rt") as f:
        for line in f:
            m=json.loads(line); key=m.get("parent_asin")
            if key not in wanted:continue
            rows[key]={"item_id":key,"title":m.get("title") or key,"category":" / ".join(m.get("categories") or []),"description":flatten(m.get("description")),"features":flatten(m.get("features")),"store":m.get("store") or "","price":m.get("price")}
    return save(folder,name,d,pd.DataFrame(rows.values()),{"rating":"rating","timestamp":"timestamp","category":"category","text":["title","description","features"],"categorical":["category","store"],"numeric":["price"],"threshold":4},"https://amazon-reviews-2023.github.io/data_processing/5core.html",f"Official Amazon Reviews 2023 {cat} category 5-core deduplicated ratings, matched to the official item metadata. Only item-level metadata is retained; no aggregated ratings or review counts used as features.")
def movies():
    p=DIR/"movielens";p.mkdir(exist_ok=True)
    if (p/"source.zip").exists():
        with ZipFile(p/"source.zip") as z:
            d=read_zip(z,"ml-latest-small/ratings.csv",sep=",").rename(columns={"userId":"user_id","movieId":"item_id"})
            m=read_zip(z,"ml-latest-small/movies.csv",sep=",").rename(columns={"movieId":"item_id"})
            (p/"SOURCE_LICENSE.txt").write_bytes(z.read("ml-latest-small/README.txt"))
    else:
        d=pd.read_csv(p/"interactions.csv",dtype=str)
        m=pd.read_csv(p/"items.csv",dtype=str)
    return save("movielens","MovieLens Movies",d,m,{"rating":"rating","timestamp":"timestamp","category":"genres","text":["title"],"categorical":["genres"],"numeric":[],"threshold":4},"https://grouplens.org/datasets/movielens/latest/","MovieLens latest-small development dataset, retained under the accompanying source license.")
PREPARERS={
 "lastfm":lastfm,"delicious":delicious,"book-crossing":books,
 "amazon-all-beauty":lambda:amazon("amazon-all-beauty","All_Beauty","Amazon Beauty Products"),
 "amazon-industrial-scientific":lambda:amazon("amazon-industrial-scientific","Industrial_and_Scientific","Amazon Industrial & Scientific"),
 "movielens":movies
}
def prepare_selected(keys):
    manifest_path=DIR/"manifest.json"
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    by_id={r["id"]:r for r in manifest}
    for key in keys:
        rec=PREPARERS[key]();by_id[rec["id"]]=rec
        manifest_path.write_text(json.dumps(list(by_id.values()),indent=2))
    return list(by_id.values())
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets",nargs="+",choices=list(PREPARERS))
    args=p.parse_args();prepare_selected(args.datasets)
