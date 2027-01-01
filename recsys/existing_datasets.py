"""Local catalog of ready-to-use public datasets; no upload needed."""
import json
from pathlib import Path
from recsys.generic import read_table, Mapping, fit_custom
from recsys.recommender import Recommender
import pandas as pd
import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"dataset"/"additional-datasets"

def available():
    manifest=DATA/"manifest.json"
    records=[{"id":"video-games","name":"Amazon Video Games"}] if (ROOT/"artifacts"/"metrics.json").exists() else []
    if manifest.exists():
        for record in json.loads(manifest.read_text()):
            folder=DATA/record["path"]
            if all((folder/f).exists() for f in ("interactions.csv","items.csv","mapping.json")):
                records.append(record)
    return records

def data_path(key):
    match=next((r for r in available() if r["id"]==key and key!="video-games"),None)
    if match is None: raise ValueError("Dataset is not available locally.")
    folder=(DATA/match["path"]).resolve()
    if not folder.is_relative_to(DATA.resolve()): raise ValueError("Invalid local dataset path")
    return folder,match["name"]

def persist_model(folder,bundle):
    model,catalog,profiles,metrics=bundle
    tmp=folder/"model-building";tmp.mkdir(exist_ok=True)
    np.save(tmp/"popularity.npy",model.popularity)
    sparse.save_npz(tmp/"collaborative.npz",model.collaborative)
    sparse.save_npz(tmp/"content.npz",model.content)
    catalog.to_json(tmp/"catalog.json",orient="records")
    (tmp/"profiles.json").write_text(json.dumps(profiles))
    (tmp/"metrics.json").write_text(json.dumps(metrics,indent=2,default=float))
    target=folder/"model"
    if not target.exists(): tmp.rename(target)

def load_prepared(key,progress=lambda x:None):
    folder,name=data_path(key)
    output=folder/"model"
    if (output/"metrics.json").exists():
        return (Recommender.load(output),pd.DataFrame(json.loads((output/"catalog.json").read_text())),
                json.loads((output/"profiles.json").read_text()),json.loads((output/"metrics.json").read_text()))
    d=read_table((folder/"interactions.csv").read_bytes(),"interactions.csv")
    m=read_table((folder/"items.csv").read_bytes(),"items.csv")
    mapping=Mapping(**json.loads((folder/"mapping.json").read_text()))
    return fit_custom(d,m,mapping,name,progress=progress)

if __name__=="__main__":
    for record in available():
        key=record["id"]
        if key=="video-games":continue
        folder,_=data_path(key)
        if (folder/"model"/"metrics.json").exists():
            print("ALREADY TRAINED",key,flush=True);continue
        print("TRAINING",key,flush=True)
        try:
            bundle=load_prepared(key,print)
            persist_model(folder,bundle)
            print("VERIFIED",key,bundle[3]["test_sample_users"],"test users",flush=True)
        except Exception as exc:
            print("FAILED",key,type(exc).__name__,str(exc),flush=True)
