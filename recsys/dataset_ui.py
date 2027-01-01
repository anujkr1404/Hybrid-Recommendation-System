"""Guided Streamlit dataset upload and mapping interface."""
import hashlib
import json
import numpy as np
import pandas as pd
import streamlit as st
from recsys.generic import Mapping,read_table,suggest,types_for_features,fit_custom

FORMATS=["csv","tsv","gz","json","jsonl","ndjson","parquet"]
def parse_uploaded(data,name):
    return read_table(data,name)

def mapped_select(label,options,default,key,help_text=None,none="Not mapped"):
    choices=[None,*list(options)]
    return st.selectbox(label,choices,index=choices.index(default) if default in choices else 0,
                        format_func=lambda x:none if x is None else x,key=key,help=help_text)

def setup_dataset():
    """Return a trained session bundle, or None until setup is completed."""
    if "custom_bundle" in st.session_state and not st.session_state.get("custom_configure",False):
        bundle=st.session_state.custom_bundle
        a,b=st.columns([3,1],vertical_alignment="center")
        a.success("Active custom dataset: "+bundle[3]["dataset_name"])
        if b.button("Configure / upload new dataset",use_container_width=True):
            st.session_state.custom_configure=True
            st.rerun()
        return bundle
    st.subheader("Dataset setup")
    st.caption("Upload interaction history and optional item details, confirm the mapping, then fit and evaluate the same four recommendation methods.")
    st.info("Minimum requirements: a user ID and an item ID per interaction; product-level features improve content recommendations. A timestamp enables a chronological evaluation.")
    with st.container(border=True):
        st.markdown("**01 · Upload data**")
        a,b=st.columns(2)
        ratings=a.file_uploader("Interactions (required)",type=FORMATS,key="upload_interactions",help="One row per review, click, purchase or user-item interaction.")
        details=b.file_uploader("Item details (optional)",type=FORMATS,key="upload_metadata",help="Separate catalog table with a matching item ID. Leave blank if item features are already in the interactions file.")
        if "custom_bundle" in st.session_state:
            if st.button("Return to previously trained dataset"):
                st.session_state.custom_configure=False;st.rerun()
    if ratings is None:
        st.caption("Supported formats: CSV, TSV, gzip-compressed CSV/TSV/JSONL, JSON, JSONL and Parquet. Files are processed on your machine.")
        return None
    try:
        raw=ratings.getvalue()
        meta_raw=details.getvalue() if details else b""
        fingerprint=hashlib.sha256(ratings.name.encode()+raw+b"\0"+(details.name.encode() if details else b"")+meta_raw).hexdigest()[:14]
        cache=st.session_state.get("custom_upload_cache")
        if cache is not None and cache[0]==fingerprint:
            _,d,meta=cache
        else:
            d=parse_uploaded(raw,ratings.name)
            meta=parse_uploaded(meta_raw,details.name) if details else None
            st.session_state.custom_upload_cache=(fingerprint,d,meta)
        default_name=ratings.name.rsplit(".",1)[0]
    except Exception as exc:
        st.error(f"Unable to read the dataset: {exc}");return None
    key=lambda field:"map_"+fingerprint+"_"+field
    with st.container(border=True):
        st.markdown("**02 · Review & confirm column mapping**")
        st.caption(f"{len(d):,} interaction rows × {len(d.columns)} columns"+(f" · {len(meta):,} catalog rows" if meta is not None else " · Combined table"))
        name=st.text_input("Dataset name",value=default_name,key=key("name"))
        a,b,c,z=st.columns(4)
        with a: user=mapped_select("User ID (required)",d.columns,suggest(d.columns,"user"),key("user"))
        with b: item=mapped_select("Item ID (required)",d.columns,suggest(d.columns,"item"),key("item"))
        with c: rating=mapped_select("Feedback / rating",d.columns,suggest(d.columns,"rating"),key("rating"),none="Implicit: every row is positive",help_text="Map numeric ratings, quantities, or interaction strength. Leave unmapped for implicit positive events.")
        with z: ts=mapped_select("Timestamp (optional)",d.columns,suggest(d.columns,"timestamp"),key("timestamp"),none="No timestamp")
        if not user or not item:
            st.warning("Select a distinct user ID and item ID column.");return None
        if len({c for c in (user,item,rating,ts) if c})!=len([c for c in (user,item,rating,ts) if c]):
            st.error("Each interaction role must use a different column.");return None
        threshold=4.0
        if rating:
            num=pd.to_numeric(d[rating],errors="coerce").dropna()
            num=num[np.isfinite(num)]
            if len(num):
                mn,mx=float(num.min()),float(num.max())
                initial=4.0 if mn>=1 and mx==5 else 1.0 if mn>=0 and mx<=1 else float(num.median())
                threshold=st.number_input("Positive feedback threshold (≥)",value=initial,key=key("threshold_"+rating),help=f"Observed numeric range: {mn:g} to {mx:g}. Ratings at or above this threshold are treated as liked.")
                st.caption(f"Numeric range: {mn:g}–{mx:g} · {(num>=threshold).sum():,} positive rows")
            else:
                st.error("The selected feedback column is not numeric. Choose a numeric column or implicit positive feedback.");return None
        source=meta if meta is not None else d
        mid=mapped_select("Catalog item ID (join key)",source.columns,suggest(source.columns,"item") or (item if item in source else None),key("catalog_id")) if meta is not None else item
        if not mid:
            st.warning("Choose the item ID column in your catalog.");return None
        if meta is not None:
            excluded={mid}
        else: excluded={user,item,rating,ts}
        usable=[col for col in source.columns if col not in excluded]
        a,b=st.columns(2)
        with a: title=mapped_select("Item display name",usable,suggest(usable,"title"),key("title_"+str(mid)),none="Use item ID")
        with b: category=mapped_select("Display category (optional)",usable,suggest(usable,"category"),key("category_"+str(mid)),none="No category")
        with st.expander("Preview input schema and sample rows"):
            st.dataframe(d.head(5),use_container_width=True)
            if meta is not None: st.dataframe(meta.head(5),use_container_width=True)
    with st.container(border=True):
        st.markdown("**03 · Confirm item features**")
        st.caption("Automatically suggested by column names, value types and cardinality. Review these selections: use item-level information only, never user attributes, IDs, feedback outcomes or future-derived statistics.")
        guesses=types_for_features(source,excluded)
        signature=hashlib.sha256(str(sorted(str(c) for c in excluded)).encode()).hexdigest()[:8]
        a,b,c=st.columns(3)
        text=a.multiselect("Text features · TF-IDF",usable,default=guesses["text"],key=key("text_"+signature))
        cats=b.multiselect("Categorical features · one-hot",usable,default=guesses["categorical"],key=key("categorical_"+signature))
        numeric=c.multiselect("Numeric features · quantile bins",usable,default=guesses["numeric"],key=key("numeric_"+signature))
        if not text and not cats and not numeric:
            st.warning("No content features selected; the content-based method will use the popularity fallback.")
        if len(text+cats+numeric)!=len(set(text+cats+numeric)):
            st.error("A content feature must belong to exactly one group.");return None
        st.caption("Without timestamps, evaluation uses a reproducible per-user holdout. For timestamps, it uses a chronological split. Low or missing evaluation coverage is reported, not hidden.")
        ready=st.checkbox("I have reviewed the mapping and item features",key=key("reviewed"))
        start=st.button("Train and evaluate dataset",type="primary",use_container_width=True,disabled=not ready)
    if start:
        mapping=Mapping(user,item,rating,ts,mid if meta is not None else None,title,category,tuple(text),tuple(cats),tuple(numeric),float(threshold))
        status=st.status("Training recommendation models",expanded=True)
        try:
            with status:
                bundle=fit_custom(d,meta,mapping,name.strip() or default_name,progress=st.write)
            status.update(label="Models trained and evaluated",state="complete")
            st.session_state.custom_bundle=bundle
            st.session_state.pop("custom_upload_cache",None)
            st.session_state.custom_configure=False
            st.session_state.custom_revision=st.session_state.get("custom_revision",0)+1
            st.rerun()
        except Exception as exc:
            status.update(label="Dataset could not be trained",state="error")
            st.error(str(exc))
    return None
