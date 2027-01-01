import gzip
import numpy as np
import pandas as pd
import pytest
from tests.fixtures import example_data
from recsys.generic import Mapping,fit_custom,prepare,read_table,random_user_split,parse_time,suggest,types_for_features,feature_matrix

def test_csv_and_gzip_keep_identifiers():
    raw=b"userId,movieId,rating\n001,0005,4\n"
    for name,data in [("data.csv",raw),("data.csv.gz",gzip.compress(raw))]:
        d=read_table(data,name)
        assert d.userId.iloc[0]=="001" and d.movieId.iloc[0]=="0005"
        assert suggest(d.columns,"user")=="userId" and suggest(d.columns,"item")=="movieId"

def test_types_and_numeric_bins():
    _,meta=example_data()
    groups=types_for_features(meta,{"movieId"})
    assert "title" in groups["text"] and "genre" in groups["categorical"] and "release_year" in groups["numeric"]
    features=feature_matrix(meta,Mapping("u","i",numeric=("release_year",)))
    assert features.shape[0]==len(meta) and features.nnz>0

def test_two_tables_and_timestamp():
    r,m=example_data()
    model,cat,profiles,metrics=fit_custom(r,m,Mapping("userId","movieId","rating","timestamp","movieId","title","genre",("title","synopsis"),("genre",),("release_year",),4))
    assert metrics["ratings"]==640 and metrics["items"]==32
    assert metrics["test_sample_users"]>0 and metrics["validation_sample_users"]>0
    assert set(metrics["test_metrics"])=={"Popularity","Collaborative","Content","Hybrid"}
    seen=profiles[0]["seen"]; liked=profiles[0]["liked"]
    items,_=model.recommend(liked,seen)
    assert not (set(items)&set(seen))
    assert len(cat)==32

def test_combined_retail_implicit_random_split():
    r,m=example_data()
    d=r.merge(m,on="movieId").rename(columns={"userId":"customer","movieId":"sku","title":"product_name","genre":"department","release_year":"price"})
    d=d.drop(columns=["rating","timestamp"])
    model,cat,_,metrics=fit_custom(d,None,Mapping("customer","sku",title="product_name",category="department",text=("product_name","synopsis"),categorical=("department",),numeric=("price",)))
    assert metrics["split_strategy"].startswith("Per-user")
    assert metrics["validation"]==80 and metrics["test"]==80
    assert metrics["ratings"]==640 and model.content.nnz>0
    assert cat.title.str.contains("Film").all()

def test_validation_checks_and_disjoint_split():
    r,m=example_data()
    with pytest.raises(ValueError): prepare(r,m,Mapping("movieId","movieId",metadata_id="movieId"))
    with pytest.raises(ValueError): prepare(r,None,Mapping("userId","movieId",rating="rating",text=("rating",)))
    d,_,_,_=prepare(r,None,Mapping("userId","movieId"))
    x,y,z=random_user_split(d.reset_index(drop=True))
    assert len(x)+len(y)+len(z)==len(d)
    assert not (set(x.index)&set(y.index) or set(y.index)&set(z.index) or set(x.index)&set(z.index))
    assert parse_time(pd.Series(["1700000000"])).iloc[0]==1700000000000

def test_no_test_data_partial_feedback():
    d=pd.DataFrame({"customer":["a","a","b","b"],"sku":["1","2","2","3"]})
    _,_,_,metrics=fit_custom(d,None,Mapping("customer","sku"))
    assert metrics["test_metrics"]=={} and metrics["test_sample_users"]==0
