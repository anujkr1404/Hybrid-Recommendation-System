"""Download datasets from their source distributions, prepare and optionally train."""
import argparse
from pathlib import Path
import requests
from recsys.existing_datasets import DATA, ROOT, load_prepared, persist_model, data_path
from recsys.train import fit
from scripts.prepare_datasets import prepare_selected,PREPARERS

AMAZON="https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/"
def amazon_sources(cat,folder,original=False):
    return [(folder/(cat+".csv.gz" if original else "source_ratings.csv.gz"),AMAZON+"benchmark/5core/rating_only/"+cat+".csv.gz"),
            (folder/("meta_"+cat+".jsonl.gz" if original else "source_metadata.jsonl.gz"),AMAZON+"raw/meta_categories/meta_"+cat+".jsonl.gz")]
JOBS={
 "video-games":amazon_sources("Video_Games",ROOT/"dataset",True),
 "lastfm":[(DATA/"lastfm"/"source.zip","https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip")],
 "delicious":[(DATA/"delicious"/"source.zip","https://files.grouplens.org/datasets/hetrec2011/hetrec2011-delicious-2k.zip")],
 "book-crossing":[(DATA/"book-crossing"/"source.zip","https://cdn.freecodecamp.org/project-data/books/book-crossings.zip")],
 "amazon-all-beauty":amazon_sources("All_Beauty",DATA/"amazon-all-beauty"),
 "amazon-industrial-scientific":amazon_sources("Industrial_and_Scientific",DATA/"amazon-industrial-scientific"),
 "movielens":[(DATA/"movielens"/"source.zip","https://files.grouplens.org/datasets/movielens/ml-latest-small.zip")],
}
def fetch(path,url):
    if path.exists():
        print("Using local",path.name,flush=True);return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".part")
    print("Downloading",url,flush=True)
    with requests.get(url,stream=True,timeout=(20,120)) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1024*1024): f.write(chunk)
    tmp.replace(path)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",choices=["all",*JOBS],default=["movielens"])
    parser.add_argument("--no-pretrain",action="store_true",help="Prepare tables only; Video Games requires subsequent training. Other models fit on selection.")
    args=parser.parse_args()
    keys=list(JOBS) if "all" in args.datasets else list(dict.fromkeys(args.datasets))
    errors=[]
    for key in keys:
        try:
            folder=DATA/key
            prepared=all((folder/f).exists() for f in ("interactions.csv","items.csv","mapping.json"))
            if key=="video-games":
                for path,url in JOBS[key]:fetch(path,url)
                if not args.no_pretrain and not (ROOT/"artifacts"/"metrics.json").exists():
                    fit(ROOT/"dataset",ROOT/"artifacts",80,1000,10)
            else:
                if not prepared:
                    for path,url in JOBS[key]:fetch(path,url)
                    prepare_selected([key])
                if not args.no_pretrain and not (folder/"model"/"metrics.json").exists():
                    bundle=load_prepared(key,print)
                    persist_model(folder,bundle)
            print("READY",key,flush=True)
        except Exception as exc:
            errors.append((key,str(exc)));print("FAILED",key,str(exc),flush=True)
    if errors: raise SystemExit("Some datasets failed: "+repr(errors))
if __name__=="__main__": main()
