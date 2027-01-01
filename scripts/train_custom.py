"""Train a mapped dataset offline with the same engine as the dashboard."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy import sparse
from recsys.generic import Mapping,read_table,fit_custom

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("interactions",type=Path)
    p.add_argument("--metadata",type=Path)
    p.add_argument("--mapping",required=True,type=Path,help="Mapping JSON or downloaded evaluation report containing a mapping object")
    p.add_argument("--output",type=Path,default=Path("custom-artifacts"))
    args=p.parse_args()
    if args.output.resolve()==(Path(__file__).resolve().parents[1]/"artifacts").resolve():
        p.error("Choose a separate output to preserve the built-in dataset.")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Choose a new empty output folder to preserve an earlier model.")
    cfg=json.loads(args.mapping.read_text())
    mapping=Mapping(**cfg.get("mapping",cfg))
    d=read_table(args.interactions.read_bytes(),args.interactions.name)
    meta=read_table(args.metadata.read_bytes(),args.metadata.name) if args.metadata else None
    model,catalog,profiles,metrics=fit_custom(d,meta,mapping,args.interactions.stem,print)
    args.output.mkdir(parents=True,exist_ok=True)
    np.save(args.output/"popularity.npy",model.popularity)
    sparse.save_npz(args.output/"collaborative.npz",model.collaborative)
    sparse.save_npz(args.output/"content.npz",model.content)
    catalog.to_json(args.output/"catalog.json",orient="records")
    (args.output/"profiles.json").write_text(json.dumps(profiles))
    (args.output/"metrics.json").write_text(json.dumps(metrics,indent=2,default=float))
    print(f"Saved to {args.output}")

if __name__=="__main__": main()
