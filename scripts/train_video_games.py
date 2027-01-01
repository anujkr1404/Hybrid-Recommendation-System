"""Train the built-in Video Games model."""
import argparse
from pathlib import Path
from recsys.train import fit, ROOT
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"dataset")
    p.add_argument("--output",type=Path,default=ROOT/"artifacts")
    p.add_argument("--neighbors",type=int,default=80)
    p.add_argument("--eval-users",type=int,default=1000)
    p.add_argument("--k",type=int,default=10)
    a=p.parse_args();fit(a.dataset,a.output,a.neighbors,a.eval_users,a.k)
