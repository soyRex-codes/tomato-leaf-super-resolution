"""Commit the paired protocol, then run validation before the test partition."""
from pathlib import Path
import argparse
import json
from tomato_cv.downstream import create_plan, run_partition


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='mps')
    parser.add_argument('--release',type=Path)
    parser.add_argument('--proposal',type=Path)
    parser.add_argument('--split',choices=['val','test'])
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    destination=args.output.resolve()
    if not destination.is_relative_to(root):parser.error('Output must remain inside project')
    if args.split:
        result=run_partition(root,destination,args.split)
        print(json.dumps({'conditions':result['conditions'],'paired':result['paired_vs_bicubic']},indent=2))
    else:
        if args.release is None or args.proposal is None:parser.error('Plan requires --release and --proposal')
        create_plan(root,args.release.resolve(),args.proposal.resolve(),destination/'plan.json',args.device)
        print('Protocol committed; run --split val, then --split test after the validation gate passes.')

if __name__=='__main__':main()
