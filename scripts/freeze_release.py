import argparse
from pathlib import Path
from tomato_cv.release import freeze_release
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='append',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();freeze_release(Path(__file__).resolve().parents[1],args.run,args.output);print(args.output)
