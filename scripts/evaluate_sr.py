from pathlib import Path
from tomato_cv.cli import evaluate_main
if __name__=='__main__':evaluate_main('super_resolution',Path(__file__).resolve().parents[1])
