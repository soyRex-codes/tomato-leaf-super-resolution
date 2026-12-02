from pathlib import Path
from tomato_cv.cli import train_main
if __name__=='__main__':train_main('classification',Path(__file__).resolve().parents[1])
