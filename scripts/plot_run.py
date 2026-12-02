"""Plot a run's recorded curves without inventing missing measurements."""
import argparse
import csv
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/tmp/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'artifacts/tmp/cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rows(path):
    with path.open() as stream:return list(csv.DictReader(stream))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    run=args.run.resolve()
    if not run.is_relative_to(ROOT):raise ValueError('Run outside project')
    cfg=json.loads((run/'config.json').read_text());steps=rows(run/'steps.csv');validation=rows(run/'validation.csv')
    if not steps:raise ValueError('No training measurements to plot')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    axes[0].plot([int(r['global_step']) for r in steps],[float(r['train_loss']) for r in steps])
    axes[0].set(xlabel='Optimizer update',ylabel='Training loss',title='Loss per update')
    if cfg['task']=='classification':
        epochs=rows(run/'epochs.csv')
        if epochs:
            x=[int(r['epoch'])+1 for r in epochs]
            axes[1].plot(x,[float(r['train_accuracy']) for r in epochs],label='Train without augmentation')
            axes[1].plot(x,[float(r['val_accuracy']) for r in epochs],label='Validation')
        axes[1].set(xlabel='Completed epoch',ylabel='Accuracy',ylim=(0,1),title='Deterministic partition accuracy')
    else:
        if validation:axes[1].plot([int(r['global_step']) for r in validation],[float(r['val_psnr_db']) for r in validation],label='DIV2K validation')
        axes[1].set(xlabel='Optimizer update',ylabel='Y-channel PSNR dB',title='Held-out validation PSNR')
    if validation:axes[1].legend()
    for axis in axes:axis.grid(alpha=.25)
    label='SMOKE VERIFICATION ONLY' if cfg['mode']=='smoke' else 'Formal experiment'
    fig.suptitle(f'{cfg["run_id"]}: {label}');fig.tight_layout()
    (run/'figures').mkdir(exist_ok=True)
    fig.savefig(run/'figures/learning_curves.png',dpi=160);plt.close(fig)
    print(run/'figures/learning_curves.png')
