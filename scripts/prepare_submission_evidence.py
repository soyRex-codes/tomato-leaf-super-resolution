"""Prepare presentation/report evidence from frozen, completed results only."""
from pathlib import Path
import csv,json,os,argparse
import numpy as np
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--evaluations',type=Path,required=True)
args=parser.parse_args()
BUILD=ROOT/'artifacts/submission_evidence';BUILD.mkdir(parents=True,exist_ok=True)
OUT=BUILD/'evidence';OUT.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(BUILD/'matplotlib');os.environ['XDG_CACHE_HOME']=str(BUILD/'cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager,FontProperties
for f in Path('/System/Library/Fonts/Supplemental').glob('Times New Roman*.ttf'):fontManager.addfont(str(f))
plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
from tomato_cv.sr_data import load_rgb,aligned_hr
from tomato_cv.evaluation import rgb_to_y,resize_plane,reconstruct_rgb
def rows(p):return list(csv.DictReader(p.open()))
def save(fig,name):fig.savefig(OUT/name,dpi=170,bbox_inches='tight',facecolor='white');plt.close(fig)
Q=ROOT/json.loads((ROOT/'artifacts/checks/active_experiment_queue.json').read_text())['queue']
E=args.evaluations.resolve()
classifier_id=next(r['run_id'] for r in json.loads((E/'evaluation_completed.json').read_text())['results'] if r['task']=='classification')
clf=[];sr=[]
for entry in json.loads((Q/'queue_plan.json').read_text())['runs']:
 n=entry['run_id'];d=Q/n;cfg=json.loads((d/'config.json').read_text());summary=json.loads((d/'summary.json').read_text())
 if cfg['task']=='classification':
  epochs=rows(d/'epochs.csv');last=epochs[-1]
  best=summary['best'];clf.append({'id':n,'architecture':cfg['architecture'],'augmentation':cfg['augmentation'],
   'learning_rate':cfg['learning_rate'],'weight_decay':cfg['weight_decay'],'selected_epoch':best['epoch']+1,
   'selected_train_accuracy':best['train_accuracy'],'selected_val_accuracy':best['val_accuracy'],
   'last_train_accuracy':float(last['train_accuracy']),'last_val_accuracy':float(last['val_accuracy']),
   'epochs':[{k:float(v) for k,v in r.items()} for r in epochs]})
 else:sr.append({'id':n,**summary['best']})
 # Preserve every measured iteration in loss plots. Curves stay in the report appendix.
 steps=rows(d/'steps.csv');val=rows(d/'validation.csv')
 fig,axs=plt.subplots(1,2,figsize=(10.8,3.65))
 axs[0].plot([int(r['global_step']) for r in steps],[float(r['train_loss']) for r in steps],lw=.55,color='#B95717')
 axs[0].set(xlabel='Optimizer update',ylabel='Training loss',title='Every recorded training update')
 if cfg['task']=='classification':
  for key,label,color,style in [('train_accuracy','Training','#343434','-'),('val_accuracy','Validation','#C45C16','--')]:
   axs[1].plot([int(r['epoch'])+1 for r in epochs],[float(r[key])*100 for r in epochs],label=label,color=color,ls=style)
  axs[1].set(xlabel='Completed epoch',ylabel='Accuracy (%)',title='Deterministic train and validation accuracy')
 else:
  axs[1].plot([int(r['global_step']) for r in val],[float(r['val_psnr_db']) for r in val],color='#C45C16',label='DIV2K validation')
  axs[1].set(xlabel='Optimizer update',ylabel='PSNR (dB)',title='Full-image held-out validation')
 for ax in axs:ax.grid(alpha=.16)
 axs[1].legend();fig.suptitle(f'{n}: full-budget training evidence',fontsize=14)
 fig.tight_layout(rect=[0,0,1,.94]);save(fig,f'{n}_curves.png')

labels=['Bacterial spot','Early blight','Late blight','Leaf mold','Septoria leaf spot','Spider mites','Yellow leaf curl virus','Healthy']
pred=rows(E/f'{classifier_id}_test/predictions.csv');manifest=rows(ROOT/'artifacts/manifests/leaf_splits.csv')
rng=np.random.default_rng(42);chosen=rng.choice(len(pred),8,replace=False)
def leaf_grid(examples,name,title):
 fig,axs=plt.subplots(2,4,figsize=(11,6.3))
 for ax,row in zip(axs.flat,examples):
  ax.imshow(load_rgb(ROOT/row['path']));ax.axis('off')
  ax.set_title(f"True: {labels[int(row['true_label'])]}\nPredicted: {labels[int(row['predicted_label'])]}",fontsize=10)
 for ax in list(axs.flat)[len(examples):]:ax.axis('off')
 fig.suptitle(title,fontsize=14);fig.subplots_adjust(top=.86,hspace=.33,wspace=.12,bottom=.02,left=.01,right=.99)
 save(fig,name)
leaf_grid([pred[i] for i in chosen],'classifier_random_examples.png','Eight test examples sampled with seed 42')
correct=[]
for k in range(8):correct.append(next(r for r in pred if int(r['true_label'])==k and r['true_label']==r['predicted_label']))
leaf_grid(correct,'classifier_correct_examples.png','One correctly classified test example per category')
fig,axs=plt.subplots(2,4,figsize=(11,6.1))
for k,ax in enumerate(axs.flat):
 row=next(r for r in manifest if r['split']=='train' and int(r['class_index'])==k)
 ax.imshow(load_rgb(ROOT/row['path']));ax.set_title(labels[k],fontsize=11);ax.axis('off')
fig.subplots_adjust(top=.92,hspace=.3,wspace=.12,bottom=.02,left=.01,right=.99);save(fig,'dataset_examples.png')

# All five Set5 images at both factors. Every method shares one center window.
records=rows(ROOT/'artifacts/manifests/sr_pairs.csv');grids=[]
for scale in [2,3]:
 for row in [r for r in records if r['dataset']=='Set5' and int(r['scale'])==scale]:
  ident=row['image_id'];low=load_rgb(ROOT/row['lr_path']);high=aligned_hr(load_rgb(ROOT/row['hr_path']),low,scale)
  h,w=high.shape[:2];y=rgb_to_y(low)
  values=[low,high,reconstruct_rgb(low,resize_plane(y,(h,w),'bilinear')),reconstruct_rgb(low,resize_plane(y,(h,w),'bicubic'))]
  for variant in ['A','B']:values.append(load_rgb(E/f'S-{variant}{scale}_Set5/images/{ident}_predicted_rgb.png'))
  patch=min(96,(min(h,w)//scale)*scale);top=((h-patch)//(2*scale))*scale;left=((w-patch)//(2*scale))*scale
  fig,axs=plt.subplots(2,6,figsize=(14,5.2))
  for j,(v,label) in enumerate(zip(values,['Low resolution','Ground truth','Bilinear','Bicubic',f'Model A{scale}',f'Model B{scale}'])):
   axs[0,j].imshow(v,interpolation='nearest' if j==0 else 'none');axs[0,j].set_title(label,fontsize=12)
   crop=v[top//scale:(top+patch)//scale,left//scale:(left+patch)//scale] if j==0 else v[top:top+patch,left:left+patch]
   axs[1,j].imshow(crop,interpolation='nearest')
   axs[0,j].axis('off');axs[1,j].axis('off')
  fig.suptitle(f'Set5 image {ident}, {scale}x enlargement',fontsize=15)
  fig.text(.5,.015,f'LR: {low.shape[1]} x {low.shape[0]} pixels. Detail: aligned {patch} x {patch} HR-pixel center window. Nearest-neighbor display for LR.',ha='center',fontsize=11)
  fig.tight_layout(rect=[0,.07,1,.93]);name=f'Set5_{ident}_{scale}x.png';save(fig,name);grids.append(name)

# Slide-ready detail strip, still grounded in the frozen Set5 output.
row=next(r for r in records if r['dataset']=='Set5' and r['image_id']=='002' and r['scale']=='3')
low=load_rgb(ROOT/row['lr_path']);high=aligned_hr(load_rgb(ROOT/row['hr_path']),low,3);h,w=high.shape[:2]
bil=reconstruct_rgb(low,resize_plane(rgb_to_y(low),(h,w),'bilinear'));bic=reconstruct_rgb(low,resize_plane(rgb_to_y(low),(h,w),'bicubic'))
a=load_rgb(E/'S-A3_Set5/images/002_predicted_rgb.png');b=load_rgb(E/'S-B3_Set5/images/002_predicted_rgb.png')
top=((h-96)//6)*3;left=((w-96)//6)*3
for name,value in [('hr',high),('bilinear',bil),('bicubic',bic),('a3',a),('b3',b)]:
 Image.fromarray(np.rint(value[top:top+96,left:left+96]*255).astype(np.uint8)).save(OUT/f'detail_{name}.png')
Image.fromarray(np.rint(low[top//3:(top+96)//3,left//3:(left+96)//3]*255).astype(np.uint8)).save(OUT/'detail_lr.png')
healthy=next(r for r in manifest if r['split']=='train' and r['class_index']=='7')
Image.open(ROOT/healthy['path']).convert('RGB').save(OUT/'leaf_photo.jpg')

data={'classification':clf,'sr_validation':sr,'sr_final':rows(E/'sr_comparison.csv'),
 'classifier_test':json.loads((E/f'{classifier_id}_test/metrics.json').read_text())['metrics'],
 'per_class':rows(E/'classifier_per_class.csv'),'set5_figures':grids,
 'random_example_indices':[int(i) for i in chosen],
 'random_example_errors':sum(pred[i]['true_label']!=pred[i]['predicted_label'] for i in chosen),
 'parameters':{'shallow':390952,'deep':1175272,'residual':1219336,'resnet18':11180616,'regnet_y_400mf':3906672,'sr':12809}}
(BUILD/'verified-data.json').write_text(json.dumps(data,indent=2))
print('Prepared curves for all 12 runs, 10 Set5 grids, correct/random classifier examples, and verified numeric tables.')
