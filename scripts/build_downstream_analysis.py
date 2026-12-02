"""Independently audit paired outputs and generate traceable case images."""
from pathlib import Path
import csv,json,os,hashlib,argparse
import numpy as np
from PIL import Image
import torch
from tomato_cv.downstream import canonical_image,classifier_tensor,low_resolution,output_image,METHODS,summarize_predictions
from tomato_cv.evaluation import rgb_to_y,resize_plane
from tomato_cv.release import load_evaluation_checkpoint
from tomato_cv.io import file_sha256
R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--evaluation',type=Path,required=True)
args=parser.parse_args()
D=args.evaluation.resolve()
if not D.is_relative_to(R):parser.error('Evaluation must remain inside project')
plan=json.loads((D/'plan.json').read_text());device=plan['device']
B=D;V=D/'figures';V.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(B/'matplotlib')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
for font in Path('/System/Library/Fonts/Supplemental').glob('Times New Roman*.ttf'):fontManager.addfont(str(font))
plt.rcParams.update({'font.family':'Times New Roman','font.size':12})
def rows(p):return list(csv.DictReader(p.open()))
allresults={}
for split in ['val','test']:
 original=json.loads((D/split/'summary.json').read_text());records=rows(D/split/'predictions.csv')
 recomputed=summarize_predictions(records)
 assert original['conditions']==recomputed['conditions']
 assert original['paired_vs_bicubic']==recomputed['paired_vs_bicubic']
 quality=rows(D/split/'quality.csv')
 for rec in original['quality']:
  matches=[x for x in quality if int(x['scale'])==rec['scale'] and x['method']==rec['method']]
  for measure in ['psnr_db','ssim']:assert abs(float(np.mean([float(x[measure]) for x in matches]))-rec[measure])<1e-12
 allresults[split]=original
records=rows(D/'test/predictions.csv');by={(int(x['scale']),x['method'],x['path']):x for x in records}
paths=[x['path'] for x in records if x['method']=='clean']
cases=[]
for kind in ['helpful','harmful']:
 for scale in [3,2]:
  candidates=[]
  for path in paths:
   a=by[scale,'B',path];b=by[scale,'bicubic',path];truth=a['true_label']
   if (kind=='helpful' and a['predicted_label']==truth and b['predicted_label']!=truth) or (kind=='harmful' and a['predicted_label']!=truth and b['predicted_label']==truth):candidates.append(path)
  if candidates:
   cases.append({'kind':kind,'scale':scale,'path':sorted(candidates)[0],'selection':'lexicographically first B-versus-bicubic correction or introduced error, prefer factor 3'})
   break
rng=np.random.default_rng(42)
for i in sorted(rng.choice(len(paths),size=2,replace=False).tolist()):cases.append({'kind':'random','scale':3,'path':paths[i],'selection':'seed-42 random sample of two test paths in locked manifest order'})
classes=json.loads((R/'artifacts/manifests/class_to_index.json').read_text());names={v:k.replace('Tomato___','').replace('_',' ') for k,v in classes.items()}
short={0:'Bacterial spot',1:'Early blight',2:'Late blight',3:'Leaf Mold',4:'Septoria',5:'Spider mites',6:'Yellow curl virus',7:'Healthy'}
release=json.loads((R/plan['release']).read_text())
torch.set_num_threads(4)
models={m['run_id']:load_evaluation_checkpoint(R,R/m['checkpoint'],device)[0] for m in release['models'] }
for idx,case in enumerate(cases):
 path=case['path'];scale=case['scale'];truth=int(by[0,'clean',path]['true_label'])
 with Image.open(R/path) as im:hr=canonical_image(im)
 lr=low_resolution(np.asarray(hr,dtype=np.float64)/255,scale);y=rgb_to_y(lr);bic=resize_plane(y,(252,252))
 images=[hr,Image.fromarray(np.rint(lr*255).astype(np.uint8)).resize((252,252),Image.Resampling.NEAREST)]
 titles=['Clean reference','LR observation'];preds=[by[0,'clean',path]['predicted_label'],None]
 with torch.inference_mode():
  x=torch.from_numpy(y[None,None].astype(np.float32)).to(device);skip=torch.from_numpy(bic[None,None].astype(np.float32)).to(device)
  for method in METHODS:
   if method=='bilinear':out=resize_plane(y,(252,252),'bilinear')
   elif method=='bicubic':out=bic
   else:
    net=models[f'S-{method}{scale}'];out=(net(x,bicubic=skip) if net.residual else net(x))[0,0].cpu().numpy().astype(np.float64);out=np.clip(out,0,1)
   images.append(output_image(lr,out));titles.append({'A':'Model A','B':'Model B'}.get(method,method.title()));preds.append(by[scale,method,path]['predicted_label'])
 with torch.inference_mode():
  actual=models['B02'](torch.stack([classifier_tensor(im,'imagenet') for im in [images[0]]+images[2:]]).to(device)).argmax(1).cpu().tolist()
  assert actual==[int(preds[0])]+[int(p) for p in preds[2:]], 'Regenerated example labels differ from scored predictions'
 case['regenerated_labels_verified']=True
 fig,axes=plt.subplots(1,6,figsize=(12,2.8))
 for j,(ax,im,title,pred) in enumerate(zip(axes,images,titles,preds)):
  ax.imshow(im);ax.axis('off');ax.set_title(title,fontsize=16)
  if pred is not None:
   label=short[int(pred)];correct=int(pred)==truth
   ax.text(.5,-.06,label,transform=ax.transAxes,ha='center',va='top',fontsize=14,color='#1D6C37' if correct else '#A11E1E')
  im.save(V/f'downstream_{idx}_{j}.png')
 fig.suptitle(f"{case['kind'].capitalize()} example, {scale}x, true category: {short[truth]}",fontsize=16)
 fig.subplots_adjust(left=.01,right=.99,bottom=.17,top=.79,wspace=.08)
 fig.savefig(V/f'downstream_case_{idx}.png',dpi=180);plt.close(fig)
 case|={'true_label':truth,'true_name':short[truth],'predictions':[None if p is None else int(p) for p in preds],'prediction_names':[None if p is None else short[int(p)] for p in preds],'figure':f'downstream_case_{idx}.png','input_sha256':file_sha256(R/path)}
# Plot measured quality against recognition, without a causal association claim.
fig,axes=plt.subplots(1,2,figsize=(10.5,3.8))
for ax,scale in zip(axes,[2,3]):
 for method,color in zip(METHODS,['#777777','#222222','#1E6A9F','#D94708']):
  c=next(x for x in allresults['test']['conditions'] if x['scale']==scale and x['method']==method)
  q=next(x for x in allresults['test']['quality'] if x['scale']==scale and x['method']==method)
  ax.scatter(q['psnr_db'],100*c['accuracy'],color=color,s=35)
  ax.annotate(method,(q['psnr_db'],100*c['accuracy']),xytext=(5,4),textcoords='offset points')
 ax.set_title(f'{scale}x, same 2,286 test images');ax.set_xlabel('Mean leaf Y PSNR (dB)');ax.set_ylabel('Classifier accuracy (%)');ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(V/'downstream_quality_accuracy.png',dpi=180);plt.close(fig)
allresults['cases']=cases
allresults['verification']={'independent_csv_reaggregation':True,'per_image_probabilities_and_pair_identity_verified':True,'quality_means_recomputed':True,
 'plan_sha256':file_sha256(D/'plan.json'),'input_and_checkpoint_hashes':'see val/verified.json and test/verified.json',
 'case_selection':'illustrative changed cases selected by declared first-match rule after scoring; two random examples use seed 42',
 'confidence_intervals':'paired cluster percentile intervals, 2,000 resamples, seed 42; descriptive, not multiplicity-adjusted'}
(D/'analysis.json').write_text(json.dumps(allresults,indent=2))
print(json.dumps({'test_conditions':allresults['test']['conditions'],'paired':allresults['test']['paired_vs_bicubic'],'quality':allresults['test']['quality'],'cases':cases},indent=2))
