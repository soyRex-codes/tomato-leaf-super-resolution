"""Paired, frozen-model leaf degradation experiment; no training or selection.

The protocol is committed to disk before validation. Test requires a successful
validation reproduction gate. Each split_group is the paired bootstrap unit,
keeping linked physical leaves and exact duplicates together.
"""
from __future__ import annotations
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms as T
from tomato_cv.datasets import LeafDataset
from tomato_cv.evaluation import rgb_to_y, resize_plane, reconstruct_rgb, evaluate_y
from tomato_cv.io import file_sha256, save_json, write_csv
from tomato_cv.release import load_evaluation_checkpoint, require_released
from tomato_cv.validation import classification_metrics

METHODS = ('bilinear', 'bicubic', 'A', 'B')
SOURCE_FILES = ('src/tomato_cv/downstream.py', 'scripts/evaluate_downstream.py')


def canonical_image(image: Image.Image) -> Image.Image:
    return image.convert('RGB').resize((252, 252), Image.Resampling.BILINEAR)


def classifier_tensor(image: Image.Image, normalization: str) -> torch.Tensor:
    if normalization != 'imagenet':
        raise ValueError('This released paired experiment requires ImageNet normalization')
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    return T.functional.normalize(T.functional.to_tensor(image), [.485,.456,.406], [.229,.224,.225])


def low_resolution(rgb: np.ndarray, scale: int) -> np.ndarray:
    if scale not in (2, 3) or rgb.shape != (252,252,3):
        raise ValueError('Expected canonical RGB and factor 2 or 3')
    return np.stack([resize_plane(rgb[...,k], (252//scale,252//scale), downsample=True) for k in range(3)], axis=-1)


def output_image(lr: np.ndarray, y: np.ndarray) -> Image.Image:
    # Common chroma reconstruction and common integer rounding for every method.
    return Image.fromarray(np.rint(reconstruct_rgb(lr,y)*255).astype(np.uint8), 'RGB')


def paired_bootstrap(groups, delta_correct, *, resamples=2000, seed=42) -> dict:
    groups=np.asarray(groups);delta=np.asarray(delta_correct,dtype=np.int64)
    if groups.ndim!=1 or delta.shape!=groups.shape or not len(groups) or not np.isin(delta,[-1,0,1]).all():
        raise ValueError('Invalid paired cluster observations')
    names,inverse=np.unique(groups,return_inverse=True);g=len(names)
    sizes=np.bincount(inverse);totals=np.bincount(inverse,weights=delta)
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(g,np.full(g,1/g),size=resamples)
    differences=100*(weights@totals)/(weights@sizes)
    lo,hi=np.percentile(differences,[2.5,97.5])
    return {'delta_accuracy_pp':float(100*delta.mean()),'ci95_low_pp':float(lo),'ci95_high_pp':float(hi),
            'clusters':g,'resamples':resamples,'seed':seed,'unit':'locked_split_group'}


def summarize_predictions(records: list[dict]) -> dict:
    conditions={}
    for r in records:
        key=(int(r['scale']),r['method']);conditions.setdefault(key,[]).append(r)
    if set(conditions)!={(0,'clean')}|{(s,m) for s in (2,3) for m in METHODS}:
        raise ValueError('Incomplete experimental conditions')
    clean={r['path']:r for r in conditions[(0,'clean')]}
    if len(clean)!=len(conditions[(0,'clean')]):raise ValueError('Duplicate image identity')
    summaries=[];comparisons=[]
    for (scale,method),rows in sorted(conditions.items()):
        indexed={r['path']:r for r in rows}
        if set(indexed)!=set(clean) or len(indexed)!=len(rows):raise ValueError('Unpaired or duplicated conditions')
        confusion=np.zeros((8,8),dtype=np.int64)
        for path,r in indexed.items():
            if (r['true_label'],r['split_group'])!=(clean[path]['true_label'],clean[path]['split_group']):raise ValueError('Pair identity changed')
            probs=np.array([float(r[f'p_{k}']) for k in range(8)])
            if not np.isfinite(probs).all() or (probs<0).any() or abs(probs.sum()-1)>2e-6:raise ValueError('Invalid probabilities')
            if int(r['predicted_label'])!=int(probs.argmax()):raise ValueError('Probability/label mismatch')
            confusion[int(r['true_label']),int(r['predicted_label'])]+=1
        summaries.append({'scale':scale,'method':method,'images':len(rows),'correct':int(np.trace(confusion)),**classification_metrics(confusion)})
        if scale and method!='bicubic':
            base={r['path']:r for r in conditions[(scale,'bicubic')]}
            delta=[];groups=[];fixed=broken=changed=0
            for path in clean:
                a=indexed[path];b=base[path];truth=int(a['true_label'])
                ac=int(a['predicted_label'])==truth;bc=int(b['predicted_label'])==truth
                fixed+=int(ac and not bc);broken+=int(bc and not ac)
                changed+=int(a['predicted_label']!=b['predicted_label'])
                delta.append(int(ac)-int(bc));groups.append(a['split_group'])
            ci=paired_bootstrap(groups,delta)
            assert abs(ci['delta_accuracy_pp']-100*(fixed-broken)/len(rows))<1e-12
            comparisons.append({'scale':scale,'method':method,'baseline':'bicubic','corrected':fixed,'introduced':broken,'changed_labels':changed,**ci})
    return {'conditions':summaries,'paired_vs_bicubic':comparisons}


def create_plan(root: Path, release: Path, proposal: Path, destination: Path, device: str) -> dict:
    if destination.exists():raise FileExistsError('Never overwrite a committed experiment plan')
    document={'schema_version':1,'committed_at_utc':datetime.now(timezone.utc).isoformat(),
      'question':'Does learned enlargement help the same fixed eight-class leaf classifier?',
      'release':str(release.relative_to(root)),'release_sha256':file_sha256(release),
      'proposal_filename':proposal.name,'proposal_sha256':file_sha256(proposal),
      'manifest_sha256':file_sha256(root/'artifacts/manifests/leaf_splits.csv'),
      'source_sha256':{s:file_sha256(root/s) for s in SOURCE_FILES},
      'device':device,'dtype':'float32 model inference; float64 CPU reconstruction/quality metrics',
      'partitions_in_order':['val','test'],'batch_size':16,'scales':[2,3],'methods':list(METHODS),
      'canonical':'PIL RGB bilinear 252x252, identical to clean LeafDataset first resize',
      'degradation':'per-channel skimage bicubic, reflect, preserve_range, anti_aliasing=True; 126x126 or 84x84',
      'reconstruction':'Y=YCbCr/255; four Y methods; identical bicubic Cb/Cr; clip RGB and rint*255 to uint8',
      'classifier_input':'PIL bilinear 224x224, ImageNet normalization, frozen B02 eval mode',
      'quality':'full canonical Y reference; factor-pixel border; frozen evaluate_y PSNR/SSIM contract',
      'bootstrap':{'unit':'locked_split_group (physical leaves linked by exact duplicates)','resamples':2000,'seed':42,'interval':'percentile 95%','primary_contrasts':['B2 vs bicubic2','B3 vs bicubic3']},
      'selection':'No checkpoint, preprocessing, class scope or threshold may change based on these scores',
      'prior_test_access':'Clean test and Set5/Set14 were already scored before this extension. No further model selection occurs.',
      'scope_change':'Ten proposed categories reduced to eight by explicit prior user approval; current team is Group 3.'}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('x') as f:json.dump(document,f,indent=2,allow_nan=False)
    return document


def run_partition(root: Path, destination: Path, split: str) -> dict:
    plan_path=destination/'plan.json';plan=json.loads(plan_path.read_text())
    if split not in plan['partitions_in_order']:raise ValueError('Invalid partition')
    plan_hash=file_sha256(plan_path)
    if split=='test':
        gate=json.loads((destination/'val/verified.json').read_text())
        if not gate['passed'] or gate['plan_sha256']!=plan_hash:raise ValueError('Validation gate has not passed')
    for rel,digest in plan['source_sha256'].items():
        if file_sha256(root/rel)!=digest:raise ValueError('Experiment source changed after commitment')
    if file_sha256(root/'artifacts/manifests/leaf_splits.csv')!=plan['manifest_sha256']:raise ValueError('Manifest changed')
    release=root/plan['release']
    if file_sha256(release)!=plan['release_sha256']:raise ValueError('Release changed')
    device=plan['device'];torch.set_num_threads(4)
    models={};configs={};release_doc=json.loads(release.read_text())
    for item in release_doc['models']:
        checkpoint=root/item['checkpoint'];require_released(root,checkpoint,release,item['task'])
        model,cfg,_=load_evaluation_checkpoint(root,checkpoint,device)
        model.requires_grad_(False);models[item['run_id']]=model;configs[item['run_id']]=cfg
    classifier=models['B02'];normalization=configs['B02']['normalization']
    dataset=LeafDataset(root,split,normalization=normalization);rows=dataset.rows
    output=destination/split;output.mkdir(exist_ok=False)
    started=time.monotonic();predictions=[];quality=[]
    # Verify raw input identities before ANY inference, and repeat after inference.
    for r in rows:
        if file_sha256(root/r['path'])!=r['file_sha256']:raise ValueError('Raw image changed')
    fields=['path','leaf_id','split_group','true_label','scale','method','predicted_label']+[f'p_{k}' for k in range(8)]
    with (output/'predictions.csv').open('x',newline='') as stream, (output/'quality.csv').open('x',newline='') as qstream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        qw=csv.DictWriter(qstream,fieldnames=['path','leaf_id','split_group','scale','method','psnr_db','ssim']);qw.writeheader()
        def classify(images,batch,scale,method):
            logits=classifier(torch.stack([classifier_tensor(x,normalization) for x in images]).to(device))
            probs=logits.softmax(1).cpu().numpy();chosen=probs.argmax(1)
            for i,row in enumerate(batch):
                rec={k:row[k] for k in ['path','leaf_id','split_group']}
                rec|={'true_label':int(row['class_index']),'scale':scale,'method':method,'predicted_label':int(chosen[i])}
                rec|={f'p_{k}':float(probs[i,k]) for k in range(8)}
                predictions.append(rec);writer.writerow(rec)
        with torch.inference_mode():
            for offset in range(0,len(rows),16):
                batch=rows[offset:offset+16];canonical=[]
                for r in batch:
                    with Image.open(root/r['path']) as im:canonical.append(canonical_image(im))
                if offset==0:
                    for j,im in enumerate(canonical):
                        if not torch.equal(classifier_tensor(im,normalization),dataset[j][0]):raise ValueError('Clean preprocessing mismatch')
                classify(canonical,batch,0,'clean')
                hr=[np.asarray(im,dtype=np.float64)/255 for im in canonical];reference=[rgb_to_y(x) for x in hr]
                for scale in (2,3):
                    lr=[low_resolution(x,scale) for x in hr];y=[rgb_to_y(x) for x in lr]
                    bicubic=[resize_plane(x,(252,252)) for x in y]
                    x=torch.from_numpy(np.stack(y)[:,None].astype(np.float32)).to(device)
                    skip=torch.from_numpy(np.stack(bicubic)[:,None].astype(np.float32)).to(device)
                    for method in METHODS:
                        if method=='bilinear':out=[resize_plane(z,(252,252),'bilinear') for z in y]
                        elif method=='bicubic':out=bicubic
                        else:
                            net=models[f'S-{method}{scale}']
                            result=net(x,bicubic=skip) if net.residual else net(x)
                            out=result[:,0].cpu().numpy().astype(np.float64)
                            if not np.isfinite(out).all():raise ValueError('Nonfinite SR prediction')
                            out=np.clip(out,0,1)
                        classify([output_image(a,b) for a,b in zip(lr,out)],batch,scale,method)
                        for i,row in enumerate(batch):
                            rec={k:row[k] for k in ['path','leaf_id','split_group']}
                            rec|={'scale':scale,'method':method,**evaluate_y(reference[i],out[i],scale)}
                            quality.append(rec);qw.writerow(rec)
                stream.flush();qstream.flush()
                done=min(offset+16,len(rows));elapsed=time.monotonic()-started
                progress={'partition':split,'images_done':done,'images_total':len(rows),'elapsed_seconds':elapsed,'images_per_second':done/elapsed,'estimated_seconds_remaining':(len(rows)-done)*elapsed/done}
                save_json(output/'progress.json',progress)
                if offset==0 or done%160==0 or done==len(rows):print(json.dumps(progress),flush=True)
    results=summarize_predictions(predictions)
    results['quality']=[{'scale':s,'method':m,'psnr_db':float(np.mean([r['psnr_db'] for r in quality if r['scale']==s and r['method']==m])),
       'ssim':float(np.mean([r['ssim'] for r in quality if r['scale']==s and r['method']==m]))} for s in (2,3) for m in METHODS]
    clean=next(x for x in results['conditions'] if x['method']=='clean')
    clean_predictions={r['path']:r for r in predictions if r['method']=='clean'}
    if split=='val':
        expected=next(m for m in release_doc['models'] if m['run_id']=='B02')['validation_selection']
        if clean['accuracy']!=expected['val_accuracy'] or clean['macro_f1']!=expected['val_macro_f1']:raise ValueError('Clean validation reproduction failed')
        reference_check={'accuracy_exact':True,'macro_f1_exact':True}
    else:
        prior=root/'artifacts/evaluations/primary_final_20261130/B02_test/predictions.csv'
        with prior.open() as f:old=list(csv.DictReader(f))
        if len(old)!=len(clean_predictions):raise ValueError('Clean test count mismatch')
        maxdiff=0.
        for r in old:
            a=clean_predictions[r['path']]
            if int(r['predicted_label'])!=a['predicted_label'] or int(r['true_label'])!=a['true_label']:raise ValueError('Clean test predictions differ')
            maxdiff=max(maxdiff,max(abs(float(r[f'p_{k}'])-a[f'p_{k}']) for k in range(8)))
        if maxdiff>2e-6:raise ValueError('Clean test probabilities differ')
        reference_check={'all_clean_labels_identical':True,'max_absolute_probability_difference':maxdiff,'reference_csv_sha256':file_sha256(prior)}
    for r in rows:
        if file_sha256(root/r['path'])!=r['file_sha256']:raise ValueError('Raw image changed during inference')
    save_json(output/'summary.json',results)
    flat=[{k:v for k,v in r.items() if k not in ['per_class_recall','confusion_matrix']} for r in results['conditions']]
    write_csv(output/'conditions.csv',flat);write_csv(output/'paired_comparisons.csv',results['paired_vs_bicubic'])
    write_csv(output/'mean_quality.csv',results['quality'])
    save_json(output/'verified.json',{'passed':True,'plan_sha256':plan_hash,'raw_files_checked_before_and_after':len(rows),
       'unique_leaf_ids':len({r['leaf_id'] for r in rows}),'split_groups':len({r['split_group'] for r in rows}),
       'prediction_rows':len(predictions),'quality_rows':len(quality),'clean_reproduction':reference_check,
       'output_sha256':{f:file_sha256(output/f) for f in ['summary.json','predictions.csv','quality.csv']},
       'elapsed_seconds':time.monotonic()-started})
    return results
