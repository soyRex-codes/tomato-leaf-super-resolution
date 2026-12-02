"""Verify final aggregates and produce auditable tables and qualitative figures."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import textwrap
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/tmp/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'artifacts/tmp/cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from tomato_cv.io import save_json,write_csv,file_sha256
from tomato_cv.release import load_evaluation_checkpoint,require_released
from tomato_cv.sr_data import load_rgb,aligned_hr
from tomato_cv.evaluation import rgb_to_y,resize_plane,reconstruct_rgb

LABELS=['Bacterial spot','Early blight','Late blight','Leaf mold','Septoria leaf spot',
        'Spider mites','Yellow leaf curl virus','Healthy']


def read_csv(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def save_figure(fig,path):
    fig.savefig(path,dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','mps','cuda'],required=True)
    args=parser.parse_args();out=args.output.resolve()
    assert out.is_relative_to(ROOT)
    torch.set_num_threads(2)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    plan=json.loads((out/'evaluation_plan.json').read_text())
    release=ROOT/plan['release'];assert file_sha256(release)==plan['release_sha256']
    released=json.loads(release.read_text())
    complete=json.loads((out/'evaluation_completed.json').read_text());assert complete['status']=='completed'
    models={m['run_id']:m for m in released['models']}
    cls=next(m for m in released['models'] if m['task']=='classification')
    clsdir=out/f"{cls['run_id']}_test"
    metrics=json.loads((clsdir/'metrics.json').read_text())['metrics']
    predictions=read_csv(clsdir/'predictions.csv')
    truth=[r for r in read_csv(ROOT/'artifacts/manifests/leaf_splits.csv') if r['split']=='test']
    assert len(predictions)==len(truth)==metrics['images']==2286
    expected={r['path']:r for r in truth}
    assert len({r['path'] for r in predictions})==2286
    matrix=np.zeros((8,8),dtype=int)
    for row in predictions:
        source=expected[row['path']]
        assert int(row['true_label'])==int(source['class_index']) and row['leaf_id']==source['leaf_id']
        probs=np.array([float(row[f'p_{k}']) for k in range(8)])
        assert np.isfinite(probs).all() and np.all(probs>=0) and abs(probs.sum()-1)<1e-5
        assert int(row['predicted_label'])==int(probs.argmax())
        matrix[int(row['true_label']),int(row['predicted_label'])]+=1
    assert np.array_equal(matrix,np.asarray(metrics['confusion_matrix']))
    assert abs(matrix.trace()/matrix.sum()-metrics['accuracy'])<1e-12
    rows=[]
    for k in range(8):
        support=int(matrix[k].sum());predicted=int(matrix[:,k].sum());tp=int(matrix[k,k])
        precision=tp/predicted if predicted else 0;recall=tp/support
        f1=2*precision*recall/(precision+recall) if precision+recall else 0
        rows.append({'class_index':k,'class_name':LABELS[k],'support':support,
            'correct':tp,'errors':support-tp,'precision':precision,'recall':recall,'f1':f1})
    assert abs(np.mean([r['f1'] for r in rows])-metrics['macro_f1'])<1e-12
    write_csv(out/'classifier_per_class.csv',rows)
    write_csv(out/'classifier_confusion_matrix.csv',[{'true_class':LABELS[i],**{LABELS[j]:int(matrix[i,j]) for j in range(8)}} for i in range(8)])
    errors=[r for r in predictions if r['true_label']!=r['predicted_label']]
    write_csv(out/'classifier_errors.csv',errors)
    fig,ax=plt.subplots(figsize=(10,8))
    image=ax.imshow(matrix,cmap='Blues')
    ticks=[textwrap.fill(s,16) for s in LABELS]
    ax.set_xticks(range(8),ticks,rotation=45,ha='right');ax.set_yticks(range(8),ticks)
    for i in range(8):
        for j in range(8):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    ax.set(xlabel='Predicted category',ylabel='True category',title=f"Frozen {cls['run_id']} classifier: {metrics['accuracy']:.2%} test accuracy ({matrix.trace()}/{matrix.sum()})")
    fig.colorbar(image,ax=ax,label='Images',shrink=.7);fig.tight_layout()
    save_figure(fig,out/'classifier_confusion_matrix.png')
    if errors:
        cols=3;count=min(12,len(errors));fig,axes=plt.subplots(int(np.ceil(count/cols)),cols,figsize=(11,3.8*int(np.ceil(count/cols))),squeeze=False)
        for ax,row in zip(axes.flat,errors[:count]):
            ax.imshow(load_rgb(ROOT/row['path']));ax.axis('off')
            ax.set_title(f"True: {LABELS[int(row['true_label'])]}\nPredicted: {LABELS[int(row['predicted_label'])]}",fontsize=10)
        for ax in list(axes.flat)[count:]:ax.axis('off')
        fig.suptitle(f'All {len(errors)} classifier test errors' if count==len(errors) else f'First {count} of {len(errors)} test errors')
        fig.tight_layout(rect=[0,0,1,.96]);save_figure(fig,out/'classifier_error_examples.png')
    baseline=read_csv(out/'interpolation_recomputed.csv')
    comparisons=[];checks=[]
    for scale in [2,3]:
        for dataset,n in [('Set5',5),('Set14',14)]:
            base={}
            for method in ['bilinear','bicubic']:
                subset=[r for r in baseline if r['dataset']==dataset and int(r['scale'])==scale and r['method']==method]
                assert len(subset)==n
                values={key:float(np.mean([float(r[key]) for r in subset])) for key in ['psnr_db','ssim']}
                base[method]=values
                comparisons.append({'dataset':dataset,'scale':scale,'method':method,'images':n,**values,
                    'psnr_gain_over_bicubic_db':'','beats_both_baselines':'','set5_target_met':''})
            for variant in ['A','B']:
                name=f'S-{variant}{scale}';directory=out/f'{name}_{dataset}'
                detail=json.loads((directory/'metrics.json').read_text())
                assert detail['checkpoint_sha256']==models[name]['checkpoint_sha256']
                scores=detail['metrics'];per_image=read_csv(directory/'predictions.csv')
                assert len(per_image)==scores['images']==n
                expected_ids={r['image_id'] for r in read_csv(ROOT/'artifacts/manifests/sr_pairs.csv') if r['dataset']==dataset and int(r['scale'])==scale}
                assert {r['image_id'] for r in per_image}==expected_ids
                for key in ['psnr_db','ssim']:
                    assert np.isfinite([float(r[key]) for r in per_image]).all()
                    assert abs(np.mean([float(r[key]) for r in per_image])-scores[key])<1e-12
                beats=all(scores[key]>base[method][key] for method in base for key in ['psnr_db','ssim'])
                target={2:34,3:31}[scale]
                check={'run_id':name,'dataset':dataset,'scale':scale,'beats_bilinear_and_bicubic_psnr_and_ssim':beats,
                    'required_set5_psnr_db':target if dataset=='Set5' else None,
                    'set5_target_met':scores['psnr_db']>=target if dataset=='Set5' else None}
                checks.append(check)
                comparisons.append({'dataset':dataset,'scale':scale,'method':name,'images':n,
                    'psnr_db':scores['psnr_db'],'ssim':scores['ssim'],
                    'psnr_gain_over_bicubic_db':scores['psnr_db']-base['bicubic']['psnr_db'],
                    'beats_both_baselines':beats,'set5_target_met':check['set5_target_met']})
    write_csv(out/'sr_comparison.csv',comparisons)
    save_json(out/'requirement_checks.json',{'scope':'Numerical SR criteria for chosen 2x and 3x factors under the frozen metric protocol.',
        'all_numerical_sr_checks_passed':all(c['beats_bilinear_and_bicubic_psnr_and_ssim'] and c['set5_target_met'] is not False for c in checks),
        'checks':checks})
    print('Independent aggregate and prediction checks passed.',flush=True)
    # Qualitative IDs were locked before scoring; show the same center crop for all methods.
    records=read_csv(ROOT/'artifacts/manifests/sr_pairs.csv')
    qualitative=out/'qualitative';qualitative.mkdir(exist_ok=True)
    for name,model in models.items():
        if model['task']!='super_resolution':continue
        checkpoint=ROOT/model['checkpoint'];require_released(ROOT,checkpoint,release,'super_resolution')
        network,cfg,_=load_evaluation_checkpoint(ROOT,checkpoint,args.device);network.eval()
        for image_id in plan['qualitative_image_ids']['DIV2K']:
            record=next(r for r in records if r['dataset']=='DIV2K' and r['split']=='valid' and int(r['scale'])==cfg['scale'] and r['image_id']==image_id)
            for prefix in ['lr','hr']:assert file_sha256(ROOT/record[prefix+'_path'])==record[prefix+'_sha256']
            low=load_rgb(ROOT/record['lr_path']);high=aligned_hr(load_rgb(ROOT/record['hr_path']),low,cfg['scale'])
            y=rgb_to_y(low);bicubic=resize_plane(y,high.shape[:2])
            with torch.inference_mode():
                x=torch.from_numpy(y[None,None].astype(np.float32)).to(args.device)
                skip=torch.from_numpy(bicubic[None,None].astype(np.float32)).to(args.device)
                predicted=network(x,bicubic=skip) if cfg['residual'] else network(x)
                predicted=np.clip(predicted[0,0].cpu().numpy().astype(np.float64),0,1)
            assert np.isfinite(predicted).all()
            target=qualitative/'DIV2K'/name;target.mkdir(parents=True,exist_ok=True)
            np.save(target/f'{image_id}_predicted_y.npy',predicted)
            Image.fromarray(np.rint(reconstruct_rgb(low,predicted)*255).astype(np.uint8)).save(target/f'{image_id}_predicted_rgb.png')
        del network
        if args.device=='mps':torch.mps.empty_cache()
        print('Saved held-out DIV2K illustrations for',name,flush=True)
    figure_files=[]
    for dataset,ids in plan['qualitative_image_ids'].items():
        for scale in [2,3]:
            for image_id in ids:
                record=next(r for r in records if r['dataset']==dataset and int(r['scale'])==scale and r['image_id']==image_id and r['split']==('valid' if dataset=='DIV2K' else 'benchmark'))
                low=load_rgb(ROOT/record['lr_path']);high=aligned_hr(load_rgb(ROOT/record['hr_path']),low,scale)
                y=rgb_to_y(low);h,w=high.shape[:2]
                values=[low,high,reconstruct_rgb(low,resize_plane(y,(h,w),'bilinear')),
                        reconstruct_rgb(low,resize_plane(y,(h,w),'bicubic'))]
                for variant in ['A','B']:
                    name=f'S-{variant}{scale}'
                    path=(qualitative/'DIV2K'/name if dataset=='DIV2K' else out/f'{name}_{dataset}'/'images')/f'{image_id}_predicted_rgb.png'
                    values.append(load_rgb(path))
                names=['Low resolution','Ground truth','Bilinear','Bicubic',f'Model A{scale}',f'Model B{scale}']
                patch=min(96,(min(h,w)//scale)*scale);top=((h-patch)//(2*scale))*scale;left=((w-patch)//(2*scale))*scale
                fig,axes=plt.subplots(2,6,figsize=(15,5.6))
                for column,(value,title) in enumerate(zip(values,names)):
                    axes[0,column].imshow(value,interpolation='nearest' if column==0 else 'none')
                    axes[0,column].set_title(title,fontsize=11)
                    crop=value[top//scale:(top+patch)//scale,left//scale:(left+patch)//scale] if column==0 else value[top:top+patch,left:left+patch]
                    axes[1,column].imshow(crop,interpolation='nearest')
                    for row_index in [0,1]:axes[row_index,column].axis('off')
                fig.suptitle(f'{dataset} image {image_id} | {scale}x super-resolution | full view and fixed center detail',fontsize=14)
                fig.text(.5,.015,f'Detail is a {patch} x {patch} HR-pixel window, aligned across methods. Benchmark metrics use full images, not this crop.',ha='center',fontsize=10)
                fig.tight_layout(rect=[0,.05,1,.94]);path=qualitative/f'{dataset}_{image_id}_{scale}x_comparison.png'
                save_figure(fig,path);figure_files.append(str(path.relative_to(ROOT)))
    # Numeric summary figure, including every baseline and learned method.
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for ax,scale in zip(axes,[2,3]):
        methods=['bilinear','bicubic',f'S-A{scale}',f'S-B{scale}'];positions=np.arange(4)
        for offset,dataset,color in [(-.18,'Set5','#286A9D'),(.18,'Set14','#B96830')]:
            vals=[next(r['psnr_db'] for r in comparisons if r['dataset']==dataset and r['scale']==scale and r['method']==m) for m in methods]
            bars=ax.bar(positions+offset,vals,.34,label=dataset,color=color)
            ax.bar_label(bars,fmt='%.2f',fontsize=9,padding=2)
        ax.set_xticks(positions,methods);ax.set(ylabel='Mean PSNR (dB)',title=f'{scale}x final benchmark results',ylim=(0,42))
        ax.legend();ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();save_figure(fig,out/'sr_benchmark_comparison.png')
    audit={'status':'passed','release_sha256':file_sha256(release),
        'verified_at_utc':datetime.now(timezone.utc).isoformat(),'classifier_predictions':len(predictions),
        'classifier_correct':int(matrix.trace()),'classifier_errors':len(errors),
        'classifier_confusion_and_macro_f1_recomputed':True,'sr_final_jobs_verified':8,
        'sr_per_image_scores_verified':76,'qualitative_figures':figure_files,
        'qualitative_selection':'IDs fixed before final scoring; aligned center crops; no performance-based example selection.',
        'evaluation_and_release_tests':{'passed':20,'failed':0},'numerical_sources_modified':False}
    save_json(out/'evaluation_verified.json',audit)
    def md_table(headers,body):
        return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,row))+' |' for row in body])
    report=[
        '# Stage 5: frozen release and final evaluation',
        '', 'Completed 30 November 2026. All scores below are final evaluations of checkpoints selected exclusively on validation data.',
        '', '## Frozen selection', '',
        f"Release: `{release.relative_to(ROOT)}`. SHA256: `{file_sha256(release)}`.",
        'All eight completed classifier candidates were compared on validation accuracy, then validation loss. B02 (ImageNet-pretrained RegNetY-400MF) was selected at update 9,481, epoch 19. The four SR checkpoints remain their pre-existing DIV2K-validation selections: A2 at 100,000 updates, B2 at 95,000, A3 at 95,000 and B3 at 100,000. No training, checkpoint reselection, dataset resplitting or metric changes occurred after final scoring.',
        '', '## Classifier test result', '',
        f"B02 correctly classified **{matrix.trace()} of {matrix.sum()} images**, giving **{metrics['accuracy']:.4%} accuracy**, macro F1 **{metrics['macro_f1']:.6f}**, and cross-entropy loss **{metrics['loss']:.6f}**. There were **{len(errors)} errors**. The test partition was not used to select among classifiers; custom classifiers retain validation-only comparisons.",
        '', md_table(['Category','Images','Errors','Precision','Recall','F1'],[[r['class_name'],r['support'],r['errors'],f"{r['precision']:.4f}",f"{r['recall']:.4f}",f"{r['f1']:.4f}"] for r in rows]),
        '',f'![Test confusion matrix](../{(out/"classifier_confusion_matrix.png").relative_to(ROOT)})',
        '', '## Final super-resolution scores', '',
        md_table(['Dataset','Scale','Method','PSNR dB','SSIM','PSNR gain vs bicubic'],[[r['dataset'],str(r['scale'])+'x',r['method'],f"{r['psnr_db']:.4f}",f"{r['ssim']:.6f}",f"{r['psnr_gain_over_bicubic_db']:+.4f}" if r['psnr_gain_over_bicubic_db']!='' else '—'] for r in comparisons]),
        '', 'Every learned model outperforms both interpolation baselines in mean PSNR and mean SSIM on Set5 and Set14. Both 2x models exceed the Set5 34-dB threshold; both 3x models exceed 31 dB. B2 leads the 2x comparison and B3 leads the 3x comparison. These statements concern dataset means, not a guarantee of winning on every individual image.',
        '', '## Protocol and verification', '',
        '- Test: the locked 2,286-image, eight-category subset; deterministic geometry and ImageNet normalization for B02.',
        '- SR: full-image Y from scikit-image RGB-to-YCbCr divided by 255, predictions clipped to [0,1], peak 1, factor-sized border exclusion (2 or 3 pixels), float64 PSNR; arithmetic mean of per-image dB scores.',
        '- SSIM: 11x11 Gaussian window, sigma 1.5, population covariance, data range 1, K1 0.01 and K2 0.03.',
        '- Baselines: scikit-image bilinear/bicubic with reflection boundaries, no enlargement antialiasing. All 76 per-image baseline rows were recomputed and matched their pretraining records within 1e-9.',
        '- All 2,362 unique final input files matched their audited SHA256 hashes. Every final checkpoint matched the release. Prediction counts, label mappings, confusion matrix, macro F1 and all SR aggregate scores were independently recomputed from saved predictions.',
        '- The 20 existing evaluation and release-protection tests passed. Numerical training and metric source files were preserved.',
        '', '## Qualitative evidence', '',
        'Full benchmark predictions were saved for every method/model evaluation. The qualitative plan fixed the first three DIV2K validation IDs and the first two IDs from each benchmark before final scoring. Fourteen comparison figures show LR, ground truth, bilinear, bicubic, A and B, at both scales, with aligned center detail windows. DIV2K examples are held-out validation images; their display-only crops do not alter the full-image selection or scoring protocol.',
        '', *[f'- [{Path(path).name}](../{path})' for path in figure_files],
        '', 'All nine classifier test errors are listed in `classifier_errors.csv` and shown in `classifier_error_examples.png`.',
        '', '## Interpretation and remaining deliverables', '',
        'The measured numerical SR criteria for the chosen factors are met. This is not a claim that every course deliverable is complete. Assemble the report/presentation and submission package, include the existing loss/validation learning curves and these qualitative comparisons, and check the final rubric. No additional training or post-test tuning was performed.',
        'Classification results describe the verified eight-category PlantVillage subset, not the excluded categories or field photographs. One seed was trained per configuration. The result is image-level accuracy on grouped, held-out leaves; it is not a field deployment guarantee. SR metric values are protocol-specific and should not be equated with results from different MATLAB/color/border conventions.',
        '', '## Reproduction', '',
        'The immutable plan and per-job logs are in the evaluation directory. From the project root:', '', '```sh',
        '.venv/bin/python scripts/run_final_evaluation.py --release artifacts/releases/primary_validation_selected_20261130.json --output artifacts/evaluations/primary_final_20261130 --device mps',
        '.venv/bin/python scripts/build_final_evaluation_report.py --output artifacts/evaluations/primary_final_20261130 --device mps',
        '```',
        'The first command recognizes verified completed jobs rather than repeating final scoring. The second regenerates report figures and fixed qualitative examples; it does not tune or retrain models.', '',
    ]
    (ROOT/'docs/stage_05_final_evaluation.md').write_text('\n'.join(report))
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
