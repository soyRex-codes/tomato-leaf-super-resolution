import csv
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset
from tomato_cv.run_state import is_better,Journal,RunLock,json_numbers
from tomato_cv.run_config import resolve_config
from tomato_cv.release import freeze_release,require_released
from tomato_cv.io import file_sha256
from tomato_cv.validation import evaluate_classifier,sr_records


def test_selection_uses_validation_not_training():
    best={'val_accuracy':.7,'val_loss':.4,'global_step':10,'train_accuracy':1.}
    candidate={'val_accuracy':.8,'val_loss':.6,'global_step':20,'train_accuracy':.5}
    assert is_better('classification',candidate,best)
    assert not is_better('classification',best,candidate)
    assert not is_better('classification',best|{'global_step':11},best)
    assert is_better('classification',best|{'val_loss':.3},best)
    sr={'val_psnr_db':32.,'val_ssim':.8,'global_step':10}
    assert is_better('super_resolution',sr|{'val_ssim':.81},sr)
    assert not is_better('super_resolution',sr|{'val_psnr_db':31.,'val_ssim':.99},sr)


def test_infinite_psnr_is_preserved_without_invalid_json():
    data=json_numbers({'psnr_db':float('inf')})
    assert json.loads(json.dumps(data,allow_nan=False))['psnr_db']=='Infinity'
    with pytest.raises(ValueError):json_numbers({'loss':float('nan')})


def test_journal_discards_uncheckpointed_rows_and_detects_lost_logs(tmp_path):
    schema={'steps':['global_step','loss']}
    journal=Journal(tmp_path,schema)
    for step in [1,2,3]:journal.append('steps',{'global_step':step,'loss':.1})
    journal.sync();journal.close()
    journal=Journal(tmp_path,schema,{'steps':2});journal.append('steps',{'global_step':3,'loss':.2});journal.close()
    with (tmp_path/'steps.csv').open() as stream:rows=list(csv.DictReader(stream))
    assert [r['global_step'] for r in rows]==['1','2','3'] and rows[-1]['loss']=='0.2'
    with pytest.raises(RuntimeError):Journal(tmp_path,schema,{'steps':4})


def test_exclusive_run_lock(tmp_path):
    with RunLock(tmp_path):
        with pytest.raises(RuntimeError):
            with RunLock(tmp_path):pass


def test_smoke_release_and_unreleased_checkpoint_are_rejected(tmp_path):
    run=tmp_path/'run';run.mkdir()
    (run/'summary.json').write_text(json.dumps({'mode':'smoke','status':'completed'}))
    (run/'config.json').write_text(json.dumps({'mode':'smoke'}))
    with pytest.raises(ValueError,match='formal'):freeze_release(tmp_path,[run],tmp_path/'release.json')
    checkpoint=tmp_path/'checkpoint.pt';checkpoint.write_bytes(b'fixture')
    with pytest.raises(ValueError):require_released(tmp_path,checkpoint,None,'classification')
    release=tmp_path/'release.json';release.write_text(json.dumps({'schema_version':1,'models':[{'task':'classification','checkpoint_sha256':file_sha256(checkpoint)}]}))
    require_released(tmp_path,checkpoint,release,'classification')
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError):require_released(tmp_path,checkpoint,release,'classification')


def test_classifier_loss_is_sample_weighted_across_unequal_batches():
    logits=torch.zeros(3,8);logits[0,0]=3;logits[1,1]=2;logits[2,0]=1
    labels=torch.tensor([0,1,2]);dataset=TensorDataset(logits,labels)
    result,_=evaluate_classifier(torch.nn.Identity(),dataset,'cpu',batch_size=2)
    assert result['loss']==pytest.approx(float(torch.nn.functional.cross_entropy(logits,labels)),abs=1e-7)
    assert result['accuracy']==pytest.approx(2/3)
    assert result['confusion_matrix'][2][0]==1


def test_validation_record_filter_never_selects_training_or_benchmarks(tmp_path):
    file=tmp_path/'artifacts/manifests/sr_pairs.csv';file.parent.mkdir(parents=True)
    with file.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['dataset','split','scale','image_id']);writer.writeheader()
        writer.writerow({'dataset':'DIV2K','split':'train','scale':2,'image_id':'0001'})
        writer.writerow({'dataset':'Set5','split':'benchmark','scale':2,'image_id':'001'})
        writer.writerows({'dataset':'DIV2K','split':'valid','scale':2,'image_id':str(i)} for i in range(100))
    rows=sr_records(tmp_path,2)
    assert len(rows)==100 and all(r['split']=='valid' for r in rows)


@pytest.mark.parametrize('task,option,value',[('classification','--split','test'),('super_resolution','--dataset','Set5')])
def test_final_cli_refuses_smoke_before_output_or_dataset_access(tmp_path,monkeypatch,task,option,value):
    from tomato_cv.cli import evaluate_main
    checkpoint=tmp_path/'smoke.pt'
    torch.save({'config':{'task':task,'mode':'smoke'}},checkpoint)
    existing=tmp_path/'existing';existing.mkdir()
    monkeypatch.setattr('sys.argv',['evaluate','--checkpoint',str(checkpoint),'--device','cpu',option,value,'--output',str(existing)])
    with pytest.raises(ValueError,match='Smoke checkpoints are not final project models'):evaluate_main(task,tmp_path)
    assert list(existing.iterdir())==[]


def test_formal_final_cli_requires_release_before_loading_model(tmp_path,monkeypatch):
    from tomato_cv.cli import evaluate_main
    checkpoint=tmp_path/'formal.pt';torch.save({'config':{'task':'classification','mode':'formal'}},checkpoint)
    monkeypatch.setattr('sys.argv',['evaluate','--checkpoint',str(checkpoint),'--device','cpu','--split','test'])
    with pytest.raises(ValueError,match='explicit frozen release'):evaluate_main('classification',tmp_path)


def test_release_chooses_classifier_by_validation_and_is_immutable(tmp_path,monkeypatch):
    import tomato_cv.release as release_module
    fixtures={}
    for name,train_accuracy,val_accuracy in [('C01',1.,.5),('C02',.7,.8)]:
        run=tmp_path/name;run.mkdir();checkpoint=run/'best.pt';checkpoint.write_bytes(name.encode())
        cfg={'mode':'formal','task':'classification','run_id':name,'seed':42}
        best={'global_step':10,'train_accuracy':train_accuracy,'val_accuracy':val_accuracy,'val_loss':.3}
        (run/'config.json').write_text(json.dumps(cfg))
        (run/'summary.json').write_text(json.dumps({'mode':'formal','status':'completed',
            'best_sha256':file_sha256(checkpoint),'best':best,'test_or_benchmark_used_for_selection':False}))
        fixtures[checkpoint]=(cfg,{'progress':{'best':best}})
    monkeypatch.setattr(release_module,'load_evaluation_checkpoint',lambda root,path,device:(None,*fixtures[path]))
    target=tmp_path/'release.json'
    document=freeze_release(tmp_path,[tmp_path/'C01',tmp_path/'C02'],target)
    assert document['models'][0]['run_id']=='C02'
    assert len(document['classification_candidates'])==2
    with pytest.raises(FileExistsError):freeze_release(tmp_path,[tmp_path/'C01'],target)
