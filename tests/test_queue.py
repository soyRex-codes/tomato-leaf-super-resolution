import importlib.util
import json
from pathlib import Path
import pytest
from tomato_cv.io import file_sha256


@pytest.mark.parametrize('outcome',['completed','failed','stopped'])
def test_queue_lifecycle_without_launching_training(tmp_path,monkeypatch,outcome):
    script=Path(__file__).resolve().parents[1]/'scripts/run_experiment_queue.py'
    spec=importlib.util.spec_from_file_location('queue_under_test',script)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'require_model_gates',lambda *args,**kwargs:None)
    queue=tmp_path/'queue';queue.mkdir();config=tmp_path/'C01.json';config.write_text('{}')
    plan={'device':'cpu','runs':[{'run_id':'C01','config':'C01.json','config_sha256':file_sha256(config)}]}
    (queue/'queue_plan.json').write_text(json.dumps(plan))
    monkeypatch.setattr(module.sys,'argv',['queue','--queue',str(queue)])
    class Process:
        pid=12345
        returncode=0 if outcome=='completed' else (2 if outcome=='failed' else None)
        def __init__(self,*args,**kwargs):
            run=queue/'C01';run.mkdir()
            if outcome=='completed':
                (run/'summary.json').write_text(json.dumps({'status':'completed','mode':'formal','best':{'val_accuracy':.8}}))
            if outcome=='stopped':(queue/'STOP_REQUESTED').touch()
        def poll(self):return self.returncode
        def terminate(self):self.returncode=-15
        def wait(self,**kwargs):return self.returncode
        def kill(self):self.returncode=-9
    monkeypatch.setattr(module.subprocess,'Popen',Process)
    monkeypatch.setattr(module.subprocess,'run',lambda *args,**kwargs:None)
    if outcome=='failed':
        with pytest.raises(RuntimeError,match='failed'):module.main()
    else:module.main()
    state=json.loads((queue/'queue_state.json').read_text())
    assert state['status']==outcome
