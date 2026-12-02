"""Read the active queue without modifying or interrupting it."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--queue',type=Path);args=parser.parse_args()
    queue=args.queue or ROOT/json.loads((ROOT/'artifacts/checks/active_experiment_queue.json').read_text())['queue']
    state=json.loads((queue/'queue_state.json').read_text());plan=json.loads((queue/'queue_plan.json').read_text())
    print('Queue:',queue)
    print('Status:',state['status'],'Backend:',state['device'])
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['updated_at_utc'])).total_seconds()
    print('Last coordinator update:',round(age),'seconds ago')
    if state['status']=='running' and age>60:print('Coordinator heartbeat is stale; inspect the log before assuming training is active.')
    actual={row['run_id']:row for row in state['runs']}
    for row in plan['runs']:
        current=actual.get(row['run_id'],{})
        print(row['run_id'],current.get('status','queued'),'step',current.get('global_step','-'),
            'completed epochs',current.get('completed_epochs','-'))
    if state.get('error'):print('Error:',state['error'])
