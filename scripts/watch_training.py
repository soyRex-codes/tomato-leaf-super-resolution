"""Lightweight, read-only terminal view of the active training queue."""
import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def recent_rows(path):
    """Read bounded CSV tails; ignore a row that is still being written."""
    if not path.exists():
        return []
    with path.open('rb') as stream:
        header = stream.readline().decode('utf-8')
        header_end = stream.tell()
        stream.seek(0, 2)
        start = max(header_end, stream.tell() - 65536)
        stream.seek(start)
        if start > header_end:
            stream.readline()
        body = stream.read()
    body = body[:body.rfind(b'\n') + 1]
    return list(csv.DictReader(io.StringIO(header + body.decode('utf-8'))))


def percent(value):
    return f'{float(value):.2%}'


def render(queue):
    state = json.loads((queue / 'queue_state.json').read_text())
    plan = json.loads((queue / 'queue_plan.json').read_text())
    actual = {r['run_id']: r for r in state['runs']}
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(state['updated_at_utc'])).total_seconds()
    completed = sum(r.get('status') == 'completed' for r in state['runs'])
    lines = [
        'COMPUTER VISION | LIVE TRAINING',
        datetime.now().astimezone().strftime('%b %d, %Y  %I:%M:%S %p %Z'),
        '',
        f"Queue: {state['status'].upper()}   Backend: {state['device']}   Finished: {completed}/{len(plan['runs'])}",
        f'Coordinator updated {max(0, int(age))} seconds ago',
    ]
    if state['status'] == 'running' and age > 60:
        lines.append('WARNING: heartbeat is stale; training may have stopped.')
    if state.get('error'):
        lines.append('ERROR: ' + str(state['error']))
    lines += ['', 'MODEL    STATUS         COMPLETED BUDGET          UPDATE']
    for row in plan['runs']:
        run_id = row['run_id']
        current = actual.get(run_id, {})
        budget = row['budget']
        if 'epochs' in budget:
            progress = f"{current.get('completed_epochs', 0)}/{budget['epochs']} epochs"
        else:
            progress = f"{current.get('global_step', 0):,}/{budget['optimizer_updates']:,} updates"
        lines.append(f"{run_id:<8} {current.get('status', 'queued'):<14} {progress:<25} {current.get('global_step', '-')}")
    active = state.get('current_run')
    if active:
        folder = queue / active
        steps = recent_rows(folder / 'steps.csv')
        validation = recent_rows(folder / 'validation.csv')
        lines += ['', f'LATEST DETAILS: {active}']
        if steps:
            latest = steps[-1]
            lines.append(f"Update {int(latest['global_step']):,} | batch training loss: {float(latest['train_loss']):.6f}")
        if validation:
            latest = validation[-1]
            if latest.get('val_accuracy'):
                best = max(validation, key=lambda r: float(r['val_accuracy']))
                lines.append('Latest validation accuracy: ' + percent(latest['val_accuracy']))
                lines.append('Best validation accuracy:   ' + percent(best['val_accuracy']))
                lines.append(f"Latest validation loss:     {float(latest['val_loss']):.6f}")
            elif latest.get('val_psnr_db'):
                best = max(validation, key=lambda r: float(r['val_psnr_db']))
                lines.append(f"Validation PSNR: {float(latest['val_psnr_db']):.3f} dB | best: {float(best['val_psnr_db']):.3f} dB")
                lines.append(f"Validation SSIM: {float(latest['val_ssim']):.5f}")
            lines.append('Last validation at update ' + latest['global_step'])
        else:
            lines.append('Waiting for the first validation pass.')
    lines += [
        '',
        'Loss = prediction error (lower is better).',
        'Validation accuracy = correct predictions on held-out images.',
        'PSNR / SSIM = image reconstruction quality (higher is better).',
        'Batch loss fluctuates; validation updates at scheduled intervals.',
        '',
        'Refreshes every 3 seconds. Closing this monitor does NOT stop training.',
        'Press Control+C to exit this monitor. Final test results are separate.',
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--queue', type=Path)
    args = parser.parse_args()
    try:
        while True:
            try:
                queue = args.queue
                if queue is None:
                    queue = ROOT / json.loads((ROOT / 'artifacts/checks/active_experiment_queue.json').read_text())['queue']
                screen = render(queue)
            except (OSError, ValueError, KeyError, csv.Error) as error:
                screen = f'Waiting for readable training status: {error}'
                if args.once:
                    print(screen)
                    return 1
            if sys.stdout.isatty() and not args.once:
                print('\033[2J\033[H', end='')
            print(screen, flush=True)
            if args.once:
                return 0
            time.sleep(3)
    except KeyboardInterrupt:
        print('\nMonitor closed. Training continues independently.')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
