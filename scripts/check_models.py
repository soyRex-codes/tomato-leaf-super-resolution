"""CPU and selected accelerator checks of actual project architectures."""
from __future__ import annotations
import argparse
import copy
from pathlib import Path
import torch
from tomato_cv.models import build_classifier, FSRCNN, ReplayableDropout, parameter_counts
from tomato_cv.io import save_json
from tomato_cv.provenance import fingerprints

ROOT = Path(__file__).resolve().parents[1]


def compare_and_backward(model, x, device, shortcut=None):
    model.eval()
    kwargs = {} if shortcut is None else {'bicubic': shortcut}
    with torch.no_grad():
        expected = model(x, **kwargs)
    moved = copy.deepcopy(model).to(device)
    args = {} if shortcut is None else {'bicubic': shortcut.to(device)}
    result = moved(x.to(device), **args)
    error = float((result.detach().cpu()-expected).abs().max())
    if error > .0001:
        raise RuntimeError(f'{device} forward mismatch {error}')
    result.square().mean().backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in moved.parameters() if p.requires_grad):
        raise RuntimeError('Missing/nonfinite model gradients')
    return {'output_shape': list(result.shape), 'max_abs_error_vs_cpu': error, 'finite_backward': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--verify-reference-weights', action='store_true')
    args = parser.parse_args()
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable in this process; retry with GPU access')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    torch.set_num_threads(2); torch.manual_seed(42)
    torch.hub.set_dir(str(ROOT/'artifacts/tmp/torchhub'))
    report = {'status': 'passed', 'device': args.device, 'classification': {}, 'super_resolution': {},
        'reference_pretrained_weights_verified': args.verify_reference_weights, 'num_classes': 8}
    if args.device == 'mps':
        dropout=ReplayableDropout(.2).train(); x=torch.ones(8,256,device='mps')
        state=torch.get_rng_state(); a=dropout(x);torch.set_rng_state(state);b=dropout(x)
        error=float((a-b).abs().max().cpu())
        if error != 0: raise RuntimeError('Replayable MPS dropout failed')
        report['mps_dropout_replay']={'status':'passed','mask_max_error':error,'mask_rng':'torch_cpu'}
    for name in ['shallow', 'deep', 'residual', 'resnet18', 'regnet_y_400mf']:
        pretrained = args.verify_reference_weights and name in ['resnet18', 'regnet_y_400mf']
        model = build_classifier(name, pretrained=pretrained)
        results = {}
        for device in list(dict.fromkeys(['cpu', args.device])):
            results[device] = compare_and_backward(model, torch.randn(2, 3, 224, 224), device)
        report['classification'][name] = {'parameters': parameter_counts(model), 'checks': results, 'pretrained': pretrained}
        print('Passed classifier', name, flush=True)
    for scale in [2, 3]:
        for residual in [False, True]:
            model = FSRCNN(scale, residual=residual)
            results = []
            for height, width in [(1, 1), (17, 19), (32, 31), (63, 64)]:
                x = torch.rand(2, 1, height, width)
                shortcut = torch.rand(2, 1, height*scale, width*scale) if residual else None
                for device in list(dict.fromkeys(['cpu', args.device])):
                    results.append({'input_shape': list(x.shape), 'device': device, **compare_and_backward(model, x, device, shortcut)})
            key = f'{"B" if residual else "A"}{scale}'
            report['super_resolution'][key] = {'parameters': parameter_counts(model), 'checks': results}
            print('Passed SR', key, flush=True)
    report['verified_files']=fingerprints(ROOT,['src/tomato_cv/models.py','scripts/check_models.py'])
    save_json(ROOT/'artifacts/checks/model_checks.json', report)
