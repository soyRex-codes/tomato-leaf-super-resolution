"""Runtime and synthetic CPU/MPS/CUDA operator checks; never starts a training run."""
from __future__ import annotations
import importlib.metadata
import platform
from pathlib import Path
import sys
import torch
import torchvision
from tomato_cv.io import save_json

ROOT = Path(__file__).resolve().parents[1]


def check_device(device: str) -> dict:
    torch.manual_seed(42)
    network = torch.nn.Sequential(torch.nn.Conv2d(1, 12, 3, padding=1), torch.nn.PReLU(12),
        torch.nn.ConvTranspose2d(12, 1, 9, stride=3, padding=4, output_padding=2))
    x = torch.rand(2, 1, 17, 19)
    cpu_output = network(x).detach()
    network = network.to(device)
    output = network(x.to(device))
    loss = (output - 0.5).square().mean()
    loss.backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in network.parameters()):
        raise RuntimeError('Invalid gradients')
    error = float((output.detach().cpu() - cpu_output).abs().max())
    if error > 0.0001:
        raise RuntimeError(f'CPU/{device} discrepancy {error}')
    return {'status': 'passed', 'output_shape': list(output.shape), 'max_abs_error_vs_cpu': error, 'backward_finite': True}


def main() -> None:
    report = {'python': sys.version, 'platform': platform.platform(), 'machine': platform.machine(),
              'versions': {p: importlib.metadata.version(p) for p in ['torch', 'torchvision', 'numpy', 'scipy', 'Pillow', 'scikit-image', 'matplotlib', 'pytest']},
              'mps_built': torch.backends.mps.is_built(), 'mps_available': torch.backends.mps.is_available(),
              'cuda_available': torch.cuda.is_available(), 'checks': {}}
    report['checks']['cpu'] = check_device('cpu')
    if report['mps_available']:
        report['checks']['mps'] = check_device('mps')
    if report['cuda_available']:
        report['cuda_device'] = torch.cuda.get_device_name(0)
        report['checks']['cuda'] = check_device('cuda')
    # Verify torchvision can construct a reference without downloading pretrained weights.
    with torch.no_grad():
        model = torchvision.models.resnet18(weights=None).eval()
        shape = list(model(torch.zeros(1, 3, 224, 224)).shape)
    if shape != [1, 1000]:
        raise RuntimeError('Torchvision smoke check failed')
    report['checks']['torchvision'] = {'status': 'passed', 'resnet18_output_shape': shape, 'weights_downloaded': False}
    report['recommended_device'] = 'cuda' if report['cuda_available'] else ('mps' if report['mps_available'] else 'cpu')
    report['status'] = 'passed'
    save_json(ROOT / 'artifacts/checks/environment.json', report)
    print(report)


if __name__ == '__main__':
    main()
