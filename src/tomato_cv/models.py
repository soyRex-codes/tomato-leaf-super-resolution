"""Project-owned CNNs, FSRCNN-style reconstruction, and declared references.

FSRCNN architectural reference: Dong et al., ECCV 2016, arXiv:1608.00367.
The residual image shortcut is our experimental modification of that design.
"""
from __future__ import annotations
import torch
from torch import nn
from torchvision import models as vision_models


def _conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())


class ReplayableDropout(nn.Dropout):
    """Use a captured CPU RNG mask on MPS to support exact checkpoint replay.

    In our installed torch 2.4.0/Metal runtime, native dropout did not replay after
    get_rng_state/set_rng_state. The pooled head is small, so transferring its
    mask is inexpensive. CPU/CUDA retain native dropout. The dropout distribution
    and inverted keep-probability scaling are unchanged.
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != 'mps' or not self.training or self.p == 0:
            return super().forward(x)
        if self.p == 1:
            return torch.zeros_like(x)
        mask = torch.rand(x.shape, device='cpu', dtype=torch.float32) >= self.p
        return x * mask.to(device=x.device, dtype=x.dtype) / (1-self.p)


class ResidualStage(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.branch = nn.Sequential(_conv_bn_relu(cin, cout), nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.shortcut = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.branch(x) + self.shortcut(x))


class LeafCNN(nn.Module):
    def __init__(self, architecture: str = 'shallow', num_classes: int = 8, dropout: float = .2):
        super().__init__()
        if architecture not in {'shallow', 'deep', 'residual'}:
            raise ValueError('Unknown custom classifier architecture')
        if num_classes < 2 or not 0 <= dropout < 1:
            raise ValueError('Invalid class count or dropout probability')
        self.architecture = architecture
        self.num_classes = num_classes
        layers = []
        cin = 3
        for cout in [32, 64, 128, 256]:
            if architecture == 'residual':
                block = ResidualStage(cin, cout)
            elif architecture == 'deep':
                block = nn.Sequential(_conv_bn_relu(cin, cout), _conv_bn_relu(cout, cout))
            else:
                block = _conv_bn_relu(cin, cout)
            layers.extend([block, nn.MaxPool2d(2)])
            cin = cout
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), ReplayableDropout(dropout), nn.Linear(256, num_classes))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight); nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=.01); nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 16:
            raise ValueError('Classifier expects N x 3 x H x W with H,W >=16')
        return self.classifier(self.pool(self.features(x)))


def build_classifier(architecture: str, num_classes: int = 8, *, pretrained: bool = False, dropout: float = .2) -> nn.Module:
    if num_classes < 2:
        raise ValueError('At least two classes are required')
    if architecture in {'shallow', 'deep', 'residual'}:
        if pretrained:
            raise ValueError('Our custom classifiers do not have externally pretrained weights')
        return LeafCNN(architecture, num_classes, dropout)
    if architecture == 'resnet18':
        weights = vision_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = vision_models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if architecture == 'regnet_y_400mf':
        weights = vision_models.RegNet_Y_400MF_Weights.IMAGENET1K_V1 if pretrained else None
        model = vision_models.regnet_y_400mf(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f'Unknown architecture {architecture}')


def set_reference_training_phase(model: nn.Module, phase: str) -> list[nn.Parameter]:
    """Keep frozen reference features and BatchNorm statistics fixed in head-only mode.

    Call again after any subsequent model.train() call during head-only training.
    """
    if phase not in {'head', 'finetune'} or not isinstance(getattr(model, 'fc', None), nn.Linear):
        raise ValueError('Expected a supported reference and a head/finetune phase')
    for parameter in model.parameters():
        parameter.requires_grad_(phase == 'finetune')
    if phase == 'head':
        model.eval()
        model.fc.train()
        for parameter in model.fc.parameters():
            parameter.requires_grad_(True)
    else:
        model.train()
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


class FSRCNN(nn.Module):
    def __init__(self, scale: int, *, residual: bool = False, d: int = 56, s: int = 12, mapping_layers: int = 4):
        super().__init__()
        if scale not in (2, 3) or min(d, s, mapping_layers) < 1:
            raise ValueError('Invalid FSRCNN dimensions or scale')
        self.scale, self.residual = scale, residual
        layers: list[nn.Module] = [nn.Conv2d(1, d, 5, padding=2), nn.PReLU(d), nn.Conv2d(d, s, 1), nn.PReLU(s)]
        for _ in range(mapping_layers):
            layers += [nn.Conv2d(s, s, 3, padding=1), nn.PReLU(s)]
        layers += [nn.Conv2d(s, d, 1), nn.PReLU(d)]
        self.features = nn.Sequential(*layers)
        self.upsample = nn.ConvTranspose2d(d, 1, 9, stride=scale, padding=4, output_padding=scale-1)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, a=.25, mode='fan_in', nonlinearity='leaky_relu')
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.upsample.weight, std=.001)
        nn.init.zeros_(self.upsample.bias)
        if residual:
            nn.init.zeros_(self.upsample.weight)

    def forward(self, lr: torch.Tensor, *, bicubic: torch.Tensor | None = None) -> torch.Tensor:
        if lr.ndim != 4 or lr.shape[1] != 1 or min(lr.shape[-2:]) < 1:
            raise ValueError('SR input must be N x 1 x H x W')
        if self.residual:
            expected = (lr.shape[0], 1, lr.shape[-2]*self.scale, lr.shape[-1]*self.scale)
            if bicubic is None or tuple(bicubic.shape) != expected:
                raise ValueError('Residual SR requires a correctly sized precomputed bicubic shortcut')
            if bicubic.device != lr.device or bicubic.dtype != lr.dtype:
                raise ValueError('Shortcut must have the same device and dtype as LR')
        elif bicubic is not None:
            raise ValueError('Direct prediction does not take a bicubic shortcut')
        prediction = self.upsample(self.features(lr))
        return prediction + bicubic if self.residual else prediction


def parameter_counts(model: nn.Module) -> dict[str, int]:
    return {'total': sum(p.numel() for p in model.parameters()), 'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)}
