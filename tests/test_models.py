import pytest
import torch
from tomato_cv.models import LeafCNN, FSRCNN, ReplayableDropout, build_classifier, parameter_counts, set_reference_training_phase


@pytest.mark.parametrize('architecture', ['shallow', 'deep', 'residual'])
def test_classifier_shapes_and_backward(architecture):
    model = LeafCNN(architecture)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    assert y.shape == (2, 8)
    torch.nn.functional.cross_entropy(y, torch.tensor([0, 7])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with torch.no_grad():
        assert model.eval()(torch.zeros(1, 3, 63, 65)).shape == (1, 8)
    assert parameter_counts(model)['total'] > 0


@pytest.mark.parametrize('scale', [2, 3])
@pytest.mark.parametrize('residual', [False, True])
@pytest.mark.parametrize('shape', [(1, 1), (17, 19), (32, 31)])
def test_sr_arbitrary_dimensions(scale, residual, shape):
    model = FSRCNN(scale, residual=residual)
    x = torch.rand(2, 1, *shape)
    shortcut = torch.rand(2, 1, shape[0]*scale, shape[1]*scale)
    out = model(x, bicubic=shortcut) if residual else model(x)
    assert out.shape == shortcut.shape
    if residual:
        torch.testing.assert_close(out, shortcut, atol=0, rtol=0)
    (out-.5).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_residual_trunk_receives_gradient_after_head_moves():
    torch.manual_seed(42)
    model = FSRCNN(2, residual=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    x = torch.rand(1, 1, 8, 9); shortcut = torch.full((1, 1, 16, 18), .3)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        model(x, bicubic=shortcut).square().mean().backward()
        optimizer.step()
    assert model.features[0].weight.grad.abs().max() > 0


@pytest.mark.parametrize('architecture', ['resnet18', 'regnet_y_400mf'])
def test_reference_head_and_batchnorm_freezing(architecture):
    model = build_classifier(architecture, pretrained=False)
    trainable = set_reference_training_phase(model, 'head')
    assert sum(p.numel() for p in trainable) == sum(p.numel() for p in model.fc.parameters())
    assert all(not m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    with torch.no_grad():
        assert model(torch.randn(1, 3, 224, 224)).shape == (1, 8)
    set_reference_training_phase(model, 'finetune')
    assert all(p.requires_grad for p in model.parameters())


def test_invalid_model_contracts():
    with pytest.raises(ValueError): LeafCNN('unknown')
    with pytest.raises(ValueError): FSRCNN(4)
    with pytest.raises(ValueError): LeafCNN()(torch.rand(1, 1, 224, 224))
    with pytest.raises(ValueError): FSRCNN(2, residual=True)(torch.rand(1, 1, 8, 8))
    with pytest.raises(ValueError): FSRCNN(2)(torch.rand(1, 1, 8, 8), bicubic=torch.rand(1, 1, 16, 16))
    with pytest.raises(ValueError): build_classifier('shallow', pretrained=True)


def test_dropout_probability_scaling_and_eval_identity():
    x = torch.ones(10000)
    dropout = ReplayableDropout(.2).train()
    torch.manual_seed(42); a=dropout(x)
    assert set(a.unique().tolist()) == {0.,1.25}
    assert float((a == 0).float().mean()) == pytest.approx(.2,abs=.025)
    torch.testing.assert_close(dropout.eval()(x),x,atol=0,rtol=0)
