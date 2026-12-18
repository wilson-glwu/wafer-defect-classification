import torch
from torch import nn

from src.resnet import ResidualBlock, WaferResNet18


def test_identity_shortcut():
    block = ResidualBlock(4, 4).eval()
    assert isinstance(block.shortcut, nn.Identity)
    with torch.no_grad():
        block.conv1.weight.zero_()
        block.conv2.weight.zero_()
        inputs = torch.rand(2, 4, 8, 8)
        torch.testing.assert_close(block(inputs), inputs)


def test_projection_shortcut():
    inputs = torch.randn(2, 4, 8, 8)
    for channels, stride in ((8, 1), (4, 2), (8, 2)):
        block = ResidualBlock(4, channels, stride=stride)
        assert not isinstance(block.shortcut, nn.Identity)
        expected = (2, channels, 8 // stride, 8 // stride)
        assert block.shortcut(inputs).shape == expected
        assert block(inputs).shape == expected


def test_forward_shape():
    model = WaferResNet18().eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 2, 64, 64))
    assert logits.shape == (2, 9)
    assert torch.isfinite(logits).all()


def test_backward_and_optimizer_step():
    model = WaferResNet18()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    before = model.fc.weight.detach().clone()
    logits = model(torch.randn(2, 2, 64, 64))
    nn.CrossEntropyLoss()(logits, torch.tensor([0, 1])).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert torch.count_nonzero(model.stem[0].weight.grad)
    optimizer.step()
    assert not torch.equal(model.fc.weight, before)
