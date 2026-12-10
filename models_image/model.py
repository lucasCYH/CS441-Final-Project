"""MobileNetV2 model and portable checkpoint helpers."""
import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


def build_model(pretrained=False, frozen=False):
    model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
    model.classifier[1] = nn.Linear(model.last_channel, 8)
    for parameter in model.features.parameters():
        parameter.requires_grad = not frozen
    return model


def choose_device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()
