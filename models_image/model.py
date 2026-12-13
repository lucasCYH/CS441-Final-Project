"""Image classifiers and portable checkpoint helpers."""
import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights, resnet18, ResNet18_Weights


class DualViewMobileNet(nn.Module):
    """Shared MobileNet features with learned global/hand-view fusion."""
    expects_dual = True

    def __init__(self, pretrained=False):
        super().__init__()
        base = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
        self.features = base.features
        self.last_channel = base.last_channel
        self.classifier = nn.Sequential(nn.Dropout(.3), nn.Linear(2 * self.last_channel, 8))

    def initialize_single_view(self, state):
        self.features.load_state_dict({k.removeprefix('features.'):v for k,v in state.items() if k.startswith('features.')})
        with torch.no_grad():
            self.classifier[1].weight.zero_()
            self.classifier[1].weight[:, :self.last_channel].copy_(state['classifier.1.weight'])
            self.classifier[1].bias.copy_(state['classifier.1.bias'])

    def forward(self, images):
        if images.ndim != 5 or images.shape[1] != 2:
            raise ValueError('Expected [batch, global/hand views, RGB, height, width]')
        features = self.features(images.flatten(0, 1))
        pooled = torch.nn.functional.adaptive_avg_pool2d(features, 1).flatten(1)
        return self.classifier(pooled.reshape(images.shape[0], -1))


class SpatialHandMobileNet(DualViewMobileNet):
    """Retain four hand regions alongside the global image descriptor."""
    def __init__(self, pretrained=False):
        super().__init__(pretrained)
        self.classifier = nn.Sequential(nn.Dropout(.3), nn.Linear(5 * self.last_channel, 8))

    def initialize_dual(self, state):
        self.features.load_state_dict({k.removeprefix('features.'): v
                                       for k, v in state.items() if k.startswith('features.')})
        channels = self.last_channel
        with torch.no_grad():
            old = state['classifier.1.weight']
            self.classifier[1].weight[:, :channels].copy_(old[:, :channels])
            self.classifier[1].weight[:, channels:].copy_(old[:, channels:].repeat_interleave(4, dim=1) / 4)
            self.classifier[1].bias.copy_(state['classifier.1.bias'])

    def forward(self, images):
        if images.ndim != 5 or images.shape[1] != 2:
            raise ValueError('Expected [batch, global/hand views, RGB, height, width]')
        features = self.features(images.flatten(0, 1))
        views = features.reshape(images.shape[0], 2, *features.shape[1:])
        global_features = views[:, 0].mean(dim=(-2, -1))
        hand_features = spatial_grid_pool(views[:, 1], bins=2)
        return self.classifier(torch.cat([global_features, hand_features], dim=1))


class ResNetClassifier(nn.Module):
    """Expose the same backbone/head interface as MobileNet for training."""
    def __init__(self, pretrained=False):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.last_channel = backbone.fc.in_features
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.last_channel, 8))

    def forward(self, images):
        pooled = torch.nn.functional.adaptive_avg_pool2d(self.features(images), (1, 1)).flatten(1)
        return self.classifier(pooled)


def spatial_grid_pool(features, bins=4):
    """Adaptive average pooling, including non-divisible sizes on MPS."""
    height, width = features.shape[-2:]
    regions = []
    for row in range(bins):
        top, bottom = row * height // bins, ((row + 1) * height + bins - 1) // bins
        for column in range(bins):
            left, right = column * width // bins, ((column + 1) * width + bins - 1) // bins
            regions.append(features[..., top:bottom, left:right].mean(dim=(-2, -1)))
    return torch.stack(regions, dim=-1).flatten(1)


class SpatialResNetClassifier(nn.Module):
    """Keep a 4x4 layout instead of collapsing the hand to one pooled vector."""
    def __init__(self, pretrained=False):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        # Retain stride-16 features; convolution weights remain compatible.
        backbone.layer4[0].conv1.stride = (1, 1)
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.last_channel = backbone.fc.in_features * 16
        self.classifier = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(self.last_channel, 256), nn.ReLU(),
            nn.Dropout(0.4), nn.Linear(256, 8))

    def forward(self, images):
        pooled = spatial_grid_pool(self.features(images))
        return self.classifier(pooled)


def build_model(pretrained=False, frozen=False, architecture='mobilenet_v2'):
    if architecture == 'mobilenet_v2':
        model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None)
        model.classifier[1] = nn.Linear(model.last_channel, 8)
    elif architecture == 'mobilenet_v2_dual':
        model = DualViewMobileNet(pretrained)
    elif architecture == 'mobilenet_v2_dual_spatial':
        model = SpatialHandMobileNet(pretrained)
    elif architecture == 'resnet18':
        model = ResNetClassifier(pretrained)
    elif architecture == 'resnet18_spatial':
        model = SpatialResNetClassifier(pretrained)
    else:
        raise ValueError(f'Unknown architecture: {architecture}')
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
