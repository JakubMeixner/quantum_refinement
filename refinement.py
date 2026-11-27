"""Checkpoint-compatible PathMNIST classifier from the hackathon notebook."""

import torch
from torch import nn
from torch.utils.data import Dataset


class PathMNISTImages(Dataset):
    def __init__(self, data, split):
        self.images = data[f"{split}_images"]
        self.labels = data[f"{split}_labels"].reshape(-1)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index]).permute(2, 0, 1)
        return (image.float() / 255 - 0.5) / 0.5, int(self.labels[index])

    def __len__(self):
        return len(self.labels)


def convolution(in_channels, out_channels, *, padding=0, pool=False):
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=padding),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    ]
    if pool:
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)


class QuantumRefinementNet(nn.Module):
    def __init__(self, *, quantum_refinement=False, freeze=False, tbi_params=None):
        super().__init__()
        self.layer1 = convolution(3, 16)
        self.layer2 = convolution(16, 16, pool=True)
        self.layer3 = convolution(16, 64)
        self.layer4 = convolution(64, 64)
        self.layer5 = convolution(64, 64, padding=1, pool=True)
        self.fc1 = nn.Sequential(nn.Linear(64 * 4 * 4, 128), nn.ReLU())
        self.classical_layer = nn.Sequential(nn.Linear(128, 128), nn.ReLU())
        # This historical layer is serialized but is not called by forward().
        self.end_layer = nn.Sequential(nn.Linear(128, 9), nn.ReLU())
        self.quantum_layer = None
        if quantum_refinement:
            from ptseries.models.pt_layer import PTLayer

            self.quantum = PTLayer(
                (0, 1, 0),
                in_features=2,
                observable="avg-photons",
                tbi_params=tbi_params,
                n_samples=300,
                gradient_mode="spsa",
            )
            self.quantum_layer = nn.Sequential(
                nn.Linear(128, 2), self.quantum, nn.Linear(3, 128), nn.Sigmoid()
            )
        if freeze:
            for layer in (*self.convolutions, self.fc1, self.classical_layer):
                layer.requires_grad_(False)

    @property
    def convolutions(self):
        return self.layer1, self.layer2, self.layer3, self.layer4, self.layer5

    def embed(self, images):
        features = images
        for layer in self.convolutions:
            features = layer(features)
        return self.fc1(features.flatten(1))

    def forward(self, images, *, use_residual=True):
        features = self.embed(images)
        scores = self.classical_layer(features)
        if use_residual and self.quantum_layer is not None:
            scores = scores + self.quantum_layer(features) / 2
        return scores


def load_partial(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    mismatch = model.load_state_dict(checkpoint, strict=False)
    expected = {"end_layer.0.weight", "end_layer.0.bias"}
    if model.quantum_layer is not None:
        expected.update(f"quantum_layer.{index}.{key}" for index in (0, 2)
                        for key in ("weight", "bias"))
    if set(mismatch.missing_keys) != expected or mismatch.unexpected_keys:
        raise ValueError(f"Unexpected checkpoint keys: {mismatch}")
    return checkpoint
