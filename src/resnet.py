import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Two-convolution residual block with an optional projection."""

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU()

        # Shortcut
        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

        else:

            self.shortcut = nn.Identity()

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity

        out = self.relu(out)

        return out


class WaferResNet18(nn.Module):
    """ResNet-18 with a two-channel, stride-one wafer-map stem."""

    def __init__(self, num_classes=9):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(
                2,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # Residual Stages
        self.layer1 = self._make_layer(
            64, 64, stride=1
        )

        self.layer2 = self._make_layer(
            64, 128, stride=2
        )

        self.layer3 = self._make_layer(
            128, 256, stride=2
        )

        self.layer4 = self._make_layer(
            256, 512, stride=2
        )

        # Classification Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(
            512,
            num_classes
        )

    def _make_layer(
        self,
        in_channels,
        out_channels,
        stride
    ):

        return nn.Sequential(

            ResidualBlock(
                in_channels,
                out_channels,
                stride=stride
            ),

            ResidualBlock(
                out_channels,
                out_channels,
                stride=1
            )
        )

    def forward(self, x):

        x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x
