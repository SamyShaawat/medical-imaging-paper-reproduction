"""U-Net and UNet++, written after Zhou et al., "UNet++: Redesigning Skip Connections to
Exploit Multiscale Features in Image Segmentation", IEEE TMI 2020, and the authors'
repository github.com/MrGiovanni/UNetPlusPlus.

Both return a list of logit maps [B,1,H,W]; H and W must be divisible by 16.
"""

import torch
from torch import nn

WIDTHS = [32, 64, 128, 256, 512]


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """One node: two 3x3 convolutions with ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.ReLU(),
    )


def _init_weights(module: nn.Module) -> None:
    """He normal weights and zero bias (the authors' Keras code uses he_normal)."""
    if isinstance(module, nn.Conv2d | nn.ConvTranspose2d):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        nn.init.zeros_(module.bias)


def up_conv(level: int) -> nn.ConvTranspose2d:
    """Upsample from level + 1 to level: double the size, shrink the channels."""
    return nn.ConvTranspose2d(WIDTHS[level + 1], WIDTHS[level], 2, stride=2)


class UNet(nn.Module):
    def __init__(self, in_ch: int = 3):
        super().__init__()
        ins = [in_ch, *WIDTHS[:-1]]
        self.down = nn.ModuleList(conv_block(i, o) for i, o in zip(ins, WIDTHS, strict=True))
        self.up = nn.ModuleList(up_conv(i) for i in range(4))
        # Decoder input: the skip connection plus the upsampled map, so 2 * width.
        self.dec = nn.ModuleList(conv_block(2 * w, w) for w in WIDTHS[:-1])
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(WIDTHS[0], 1, 1)
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        skips = [self.down[0](x)]
        for block in self.down[1:]:
            skips.append(block(self.pool(skips[-1])))
        x = skips[-1]
        for i in reversed(range(4)):
            x = self.dec[i](torch.cat([skips[i], self.up[i](x)], dim=1))
        return [self.head(x)]


class UNetPP(nn.Module):
    """Node X[i][j]: level i (depth), j-th node along the skip pathway."""

    def __init__(self, in_ch: int = 3, deep_supervision: bool = False):
        super().__init__()
        ins = [in_ch, *WIDTHS[:-1]]
        self.down = nn.ModuleList(conv_block(i, o) for i, o in zip(ins, WIDTHS, strict=True))
        # up[i][j-1] and node[i][j-1] belong to X[i][j]; level i has nodes j = 1 .. 4-i.
        self.up = nn.ModuleList(nn.ModuleList(up_conv(i) for _ in range(4 - i)) for i in range(4))
        # Input: j earlier nodes on the same level plus one upsampled map.
        self.node = nn.ModuleList(
            nn.ModuleList(conv_block((j + 1) * WIDTHS[i], WIDTHS[i]) for j in range(1, 5 - i))
            for i in range(4)
        )
        self.pool = nn.MaxPool2d(2)
        # Deep supervision: one output on each of X[0][1..4]; otherwise only on X[0][4].
        self.heads = nn.ModuleList(
            nn.Conv2d(WIDTHS[0], 1, 1) for _ in range(4 if deep_supervision else 1)
        )
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        nodes = [[self.down[0](x)]]
        for i in range(1, 5):
            nodes.append([self.down[i](self.pool(nodes[i - 1][0]))])
        for j in range(1, 5):  # column by column, so the inputs already exist
            for i in range(5 - j):
                up = self.up[i][j - 1](nodes[i + 1][j - 1])
                nodes[i].append(self.node[i][j - 1](torch.cat([*nodes[i], up], dim=1)))
        last = nodes[0][-len(self.heads) :]
        return [head(node) for head, node in zip(self.heads, last, strict=True)]


def build_model(arch: str) -> nn.Module:
    """The three experiment arms: unet, unetpp, unetpp_ds."""
    if arch == "unet":
        return UNet()
    return UNetPP(deep_supervision=arch == "unetpp_ds")
