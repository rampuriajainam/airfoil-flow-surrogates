"""The three models: plain CNN, U-Net (with and without skips) and FNO.

All take x of shape [B, 3, H, W] (free-stream x, free-stream y, mask, normalised)
and return [B, 3, H, W] (pressure, ux, uy, normalised). H and W must be divisible by 16
for the CNN and U-Net (128 and 64 both work).
"""
import torch
import torch.nn as nn


class CNN(nn.Module):
    """Encoder-decoder without skips. 4 stride-2 convs down (128 -> 8), 4 transposed convs up."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU(),
        )
        # ConvTranspose2d(k=4, s=2, p=1) exactly doubles the size
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),   # no ReLU: targets can be negative
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(conv_bn(cin, cout, stride=2), conv_bn(cout, cout))

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """Upsample x2, then (optionally) concat the encoder feature of the same size, then conv."""

    def __init__(self, cin, cskip, cout, skip=True):
        super().__init__()
        self.skip = skip
        self.up = nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False),
                                nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.conv = conv_bn(cout + (cskip if skip else 0), cout)

    def forward(self, x, enc):
        x = self.up(x)
        if self.skip:
            x = torch.cat([x, enc], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """U-Net with 4 levels. skips=False gives the same network with the skips removed
    (the decoder convs then have fewer input channels, everything else is the same)."""

    def __init__(self, base=32, skips=True):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]          # 32 64 128 256 512
        self.stem = nn.Sequential(conv_bn(3, c[0]), conv_bn(c[0], c[0]))   # 128x128
        self.d1, self.d2 = Down(c[0], c[1]), Down(c[1], c[2])            # 64, 32
        self.d3, self.d4 = Down(c[2], c[3]), Down(c[3], c[4])            # 16, 8
        self.u4 = Up(c[4], c[3], c[3], skips)                            # 16
        self.u3 = Up(c[3], c[2], c[2], skips)                            # 32
        self.u2 = Up(c[2], c[1], c[1], skips)                            # 64
        self.u1 = Up(c[1], c[0], c[0], skips)                            # 128
        self.head = nn.Conv2d(c[0], 3, 1)

    def forward(self, x):
        s0 = self.stem(x)
        e1 = self.d1(s0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        b = self.d4(e3)
        y = self.u4(b, e3)
        y = self.u3(y, e2)
        y = self.u2(y, e1)
        y = self.u1(y, s0)
        return self.head(y)


def make_fno(n_modes=16, hidden=32, pad=0.125):
    """FNO from the neuraloperator library (v2.0.0).

    In this version n_modes counts ALL kept modes along a dimension (positive and
    negative frequencies), so n_modes=16 keeps frequencies -8..7, i.e. k_max = 8 in
    the paper's notation. domain_padding is a fraction of the grid size.
    The library adds the (x, y) grid as 2 extra input channels by itself.
    hidden=32 is the width used in the FNO paper; 64 was ~2x slower on my GPU.
    """
    from neuralop.models import FNO
    return FNO(n_modes=(n_modes, n_modes), in_channels=3, out_channels=3,
               hidden_channels=hidden, n_layers=4,
               domain_padding=pad if pad > 0 else None)


def build(name, modes=16, pad=0.125):
    if name == "cnn":
        return CNN()
    if name == "unet":
        return UNet(skips=True)
    if name == "unet_noskip":
        return UNet(skips=False)
    if name == "fno":
        return make_fno(modes, pad=pad)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
