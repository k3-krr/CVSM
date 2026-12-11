
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# 1. TensorFlow-compatible SAME padding
# --------------------------------------------------

class Conv2dSamePadding(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        groups=1,
        bias=False
    ):
        super().__init__()

        self.kernel_size = kernel_size
        self.stride = stride

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=bias
        )

    def forward(self, x):

        height, width = x.shape[-2:]

        out_h = (height + self.stride - 1) // self.stride
        out_w = (width + self.stride - 1) // self.stride

        pad_h = max(
            (out_h - 1) * self.stride
            + self.kernel_size - height,
            0
        )

        pad_w = max(
            (out_w - 1) * self.stride
            + self.kernel_size - width,
            0
        )

        top = pad_h // 2
        bottom = pad_h - top

        left = pad_w // 2
        right = pad_w - left

        x = F.pad(
            x,
            (left, right, top, bottom)
        )

        return self.conv(x)


# --------------------------------------------------
# 2. Squeeze-and-Excitation
# --------------------------------------------------

class SqueezeExcitation(nn.Module):

    def __init__(self, channels, reduced_channels):
        super().__init__()

        self.reduce = nn.Conv2d(
            channels,
            reduced_channels,
            kernel_size=1,
            bias=True
        )

        self.expand = nn.Conv2d(
            reduced_channels,
            channels,
            kernel_size=1,
            bias=True
        )

    def forward(self, x):

        scale = F.adaptive_avg_pool2d(x, 1)

        scale = F.silu(self.reduce(scale))

        scale = torch.sigmoid(self.expand(scale))

        return x * scale


# --------------------------------------------------
# 3. MBConv block
# --------------------------------------------------

class MBConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        expand_ratio,
        kernel_size,
        stride,
        se_channels
    ):
        super().__init__()

        expanded_channels = in_channels * expand_ratio

        self.use_residual = (
            stride == 1
            and in_channels == out_channels
        )

        # Expansion
        self.expand_conv = None
        self.expand_bn = None

        if expand_ratio != 1:

            self.expand_conv = nn.Conv2d(
                in_channels,
                expanded_channels,
                kernel_size=1,
                bias=False
            )

            self.expand_bn = nn.BatchNorm2d(
                expanded_channels,
                eps=0.001,
                momentum=0.01
            )

        # Depthwise convolution
        self.depthwise_conv = Conv2dSamePadding(
            expanded_channels,
            expanded_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=expanded_channels,
            bias=False
        )

        self.depthwise_bn = nn.BatchNorm2d(
            expanded_channels,
            eps=0.001,
            momentum=0.01
        )

        # SE
        self.se = SqueezeExcitation(
            expanded_channels,
            se_channels
        )

        # Projection
        self.project_conv = nn.Conv2d(
            expanded_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.project_bn = nn.BatchNorm2d(
            out_channels,
            eps=0.001,
            momentum=0.01
        )

    def forward(self, x):

        identity = x

        if self.expand_conv is not None:

            x = self.expand_conv(x)
            x = self.expand_bn(x)
            x = F.silu(x)

        x = self.depthwise_conv(x)
        x = self.depthwise_bn(x)
        x = F.silu(x)

        x = self.se(x)

        x = self.project_conv(x)
        x = self.project_bn(x)

        if self.use_residual:
            x = x + identity

        return x


# --------------------------------------------------
# 4. Complete CVSM EfficientNet-B0 encoder
# --------------------------------------------------

class CVSMEfficientNetB0(nn.Module):

    def __init__(self):
        super().__init__()

        # TensorFlow stem uses padding='valid'
        self.stem_conv = nn.Conv2d(
            1,
            32,
            kernel_size=3,
            stride=2,
            padding=0,
            bias=False
        )

        self.stem_bn = nn.BatchNorm2d(
            32,
            eps=0.001,
            momentum=0.01
        )

        # in, out, expansion, kernel, stride, SE channels

        configs = [

            (32,   16, 1, 3, 1,  8),

            (16,   24, 6, 3, 2,  4),
            (24,   24, 6, 3, 1,  6),

            (24,   40, 6, 5, 2,  6),
            (40,   40, 6, 5, 1, 10),

            (40,   80, 6, 3, 2, 10),
            (80,   80, 6, 3, 1, 20),
            (80,   80, 6, 3, 1, 20),

            (80,  112, 6, 5, 1, 20),
            (112, 112, 6, 5, 1, 28),
            (112, 112, 6, 5, 1, 28),

            (112, 192, 6, 5, 2, 28),
            (192, 192, 6, 5, 1, 48),
            (192, 192, 6, 5, 1, 48),
            (192, 192, 6, 5, 1, 48),

            (192, 320, 6, 3, 1, 48)
        ]

        self.blocks = nn.ModuleList()

        for config in configs:

            block = MBConv(
                in_channels=config[0],
                out_channels=config[1],
                expand_ratio=config[2],
                kernel_size=config[3],
                stride=config[4],
                se_channels=config[5]
            )

            self.blocks.append(block)

        # Top convolution
        self.top_conv = nn.Conv2d(
            320,
            1280,
            kernel_size=1,
            bias=False
        )

        self.top_bn = nn.BatchNorm2d(
            1280,
            eps=0.001,
            momentum=0.01
        )

    # --------------------------------------------------
    # Forward pass
    # --------------------------------------------------

    

    def forward(self, x):

    # TensorFlow Rescaling layer
        x = x * (1.0 / 255.0)

    # TensorFlow Normalization layer
    # Mean = 0, Variance = 1
    # Therefore, no additional transformation is needed.

    # TensorFlow stem_conv_pad
        x = torch.nn.functional.pad(
            x,
            (0, 1, 0, 1),
            mode="constant",
            value=0
        )

    # Stem convolution
        x = self.stem_conv(x)

    # Stem BatchNorm
        x = self.stem_bn(x)

    # Stem Swish activation
        x = torch.nn.functional.silu(x)

    # Remaining EfficientNet blocks
        for block in self.blocks:
            x = block(x)

    # Top convolution
        x = self.top_conv(x)
        x = self.top_bn(x)
        x = torch.nn.functional.silu(x)

    # Global max pooling
        x = torch.nn.functional.adaptive_max_pool2d(
            x, (1, 1)
        )

        return torch.flatten(x, 1)

