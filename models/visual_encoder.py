"""
Visual Encoder for LUSEEL visual-only binaural model.

Inspired by VisualVoice (https://github.com/facebookresearch/visualvoice):
  - Lipreading: 3D Conv frontend + ShuffleNetV2 2D backbone + TCN
  - Identity: ResNet-18 frame encoder (multiframe avg pool)

We re-implement the core structure here so the module is self-contained
and can be trained/loaded independently of the VisualVoice repo.

Inputs:
    mouth_roi:   [B, T, H, W] grayscale mouth crops (e.g. 88×88)
    id_frame:    [B, 3, H, W] single identity face frame (e.g. 112×112)

Output:
    visual_emb:  [B, 640, T']  (T' is the temporal length after TCN)
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ---------------------------------------------------------------------------
# ShuffleNetV2 components (from VisualVoice lipreading_models/shufflenetv2.py)
# ---------------------------------------------------------------------------
def _conv_bn(inp: int, oup: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU(inplace=True),
    )


def _conv_1x1_bn(inp: int, oup: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU(inplace=True),
    )


def _channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    batchsize, num_channels, height, width = x.shape
    channels_per_group = num_channels // groups
    x = x.view(batchsize, groups, channels_per_group, height, width)
    x = x.transpose(1, 2).contiguous()
    x = x.view(batchsize, -1, height, width)
    return x


class _InvertedResidual(nn.Module):
    """Inverted residual block from ShuffleNetV2."""

    def __init__(self, inp: int, oup: int, stride: int, benchmodel: int):
        super().__init__()
        self.benchmodel = benchmodel
        self.stride = stride
        assert stride in [1, 2]

        oup_inc = oup // 2

        if self.benchmodel == 1:
            self.banch2 = nn.Sequential(
                nn.Conv2d(oup_inc, oup_inc, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup_inc),
                nn.ReLU(inplace=True),
                nn.Conv2d(oup_inc, oup_inc, 3, stride, 1, groups=oup_inc, bias=False),
                nn.BatchNorm2d(oup_inc),
                nn.Conv2d(oup_inc, oup_inc, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup_inc),
                nn.ReLU(inplace=True),
            )
        else:
            self.banch1 = nn.Sequential(
                nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.Conv2d(inp, oup_inc, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup_inc),
                nn.ReLU(inplace=True),
            )
            self.banch2 = nn.Sequential(
                nn.Conv2d(inp, oup_inc, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup_inc),
                nn.ReLU(inplace=True),
                nn.Conv2d(oup_inc, oup_inc, 3, stride, 1, groups=oup_inc, bias=False),
                nn.BatchNorm2d(oup_inc),
                nn.Conv2d(oup_inc, oup_inc, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup_inc),
                nn.ReLU(inplace=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.benchmodel == 1:
            x1 = x[:, : (x.shape[1] // 2), :, :]
            x2 = x[:, (x.shape[1] // 2) :, :, :]
            out = torch.cat((x1, self.banch2(x2)), 1)
        else:
            out = torch.cat((self.banch1(x), self.banch2(x)), 1)
        return _channel_shuffle(out, 2)


class _ShuffleNetV2(nn.Module):
    """ShuffleNetV2 trunk (features + conv_last + globalpool), matching VisualVoice."""

    def __init__(self, width_mult: float = 1.0):
        super().__init__()
        assert width_mult in [0.5, 1.0, 1.5, 2.0]

        if width_mult == 0.5:
            self.stage_out_channels = [-1, 24, 48, 96, 192, 1024]
        elif width_mult == 1.0:
            self.stage_out_channels = [-1, 24, 116, 232, 464, 1024]
        elif width_mult == 1.5:
            self.stage_out_channels = [-1, 24, 176, 352, 704, 1024]
        else:
            self.stage_out_channels = [-1, 24, 244, 488, 976, 2048]

        input_channel = self.stage_out_channels[1]
        self.conv1 = _conv_bn(3, input_channel, 2)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        features = []
        stage_repeats = [4, 8, 4]
        for idx_stage, num_repeat in enumerate(stage_repeats):
            output_channel = self.stage_out_channels[idx_stage + 2]
            for i in range(num_repeat):
                if i == 0:
                    features.append(_InvertedResidual(input_channel, output_channel, 2, 2))
                else:
                    features.append(_InvertedResidual(input_channel, output_channel, 1, 1))
                input_channel = output_channel
        self.features = nn.Sequential(*features)

        self.conv_last = _conv_1x1_bn(input_channel, self.stage_out_channels[-1])
        self.globalpool = nn.Sequential(nn.AdaptiveAvgPool2d(1))


# ---------------------------------------------------------------------------
# 3D Conv frontend (from VisualVoice lipreading_model.py)
# ---------------------------------------------------------------------------
class Frontend3D(nn.Module):
    """3D Conv frontend for lipreading video input.

    Input:  [B, 1, T, H, W]
    Output: [B, C_out, T', H', W']
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 24, kernel_t: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=(kernel_t, 7, 7),
                stride=(1, 2, 2),
                padding=(kernel_t // 2, 3, 3),
                bias=False,
            ),
            nn.BatchNorm3d(out_channels),
            nn.PReLU(num_parameters=out_channels),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# ResNet-18 2D backbone (simplified from VisualVoice networks.py Resnet18)
# ---------------------------------------------------------------------------
class ResNet18Backbone(nn.Module):
    """ResNet-18 trunk (conv1 + layer1-4), returns [B, C, H', W'] feature map."""

    def __init__(self, in_channels: int = 1, out_channels: int = 512):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, out_channels, 2, stride=2)

        self.out_channels = out_channels

    def _make_layer(self, in_ch: int, out_ch: int, blocks: int, stride: int = 1):
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        layers = [BasicBlock(in_ch, out_ch, stride=stride, downsample=downsample)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


# ---------------------------------------------------------------------------
# BasicBlock (from VisualVoice lipreading_models/resnet.py)
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# Temporal Convolutional Network (TCN) for lipreading
# Based on VisualVoice's TCN / MultibranchTemporalConvNet
# ---------------------------------------------------------------------------
class TemporalConvNet(nn.Module):
    """Simple TCN with dilated causal 1D convolutions.

    Input:  [B, C_in, L]
    Output: [B, C_out, L]
    """

    def __init__(self, num_inputs: int, num_channels: list, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation = 2 ** i
            in_ch = num_inputs if i == 0 else num_channels[i - 1]
            out_ch = num_channels[i]
            layers.append(
                _TemporalBlock(in_ch, out_ch, kernel_size, stride=1, dilation=dilation, dropout=dropout)
            )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TemporalBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, stride: int, dilation: int, dropout: float):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=self.padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.prelu1 = nn.PReLU(num_parameters=out_ch)
        self.prelu2 = nn.PReLU(num_parameters=out_ch)
        self.relu = nn.PReLU(num_parameters=out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=stride, padding=self.padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        crop = self.padding
        if crop > 0:
            left = crop // 2
            right = crop - left
            out = out[..., left : out.shape[-1] - right]
        out = self.prelu1(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if crop > 0:
            left = crop // 2
            right = crop - left
            out = out[..., left : out.shape[-1] - right]
        out = self.prelu2(out)
        out = self.dropout(out)
        if self.downsample is not None:
            x = self.downsample(x)
        out = out + x
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# Identity encoder: single-frame ResNet-18 → 512-dim embedding
# Based on VisualVoice's Resnet18 identity encoder
# ---------------------------------------------------------------------------
class IdentityEncoder(nn.Module):
    """Encode a single identity face frame into a 512-dim embedding.

    Input:  [B, 3, 112, 112]
    Output: [B, 512]
    """

    def __init__(self, embed_dim: int = 512, pretrained: bool = False):
        super().__init__()
        self.backbone = ResNet18Backbone(in_channels=3, out_channels=512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        if embed_dim != 512:
            raise ValueError("VisualVoice identity backbone outputs 512 dimensions")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return F.normalize(x, p=2, dim=1)


# ---------------------------------------------------------------------------
# Lipreading encoder: video mouth ROI → 1024-dim temporal features
# Based on VisualVoice's Lipreading class with ShuffleNetV2 backbone
# ---------------------------------------------------------------------------
class LipreadingEncoder(nn.Module):
    """Encode a sequence of mouth ROI frames into temporal lipreading features.

    Matches VisualVoice's Lipreading model architecture:
      - frontend3D: Conv3d(1, 24, (5,7,7)) → BN → PReLU → MaxPool3d
      - trunk: ShuffleNetV2 features + conv_last + globalpool → 1024-dim
      - tcn: TemporalConvNet over time

    Input:  [B, T, H, W]  grayscale mouth crops
    Output: [B, 512, T']    temporal feature sequence (after projection)
    """

    def __init__(
        self,
        mouth_crop_size: tuple = (88, 88),
        hidden_dim: int = 512,
        tcn_layers: int = 10,
        tcn_kernel: int = 3,
        tcn_dropout: float = 0.1,
        shufflenet_width_mult: float = 1.0,
    ):
        super().__init__()
        self.frontend3d = Frontend3D(in_channels=1, out_channels=24, kernel_t=5)

        # ShuffleNetV2 trunk matching VisualVoice's Lipreading model
        shuffle = _ShuffleNetV2(width_mult=shufflenet_width_mult)
        # trunk: features + conv_last + globalpool
        # state_dict keys: trunk.0.xxx (features), trunk.1.xxx (conv_last), trunk.2.xxx (globalpool)
        self.trunk = nn.Sequential(
            shuffle.features,
            shuffle.conv_last,
            shuffle.globalpool,
        )

        # After trunk: [B*T, 1024, 1, 1] → view → [B, T, 1024] → TCN input = 1024
        trunk_out_channels = shuffle.stage_out_channels[-1]  # 1024 for width_mult=1.0

        self.tcn = TemporalConvNet(
            num_inputs=trunk_out_channels,
            num_channels=[hidden_dim] * tcn_layers,
            kernel_size=tcn_kernel,
            dropout=tcn_dropout,
        )
        self.output_dim = hidden_dim  # 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: [B, T, H, W] mouth ROI frames
        Returns:
            [B, C_out, T'] temporal features
        """
        B, T, H, W = x.shape
        x = x.unsqueeze(1)                          # [B, 1, T, H, W]
        x = self.frontend3d(x)                       # [B, 24, T, H', W']
        _, C, T_new, H_new, W_new = x.shape

        # Reshape to 2D frames for ShuffleNet trunk
        x = x.permute(0, 2, 1, 3, 4).contiguous()   # [B, T, 24, H', W']
        x = x.view(B * T_new, C, H_new, W_new)       # [B*T, 24, H', W']

        # Trunk: [B*T, 24, H', W'] → [B*T, 1024, 1, 1]
        x = self.trunk(x)

        # Reshape back to temporal: [B*T, 1024, 1, 1] → [B, T, 1024]
        x = x.view(B, T_new, -1)                     # [B, T, 1024]

        # Transpose for TCN: [B, T, 1024] → [B, 1024, T]
        x = x.transpose(1, 2)                        # [B, 1024, T]

        # TCN over time: [B, 1024, T] → [B, 512, T]
        x = self.tcn(x)                              # [B, 512, T]
        return x


# ---------------------------------------------------------------------------
# Visual Encoder: combines lipreading + identity → 640-dim embedding
# Based on VisualVoice's feature fusion strategy
# ---------------------------------------------------------------------------
class VisualEncoder(nn.Module):
    """Combined visual encoder producing 640-dim visual embeddings.

    Data flow:
        mouth_roi [B, T, 88, 88] → LipreadingEncoder → lip_feat [B, 512, T']
        id_frame  [B, 3, 112, 112] → IdentityEncoder → id_feat [B, 512]

        id_feat broadcast over time → [B, 512, T']
        cat(lip_feat, id_feat) → [B, 1024, T']
        projection → [B, 640, T']

    Output:
        visual_emb: [B, 640, T']
    """

    def __init__(
        self,
        mouth_crop_size: tuple = (88, 88),
        id_embed_dim: int = 512,
        output_dim: int = 640,
        mouth_tcn_hidden: int = 512,
        mouth_tcn_layers: int = 10,
        mouth_tcn_kernel: int = 3,
        mouth_tcn_dropout: float = 0.1,
        pretrained_identity: bool = False,
        pretrained_lipreading: str = "",
        shufflenet_width_mult: float = 1.0,
        use_identity: bool = True,
        use_lip: bool = True,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.use_identity = use_identity
        self.use_lip = use_lip
        self.backbones_frozen = False
        if not self.use_lip and not self.use_identity:
            raise ValueError("VisualEncoder requires at least one of lip or identity features")

        self.lip_encoder = (
            LipreadingEncoder(
                mouth_crop_size=mouth_crop_size,
                hidden_dim=mouth_tcn_hidden,
                tcn_layers=mouth_tcn_layers,
                tcn_kernel=mouth_tcn_kernel,
                tcn_dropout=mouth_tcn_dropout,
                shufflenet_width_mult=shufflenet_width_mult,
            )
            if use_lip else None
        )
        self.id_encoder = (
            IdentityEncoder(embed_dim=id_embed_dim, pretrained=pretrained_identity)
            if use_identity else None
        )

        # Keep the downstream interface and trainable fusion capacity fixed.
        # Face-only replaces the lip feature *values* with zeros rather than
        # shrinking this projection, so it is a controlled input ablation.
        fusion_input_dim = mouth_tcn_hidden + (id_embed_dim if use_identity else 0)
        self.fusion_conv = nn.Sequential(
            nn.Conv1d(fusion_input_dim, output_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )

        # Load pretrained weights if provided
        if pretrained_lipreading and os.path.isfile(pretrained_lipreading):
            self._load_pretrained_lipreading(pretrained_lipreading)
        if use_identity and pretrained_identity and os.path.isfile(pretrained_identity):
            self._load_pretrained_facial(pretrained_identity)

    def freeze_backbones(self) -> None:
        """Freeze pretrained VisualVoice feature extractors, not fusion layers."""
        self.backbones_frozen = True
        for module in (self.lip_encoder, self.id_encoder):
            if module is None:
                continue
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.backbones_frozen:
            if self.lip_encoder is not None:
                self.lip_encoder.eval()
            if self.id_encoder is not None:
                self.id_encoder.eval()
        return self

    def _load_pretrained_lipreading(self, path: str) -> bool:
        """Load pretrained lipreading weights from VisualVoice format.

        Now that the architecture matches VisualVoice's Lipreading model
        (ShuffleNetV2 backbone + TCN), keys should match directly or with
        simple prefix mapping.
        """
        if self.lip_encoder is None:
            print("[VisualEncoder] Face-only mode: skipping lipreading checkpoint")
            return False
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        elif isinstance(state, dict) and "model" in state:
            state = state["model"]

        model_state = self.lip_encoder.state_dict()
        loaded = {}
        skipped_reason: dict = {}

        for k, v in state.items():
            mapped = None

            # Direct match
            if k in model_state and v.shape == model_state[k].shape:
                mapped = k
            # trunk.xxx -> lip_encoder.trunk.xxx
            elif k.startswith("trunk."):
                candidate = "trunk." + k[len("trunk."):]
                if candidate in model_state and v.shape == model_state[candidate].shape:
                    mapped = candidate
                else:
                    skipped_reason.setdefault("trunk_shape_mismatch", []).append(k)
            # frontend3D.xxx -> frontend3d.net.xxx
            elif k.startswith("frontend3D."):
                candidate = "frontend3d.net." + k[len("frontend3D."):]
                if candidate in model_state and v.shape == model_state[candidate].shape:
                    mapped = candidate
                else:
                    skipped_reason.setdefault("frontend_shape_mismatch", []).append(k)
            # tcn.tcn_trunk.xxx -> tcn.net.xxx
            elif k.startswith("tcn.tcn_trunk."):
                suffix = k[len("tcn.tcn_trunk."):]
                # The source checkpoint registers the same TCN layers both
                # by name and inside ``net``; named copies are loaded below.
                if ".net." in suffix:
                    skipped_reason.setdefault("duplicate_tcn_keys", []).append(k)
                    continue
                candidate = (
                    "tcn."
                    + suffix
                    .replace("network.", "net.")
                    .replace("batchnorm1.", "bn1.")
                    .replace("batchnorm2.", "bn2.")
                    .replace("relu1.", "prelu1.")
                    .replace("relu2.", "prelu2.")
                )
                if candidate in model_state and v.shape == model_state[candidate].shape:
                    mapped = candidate
                else:
                    skipped_reason.setdefault("tcn_shape_mismatch", []).append(k)
            # Skip: TCN classification head
            elif k.startswith("tcn.tcn_output."):
                skipped_reason.setdefault("tcn_output_head", []).append(k)
            # Skip: PReLU params
            elif ".relu" in k and (
                k.endswith(".relu.weight")
                or k.endswith(".relu1.weight")
                or k.endswith(".relu2.weight")
            ):
                skipped_reason.setdefault("prelu_params", []).append(k)
            else:
                skipped_reason.setdefault("other_no_match", []).append(k)

            if mapped is not None:
                loaded[mapped] = v

        missing, unexpected = self.lip_encoder.load_state_dict(loaded, strict=False)
        total_loaded = len(loaded)
        total_ckpt = len(state)
        print(f"[VisualEncoder] Loaded {total_loaded}/{total_ckpt} lipreading keys from {path}")
        if missing:
            print(f"  Missing: {missing[:3]} ... ({len(missing)} total)")
        if unexpected:
            print(f"  Unexpected: {unexpected[:3]}")
        for reason, keys in skipped_reason.items():
            if keys:
                print(f"  Skipped [{reason}]: {len(keys)} keys")
        return total_loaded > 0

    def _load_pretrained_facial(self, path: str) -> bool:
        """Load pretrained facial/identity encoder weights from VisualVoice format.

        Maps VisualVoice's Resnet18 (feature_extraction.xxx) to LUSEEL's
        IdentityEncoder (backbone.xxx, fc.xxx, bn.xxx).
        """
        if self.id_encoder is None:
            print("[VisualEncoder] Lip-only mode: skipping facial/identity checkpoint")
            return False
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        elif isinstance(state, dict) and "model" in state:
            state = state["model"]

        model_state = self.id_encoder.state_dict()
        loaded = {}
        skipped_reason: dict = {}

        _layer_map = {
            "0": "conv1",
            "1": "bn1",
            "4": "layer1",
            "5": "layer2",
            "6": "layer3",
            "7": "layer4",
        }

        for k, v in state.items():
            mapped = None

            if k == "conv1.weight":
                mapped = "backbone.conv1.weight"
            elif k.startswith("feature_extraction."):
                suffix = k[len("feature_extraction."):]
                parts = suffix.split(".")
                if parts[0] in _layer_map:
                    prefix = _layer_map[parts[0]]
                    if len(parts) == 1:
                        mapped = f"backbone.{prefix}"
                    else:
                        mapped = f"backbone.{prefix}." + ".".join(parts[1:])
                else:
                    skipped_reason.setdefault("unknown_layer_idx", []).append(k)
            elif k.startswith("fc."):
                mapped = k
            elif k.startswith("bn."):
                mapped = k
            elif k in model_state and v.shape == model_state[k].shape:
                mapped = k
            else:
                skipped_reason.setdefault("no_match", []).append(k)

            if mapped is not None:
                if mapped in model_state and v.shape == model_state[mapped].shape:
                    loaded[mapped] = v
                else:
                    skipped_reason.setdefault("shape_mismatch", []).append(
                        f"{k} -> {mapped}"
                    )

        missing, unexpected = self.id_encoder.load_state_dict(loaded, strict=False)
        total_loaded = len(loaded)
        total_ckpt = len(state)
        print(f"[VisualEncoder] Loaded {total_loaded}/{total_ckpt} facial/identity keys from {path}")
        if missing:
            print(f"  Missing: {missing[:3]} ... ({len(missing)} total)")
        if unexpected:
            print(f"  Unexpected: {unexpected[:3]}")
        for reason, keys in skipped_reason.items():
            if keys:
                print(f"  Skipped [{reason}]: {len(keys)} keys")
        return total_loaded > 0

    def forward(
        self,
        mouth_roi: torch.Tensor,
        id_frame: torch.Tensor,
    ) -> torch.Tensor:
        """Args:
            mouth_roi: [B, T, H, W] grayscale mouth crops
            id_frame:  [B, 3, H, W] identity face frame
        Returns:
            visual_emb: [B, 640, T']  (T' depends on input length)
        """
        if self.backbones_frozen:
            with torch.no_grad():
                lip_feat = self.lip_encoder(mouth_roi) if self.lip_encoder is not None else None
                id_feat = self.id_encoder(id_frame) if self.id_encoder is not None else None
        else:
            lip_feat = self.lip_encoder(mouth_roi) if self.lip_encoder is not None else None
            id_feat = self.id_encoder(id_frame) if self.id_encoder is not None else None

        # The lip frontend preserves the 64-frame timeline. In Face-only mode
        # use the synchronized clip length only as a *time axis* and put a
        # fixed all-zero placeholder in the lip slot; mouth pixels are never
        # read by a neural layer or allowed to affect the output.
        temporal_length = lip_feat.shape[-1] if lip_feat is not None else mouth_roi.shape[1]
        if lip_feat is None:
            lip_feat = id_frame.new_zeros(
                id_frame.shape[0], self.fusion_conv[0].in_channels - id_feat.shape[1], temporal_length
            )
        if id_feat is None:
            fused = lip_feat
        else:
            id_feat_expanded = id_feat.unsqueeze(-1).expand(-1, -1, temporal_length)
            fused = torch.cat([lip_feat, id_feat_expanded], dim=1)

        visual_emb = self.fusion_conv(fused)
        return visual_emb
