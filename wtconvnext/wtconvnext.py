""" WTConvNeXt for Multimodal Pathomics
Modified to match custom ResNet interface:
- Inputs: kwargs['x_path']
- Outputs: (feat_f3, features, hazard, pred, path_grads)
- Custom projection heads (fc_new1, fc_new2)
"""

from functools import partial
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import Parameter  # Added specific import
import numpy as np

from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.layers import trunc_normal_, AvgPool2dSame, DropPath, Mlp, GlobalResponseNormMlp, \
    LayerNorm2d, LayerNorm, create_conv2d, get_act_layer, make_divisible, to_ntuple
# Removed standard classifier head imports as we replace them
from timm.models._builder import build_model_with_cfg
from timm.models._features import feature_take_indices
from timm.models._manipulate import named_apply, checkpoint_seq
from timm.models._registry import generate_default_cfgs, register_model

from wtconv import WTConv2d

__all__ = ['WTConvNeXt']

wtconvnext_pretrained = {
    "wtconvnext_tiny" : r"/home/zxy/桌面/LT/code/CT+WSI_Multimodal_distill_wtconv/pretrained/WTConvNeXt_tiny_5_300e_ema.pth"
}


class Downsample(nn.Module):
    def __init__(self, in_chs, out_chs, stride=1, dilation=1):
        super().__init__()
        avg_stride = stride if dilation == 1 else 1
        if stride > 1 or dilation > 1:
            avg_pool_fn = AvgPool2dSame if avg_stride == 1 and dilation > 1 else nn.AvgPool2d
            self.pool = avg_pool_fn(2, avg_stride, ceil_mode=True, count_include_pad=False)
        else:
            self.pool = nn.Identity()

        if in_chs != out_chs:
            self.conv = create_conv2d(in_chs, out_chs, 1, stride=1)
        else:
            self.conv = nn.Identity()

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class WTConvNeXtBlock(nn.Module):
    def __init__(
            self,
            in_chs: int,
            out_chs: Optional[int] = None,
            kernel_size: int = 5,
            stride: int = 1,
            dilation: Union[int, Tuple[int, int]] = (1, 1),
            mlp_ratio: float = 4,
            conv_mlp: bool = False,
            conv_bias: bool = True,
            use_grn: bool = False,
            ls_init_value: Optional[float] = 1e-6,
            act_layer: Union[str, Callable] = 'gelu',
            norm_layer: Optional[Callable] = None,
            drop_path: float = 0.,
            wt_levels: int = 0,
    ):
        super().__init__()
        out_chs = out_chs or in_chs
        dilation = to_ntuple(2)(dilation)
        act_layer = get_act_layer(act_layer)
        if not norm_layer:
            norm_layer = LayerNorm2d if conv_mlp else LayerNorm
        mlp_layer = partial(GlobalResponseNormMlp if use_grn else Mlp, use_conv=conv_mlp)
        self.use_conv_mlp = conv_mlp
        self.conv_dw = WTConv2d(
            in_chs,
            out_chs,
            kernel_size=kernel_size,
            stride=stride,
            bias=conv_bias,
            wt_levels=wt_levels,
        )

        self.norm = norm_layer(out_chs)
        self.mlp = mlp_layer(out_chs, int(mlp_ratio * out_chs), act_layer=act_layer)
        self.gamma = nn.Parameter(ls_init_value * torch.ones(out_chs)) if ls_init_value is not None else None
        if in_chs != out_chs or stride != 1 or dilation[0] != dilation[1]:
            self.shortcut = Downsample(in_chs, out_chs, stride=stride, dilation=dilation[0])
        else:
            self.shortcut = nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.conv_dw(x)
        if self.use_conv_mlp:
            x = self.norm(x)
            x = self.mlp(x)
        else:
            x = x.permute(0, 2, 3, 1)
            x = self.norm(x)
            x = self.mlp(x)
            x = x.permute(0, 3, 1, 2)
        if self.gamma is not None:
            x = x.mul(self.gamma.reshape(1, -1, 1, 1))

        x = self.drop_path(x) + self.shortcut(shortcut)
        return x


class WTConvNeXtStage(nn.Module):
    def __init__(
            self,
            in_chs,
            out_chs,
            kernel_size=5,
            stride=2,
            depth=2,
            dilation=(1, 1),
            drop_path_rates=None,
            ls_init_value=1.0,
            conv_mlp=False,
            conv_bias=True,
            use_grn=False,
            act_layer='gelu',
            norm_layer=None,
            norm_layer_cl=None,
            wt_levels=0,
    ):
        super().__init__()
        self.grad_checkpointing = False

        if in_chs != out_chs or stride > 1 or dilation[0] != dilation[1]:
            ds_ks = 2 if stride > 1 or dilation[0] != dilation[1] else 1
            pad = 'same' if dilation[1] > 1 else 0
            self.downsample = nn.Sequential(
                norm_layer(in_chs),
                create_conv2d(
                    in_chs,
                    out_chs,
                    kernel_size=ds_ks,
                    stride=stride,
                    dilation=dilation[0],
                    padding=pad,
                    bias=conv_bias,
                ),
            )
            in_chs = out_chs
        else:
            self.downsample = nn.Identity()

        drop_path_rates = drop_path_rates or [0.] * depth
        stage_blocks = []
        for i in range(depth):
            stage_blocks.append(WTConvNeXtBlock(
                in_chs=in_chs,
                out_chs=out_chs,
                kernel_size=kernel_size,
                dilation=dilation[1],
                drop_path=drop_path_rates[i],
                ls_init_value=ls_init_value,
                conv_mlp=conv_mlp,
                conv_bias=conv_bias,
                use_grn=use_grn,
                act_layer=act_layer,
                norm_layer=norm_layer if conv_mlp else norm_layer_cl,
                wt_levels=wt_levels,
            ))
            in_chs = out_chs
        self.blocks = nn.Sequential(*stage_blocks)

    def forward(self, x):
        x = self.downsample(x)
        if self.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq(self.blocks, x)
        else:
            x = self.blocks(x)
        return x


class WTConvNeXt(nn.Module):
    r""" WTConvNeXt Modified for Custom Multimodal Interface
    """

    def __init__(
            self,
            in_chans: int = 3,
            num_classes: int = 7,  # Default changed to match ResNet typical usage
            path_dim: int = 32,    # Added for projection
            return_grad = "False",
            act: Optional[nn.Module] = None, # Added for custom activation
            output_stride: int = 32,
            depths: Tuple[int, ...] = (3, 3, 9, 3),
            dims: Tuple[int, ...] = (96, 192, 384, 768),
            kernel_sizes: Union[int, Tuple[int, ...]] = 5,
            ls_init_value: Optional[float] = 1e-6,
            stem_type: str = 'patch',
            patch_size: int = 4,
            head_init_scale: float = 1.,
            head_norm_first: bool = False, # Kept but ignored for custom head
            head_hidden_size: Optional[int] = None, # Kept but ignored
            conv_mlp: bool = False,
            conv_bias: bool = True,
            use_grn: bool = False,
            act_layer: Union[str, Callable] = 'gelu',
            norm_layer: Optional[Union[str, Callable]] = None,
            norm_eps: Optional[float] = None,
            drop_rate: float = 0.,
            drop_path_rate: float = 0.,
            wt_levels: Tuple[int, ...] = (5, 4, 3, 2),
            **kwargs, # Catch other kwargs
    ):
        super().__init__()
        assert output_stride in (8, 16, 32)
        kernel_sizes = to_ntuple(4)(kernel_sizes)
        if norm_layer is None:
            norm_layer = LayerNorm2d
            norm_layer_cl = norm_layer if conv_mlp else LayerNorm
            if norm_eps is not None:
                norm_layer = partial(norm_layer, eps=norm_eps)
                norm_layer_cl = partial(norm_layer_cl, eps=norm_eps)
        else:
            assert conv_mlp,\
                'If a norm_layer is specified, conv MLP must be used so all norm expect rank-4, channels-first input'
            norm_layer_cl = norm_layer
            if norm_eps is not None:
                norm_layer_cl = partial(norm_layer_cl, eps=norm_eps)

        self.num_classes = num_classes
        self.drop_rate = drop_rate
        self.feature_info = []

        # --- Stem Construction ---
        assert stem_type in ('patch', 'overlap', 'overlap_tiered')
        if stem_type == 'patch':
            self.stem = nn.Sequential(
                nn.Conv2d(in_chans, dims[0], kernel_size=patch_size, stride=patch_size, bias=conv_bias),
                norm_layer(dims[0]),
            )
            stem_stride = patch_size
        else:
            mid_chs = make_divisible(dims[0] // 2) if 'tiered' in stem_type else dims[0]
            self.stem = nn.Sequential(
                nn.Conv2d(in_chans, mid_chs, kernel_size=3, stride=2, padding=1, bias=conv_bias),
                nn.Conv2d(mid_chs, dims[0], kernel_size=3, stride=2, padding=1, bias=conv_bias),
                norm_layer(dims[0]),
            )
            stem_stride = 4

        # --- Stage Construction ---
        # Note: We are using a ModuleList or simply splitting the Sequential later for manual access
        # But for compatibility with timm loading, we keep self.stages as Sequential
        # We will access them by index in forward()
        dp_rates = [x.tolist() for x in torch.linspace(0, drop_path_rate, sum(depths)).split(depths)]
        stages_list = []
        prev_chs = dims[0]
        curr_stride = stem_stride
        dilation = 1

        for i in range(4):
            stride = 2 if curr_stride == 2 or i > 0 else 1
            if curr_stride >= output_stride and stride > 1:
                dilation *= stride
                stride = 1
            curr_stride *= stride
            first_dilation = 1 if dilation in (1, 2) else 2
            out_chs = dims[i]
            stages_list.append(WTConvNeXtStage(
                prev_chs,
                out_chs,
                kernel_size=kernel_sizes[i],
                stride=stride,
                dilation=(first_dilation, dilation),
                depth=depths[i],
                drop_path_rates=dp_rates[i],
                ls_init_value=ls_init_value,
                conv_mlp=conv_mlp,
                conv_bias=conv_bias,
                use_grn=use_grn,
                act_layer=act_layer,
                norm_layer=norm_layer,
                norm_layer_cl=norm_layer_cl,
                wt_levels=wt_levels[i],
            ))
            prev_chs = out_chs
            self.feature_info += [dict(num_chs=prev_chs, reduction=curr_stride, module=f'stages.{i}')]

        self.stages = nn.Sequential(*stages_list)
        self.num_features = prev_chs

        # --- Custom Head & Output Params (Matching ResNet) ---

        # Pre-head normalization (Standard in ConvNeXt)
        self.norm_pre = norm_layer(self.num_features)

        # Global Avg Pooling (Manual)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # FC New 1: Projection to path_dim
        self.fc_new1 = nn.Sequential(
            nn.Linear(self.num_features, path_dim),
            nn.BatchNorm1d(path_dim),
            nn.ReLU(inplace=True)
        )

        # FC New 2: Prediction head
        self.fc_new2 = nn.Linear(path_dim, num_classes)

        # Activation and Scaling parameters
        self.act = act
        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

        # Initialize weights
        named_apply(partial(_init_weights, head_init_scale=head_init_scale), self)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {k for k, _ in self.named_parameters() if 'wavelet_scale' in k or 'base_scale' in k}

    @torch.jit.ignore
    def group_matcher(self, coarse=False):
        return dict(
            stem=r'^stem',
            blocks=r'^stages\.(\d+)' if coarse else [
                (r'^stages\.(\d+)\.downsample', (0,)),
                (r'^stages\.(\d+)\.blocks\.(\d+)', None),
                (r'^norm_pre', (99999,))
            ]
        )

    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True):
        for s in self.stages:
            s.grad_checkpointing = enable

    @torch.jit.ignore
    def get_classifier(self) -> nn.Module:
        return self.fc_new2

    def reset_classifier(self, num_classes: int, global_pool: Optional[str] = None):
        # Note: This might break strict logic if called externally, but allows basic resets
        self.num_classes = num_classes
        self.fc_new2 = nn.Linear(self.fc_new1[0].out_features, num_classes)

    def _forward_impl(self, x):
        # 1. Stem
        x = self.stem(x)

        # 2. Forward through stages to capture intermediates
        # Access stages by index from Sequential

        # Stage 0
        x = self.stages[0](x)

        # Stage 1
        x = self.stages[1](x)

        # Stage 2 -> This corresponds to ResNet layer3 output
        x = self.stages[2](x)
        fmaps_b3 = x # Capture for feat_f3

        # Stage 3 -> Final Features
        x = self.stages[3](x)
        fmaps_b4 = x

        # 3. Process Intermediates (feat_f3)
        # ResNet logic: flatten(avgpool(fmaps_b3))
        feat_f3 = torch.flatten(self.avgpool(fmaps_b3), 1)

        # 4. Process Final Features
        x = self.norm_pre(fmaps_b4) # ConvNeXt final norm
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        # 5. Projection and Prediction
        features = self.fc_new1(x) # [bs, path_dim]
        hazard = self.fc_new2(features) # [bs, num_classes]

        # 6. Activation and Scaling
        pred = None # Default if no act
        if self.act is not None:
            pred = self.act(hazard)
            if isinstance(self.act, nn.Sigmoid):
                pred = pred * self.output_range + self.output_shift

        # 7. Gradients (Placeholder)
        path_grads = None

        return feat_f3, features, hazard, pred, path_grads

    def forward(self, **kwargs):
        # Interface adapter for Multimodal framework
        x = kwargs['x_path']
        return self._forward_impl(x)


def _init_weights(module, name=None, head_init_scale=1.0):
    if isinstance(module, nn.Conv2d):
        trunc_normal_(module.weight, std=.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=.02)
        nn.init.zeros_(module.bias)
        if name and 'fc_new' in name: # Modified check
            module.weight.data.mul_(head_init_scale)
            module.bias.data.mul_(head_init_scale)


def checkpoint_filter_fn(state_dict, model):
    """ Remap FB/timm checkpoints -> Custom WTConvNeXt """
    # Removing standard head mapping logic as we have custom heads
    # We mainly want to map the backbone (stem + stages)

    if 'model' in state_dict:
        state_dict = state_dict['model']

    out_dict = {}
    import re
    for k, v in state_dict.items():
        # Standard remapping logic from original code
        k = k.replace('downsample_layers.0.', 'stem.')
        k = re.sub(r'stages.([0-9]+).([0-9]+)', r'stages.\1.blocks.\2', k)
        k = re.sub(r'downsample_layers.([0-9]+).([0-9]+)', r'stages.\1.downsample.\2', k)
        k = k.replace('dwconv', 'conv_dw')
        k = k.replace('pwconv', 'mlp.fc')
        if 'grn' in k:
            k = k.replace('grn.beta', 'mlp.grn.bias')
            k = k.replace('grn.gamma', 'mlp.grn.weight')
            v = v.reshape(v.shape[-1])

        # Skip head weights from pre-trained ImageNet models
        # because our heads (fc_new1, fc_new2) are completely different sizes/purposes
        if 'head.' in k:
            continue

        if k.startswith('norm.'):
            k = k.replace('norm', 'norm_pre') # Map final norm

        out_dict[k] = v

    return out_dict


def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': (7, 7),
        'crop_pct': 0.875, 'interpolation': 'bicubic',
        'mean': IMAGENET_DEFAULT_MEAN, 'std': IMAGENET_DEFAULT_STD,
        'first_conv': 'stem.0', 'classifier': 'head.fc',
        **kwargs
    }


def _create_wtconvnext(variant, pretrained=False, **kwargs):
    # Ensure strict=False because we have custom heads
    kwargs['pretrained_strict'] = False

    # ==========================================
    # 2. 生成默认配置 (解决警告问题)
    # ==========================================
    default_cfg = _cfg()

    model = build_model_with_cfg(
        WTConvNeXt,
        variant,
        pretrained=False,  # 禁止 timm 自动下载
        pretrained_cfg=default_cfg,  # <--- 【关键】传入配置信息
        pretrained_filter_fn=checkpoint_filter_fn,
        feature_cfg=dict(out_indices=(0, 1, 2, 3), flatten_sequential=False),
        **kwargs)

    # ==========================================
    # 3. 手动加载本地权重逻辑
    # ==========================================
    if pretrained:
        # 检查是否定义了路径
        if variant not in wtconvnext_pretrained:
            print(f"Warning: No pretrained path defined for {variant} in 'wtconvnext_pretrained'. Skipping loading.")
        else:
            weight_path = wtconvnext_pretrained[variant]
            print(f"Loading pretrained weight {variant} from: {weight_path}")
            try:
                # 1. 加载文件
                checkpoint = torch.load(weight_path, map_location='cpu')
                if 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint

                # 2. 关键：使用本文件已有的过滤器函数处理键名 (Remap keys)
                state_dict = checkpoint_filter_fn(state_dict, model)

                # 3. 加载权重 (strict=False 忽略头部差异)
                msg = model.load_state_dict(state_dict, strict=False)
                # print(f"Missing keys: {msg.missing_keys}") # 调试用
                print("Pretrained weights loaded successfully (ignoring custom head).")

            except FileNotFoundError:
                print(f"ERROR: Weight file not found at {weight_path}. Model initialized randomly.")
            except Exception as e:
                print(f"ERROR loading weights: {e}")

    return model


@register_model
def wtconvnext_tiny(pretrained=True, **kwargs) -> WTConvNeXt:
    model_args = dict(depths=(3, 3, 9, 3), dims=(96, 192, 384, 768))
    model = _create_wtconvnext('wtconvnext_tiny', pretrained=pretrained, **dict(model_args, **kwargs))
    return model


@register_model
def wtconvnext_small(pretrained=False, **kwargs) -> WTConvNeXt:
    model_args = dict(depths=[3, 3, 27, 3], dims=[96, 192, 384, 768])
    model = _create_wtconvnext('wtconvnext_small', pretrained=pretrained, **dict(model_args, **kwargs))
    return model


@register_model
def wtconvnext_base(pretrained=False, **kwargs) -> WTConvNeXt:
    model_args = dict(depths=[3, 3, 27, 3], dims=[128, 256, 512, 1024])
    model = _create_wtconvnext('wtconvnext_base', pretrained=pretrained, **dict(model_args, **kwargs))
    return model