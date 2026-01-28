import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp  # 显存优化关键依赖
import pywt
from functools import partial
from itertools import chain
import re
import math


# -----------------------------------------------------------------------
# 1. 基础组件 (保持完整功能)
# -----------------------------------------------------------------------

class LayerNorm2d(nn.LayerNorm):
    """ LayerNorm for channels_first tensors with 2d spatial dimensions (ie N, C, H, W). """

    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__(normalized_shape, eps=eps)

    def forward(self, x):
        if x.dim() == 4:
            return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(
                0, 3, 1, 2)
        return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob=0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class GRN(nn.Module):
    """Global Response Normalization."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.eps = eps

    def forward(self, x, data_format='channel_last'):
        if data_format == 'channel_first':
            x = x.permute(0, 2, 3, 1)  # N, H, W, C
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + self.eps)
        x = self.gamma * (x * Nx) + self.beta + x
        if data_format == 'channel_first':
            x = x.permute(0, 3, 1, 2)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, bias=True, groups=hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class CBAMLayer(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super(CBAMLayer, self).__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x


class SEModule(nn.Module):
    def __init__(self, dim, red=8):
        super().__init__()
        inner_dim = max(16, dim // red)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, inner_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(inner_dim, dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.proj(x)


# -----------------------------------------------------------------------
# 2. 小波卷积核心组件 (显存优化版)
# -----------------------------------------------------------------------

class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)

    def forward(self, x):
        return torch.mul(self.weight, x)


def _create_wavelet_filter(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)
    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)
    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)
    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)
    return dec_filters, rec_filters


def _wavelet_transform(x, filters):
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=pad)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x


def _inverse_wavelet_transform(x, filters):
    b, c, _, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = x.reshape(b, c * 4, h_half, w_half)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=pad)
    return x


class _WTConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, bias=True, wt_levels=1, wt_type='db1'):
        super(_WTConv2d, self).__init__()
        assert in_channels == out_channels
        self.in_channels = in_channels
        self.wt_levels = wt_levels
        self.stride = stride

        # 1. 创建滤波器并注册为 buffer (不计入梯度，自动随模型移动设备)
        wt_filter, iwt_filter = _create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        self.register_buffer('wt_filter', wt_filter)
        self.register_buffer('iwt_filter', iwt_filter)

        # 【修改点 1】移除 partial 绑定，只保留函数引用（或者直接调用全局函数）
        # self.wt_function = partial(_wavelet_transform, filters=self.wt_filter)  <-- 删掉这行
        # self.iwt_function = partial(_inverse_wavelet_transform, filters=self.iwt_filter) <-- 删掉这行

        self.base_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding='same', groups=in_channels, bias=bias)
        self.base_scale = _ScaleModule([1, in_channels, 1, 1])

        self.wavelet_convs = nn.ModuleList(
            [nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size, padding='same', groups=in_channels * 4,
                       bias=False)
             for _ in range(self.wt_levels)]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1, in_channels * 4, 1, 1], init_scale=0.1) for _ in range(self.wt_levels)]
        )

        if self.stride > 1:
            self.stride_filter = nn.Parameter(torch.ones(in_channels, 1, 1, 1), requires_grad=False)
            # lambda 是延迟绑定的，所以这里是安全的，但为了风格统一，也可以放到 forward 里
            self.do_stride = lambda x_in: F.conv2d(x_in, self.stride_filter, bias=None, stride=self.stride,
                                                   groups=in_channels)
        else:
            self.do_stride = None

    def forward(self, x):
        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []
        curr_x_ll = x

        for i in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)
            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2)
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            # 【修改点 2】直接调用全局函数，并传入当前的 self.wt_filter
            # 此时 self.wt_filter 已经被 .cuda() 移动到了 GPU
            curr_x = _wavelet_transform(curr_x_ll, self.wt_filter)

            curr_x_ll = curr_x[:, :, 0, :, :]

            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4])
            curr_x_tag = self.wavelet_scale[i](self.wavelet_convs[i](curr_x_tag))
            curr_x_tag = curr_x_tag.reshape(shape_x)

            x_ll_in_levels.append(curr_x_tag[:, :, 0, :, :])
            x_h_in_levels.append(curr_x_tag[:, :, 1:4, :, :])

        next_x_ll = 0
        for i in range(self.wt_levels - 1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()
            curr_x_ll = curr_x_ll + next_x_ll
            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)

            # 【修改点 3】同上，直接调用逆变换函数
            next_x_ll = _inverse_wavelet_transform(curr_x, self.iwt_filter)

            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        x = self.base_scale(self.base_conv(x))
        x = x + next_x_ll
        if self.do_stride is not None:
            x = self.do_stride(x)
        return x


# -----------------------------------------------------------------------
# 3. Block 和 主网络 (支持 Checkpoint)
# -----------------------------------------------------------------------

class MSWTConvNeXtBlock(nn.Module):
    def __init__(self, in_channels, dw_conv_cfg=dict(kernel_size=5, stride=1, bias=True, wt_levels=2),
                 act_layer=nn.GELU, mlp_ratio=4., linear_pw_conv=True, drop_path_rate=0.,
                 layer_scale_init_value=1e-6, use_grn=False, with_cp=False):
        super().__init__()
        self.with_cp = with_cp  # 梯度检查点开关

        self.conv0 = nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2, groups=in_channels)
        self.depthwise_conv = _WTConv2d(in_channels, in_channels, **dw_conv_cfg)

        # 多尺度增强部分 (保留原样)
        self.wtconv1 = _WTConv2d(in_channels, in_channels, kernel_size=5, stride=1, bias=True, wt_levels=2)
        self.wtconv2 = _WTConv2d(in_channels, in_channels, kernel_size=5, stride=1, bias=True, wt_levels=1)
        self.wtconv3 = _WTConv2d(in_channels, in_channels, kernel_size=5, stride=1, bias=True, wt_levels=0)
        self.cmix = nn.Conv2d(in_channels, in_channels, 1)

        self.linear_pw_conv = linear_pw_conv
        self.norm = LayerNorm2d(in_channels)
        mid_channels = int(mlp_ratio * in_channels)

        if self.linear_pw_conv:
            pw_conv = nn.Linear
        else:
            pw_conv = partial(nn.Conv2d, kernel_size=1)

        self.pointwise_conv1 = pw_conv(in_channels, mid_channels)
        self.act = act_layer()
        self.pointwise_conv2 = pw_conv(mid_channels, in_channels)
        self.se = SEModule(in_channels)
        self.grn = GRN(mid_channels) if use_grn else None

        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((in_channels)),
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

        self.mlp = Mlp(in_features=in_channels, hidden_features=int(in_channels * mlp_ratio), act_layer=act_layer,
                       drop=0.)
        self.norm2 = LayerNorm2d(in_channels)
        self.layer_scale_2 = nn.Parameter(1e-2 * torch.ones(in_channels), requires_grad=True)
        self.cba = CBAMLayer(in_channels)

    def forward(self, x):
        def _inner_forward(x_in):
            shortcut = x_in
            att = self.conv0(x_in)
            x1 = self.depthwise_conv(att)
            x2 = self.wtconv1(att)
            x3 = self.wtconv2(att)
            x4 = x1 + x2 + x3 + att
            x_att = self.cmix(x4)
            x_out = x_att * shortcut

            if self.linear_pw_conv:
                x_out = x_out.permute(0, 2, 3, 1)
                x_out = self.norm(x_out.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                x_out = self.pointwise_conv1(x_out)
                x_out = self.act(x_out)
                if self.grn is not None: x_out = self.grn(x_out)
                x_out = self.pointwise_conv2(x_out)
                x_out = x_out.permute(0, 3, 1, 2)
            else:
                x_out = self.norm(x_out)
                x_out = self.pointwise_conv1(x_out)
                x_out = self.act(x_out)
                if self.grn is not None: x_out = self.grn(x_out, data_format='channel_first')
                x_out = self.pointwise_conv2(x_out)

            if self.gamma is not None:
                x_out = x_out.mul(self.gamma.view(1, -1, 1, 1))

            x_out = self.se(x_out)
            x_out = shortcut + self.drop_path(x_out)
            x_out = x_out + self.drop_path(self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x_out)))
            x_out = self.cba(x_out)
            return x_out

        # 梯度检查点：用计算换显存
        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x, use_reentrant=False)
        else:
            return _inner_forward(x)


class MSWTConvNeXt(nn.Module):
    """
    MSWTConvNeXt adapted for Multimodal Pathomics Framework.
    """
    arch_settings = {
        'tiny': {'depths': [3, 3, 9, 3], 'channels': [96, 192, 384, 768], 'wt_levels': [5, 4, 3, 3]},
        'small': {'depths': [3, 3, 27, 3], 'channels': [96, 192, 384, 768], 'wt_levels': [5, 4, 3, 2]},
        'base': {'depths': [3, 3, 27, 3], 'channels': [128, 256, 512, 1024], 'wt_levels': [5, 4, 3, 2]},
    }

    def __init__(self,
                 arch='tiny',
                 in_channels=3,
                 num_classes=7,
                 path_dim=32,
                 act=None,
                 stem_patch_size=4,
                 linear_pw_conv=True,
                 use_grn=False,
                 drop_path_rate=0.,
                 layer_scale_init_value=1e-6,
                 out_indices=(0, 1, 2, 3),
                 with_cp=True,  # 默认开启
                 **kwargs):
        super().__init__()

        if isinstance(arch, str):
            arch_cfg = self.arch_settings[arch]
        else:
            arch_cfg = arch

        self.depths = arch_cfg['depths']
        self.channels = arch_cfg['channels']
        self.wt_levels = arch_cfg['wt_levels']

        self.num_stages = len(self.depths)
        self.out_indices = out_indices

        # Downsample Layers
        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(in_channels, self.channels[0], kernel_size=stem_patch_size, stride=stem_patch_size),
            LayerNorm2d(self.channels[0]),
        )
        self.downsample_layers.append(stem)

        for i in range(self.num_stages - 1):
            downsample = nn.Sequential(
                LayerNorm2d(self.channels[i]),
                nn.Conv2d(self.channels[i], self.channels[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample)

        # Stages
        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]
        cur = 0

        for i in range(self.num_stages):
            blocks = []
            for j in range(self.depths[i]):
                blocks.append(MSWTConvNeXtBlock(
                    in_channels=self.channels[i],
                    dw_conv_cfg=dict(kernel_size=5, stride=1, bias=True, wt_levels=self.wt_levels[i]),
                    drop_path_rate=dp_rates[cur + j],
                    linear_pw_conv=linear_pw_conv,
                    layer_scale_init_value=layer_scale_init_value,
                    use_grn=use_grn,
                    with_cp=with_cp
                ))
            self.stages.append(nn.Sequential(*blocks))
            cur += self.depths[i]

        self.norm_pre = LayerNorm2d(self.channels[-1])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc_new1 = nn.Sequential(
            nn.Linear(self.channels[-1], path_dim),
            nn.BatchNorm1d(path_dim),
            nn.ReLU(inplace=True)
        )
        self.fc_new2 = nn.Linear(path_dim, num_classes)

        self.act = act
        self.output_range = nn.Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = nn.Parameter(torch.FloatTensor([-3]), requires_grad=False)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _forward_impl(self, x):
        fmaps_b3 = None
        fmaps_b4 = None

        for i in range(self.num_stages):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            if i == 2: fmaps_b3 = x
            if i == 3: fmaps_b4 = x

        x = self.norm_pre(fmaps_b4)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        features = self.fc_new1(x)
        hazard = self.fc_new2(features)

        feat_f3 = torch.flatten(self.avgpool(fmaps_b3), 1)

        pred = None
        if self.act is not None:
            pred = self.act(hazard)
            if isinstance(self.act, nn.Sigmoid):
                pred = pred * self.output_range + self.output_shift

        return feat_f3, features, hazard, pred, None

    def forward(self, **kwargs):
        x = kwargs['x_path']
        return self._forward_impl(x)


# -----------------------------------------------------------------------
# 4. 加载与构建
# -----------------------------------------------------------------------
mswtconvnext_pretrained = {
    'tiny': r"/home/zxy/桌面/LT/code/CT+WSI_Multimodal_distill_wtconv/pretrained/WTConvNeXt_tiny_5_300e_ema.pth",
}


def checkpoint_filter_fn(state_dict, model):
    """
    智能权重过滤：移除前缀，匹配 Sequential，跳过 head
    """
    out_dict = {}
    model_state_dict = model.state_dict()

    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    elif 'model' in state_dict:
        state_dict = state_dict['model']

    for k, v in state_dict.items():
        new_k = k
        # 1. 前缀处理
        if new_k.startswith('backbone.'): new_k = new_k.replace('backbone.', '')

        # 2. 结构映射
        new_k = re.sub(r'stages\.(\d+)\.blocks\.(\d+)', r'stages.\1.\2', new_k)
        if new_k.startswith('norm.'): new_k = new_k.replace('norm.', 'norm_pre.')
        if 'conv_dw' in new_k: new_k = new_k.replace('conv_dw', 'depthwise_conv')

        # 3. 过滤 Head
        if 'head' in new_k or 'fc' in new_k: continue

        # 4. 匹配
        if new_k in model_state_dict:
            if v.shape == model_state_dict[new_k].shape:
                out_dict[new_k] = v

    return out_dict


def _create_mswtconvnext(variant, pretrained=True, **kwargs):
    # 强制开启 CP 以防爆显存
    pretrained = True
    model = MSWTConvNeXt(arch=variant, with_cp=True, **kwargs)

    if pretrained:
        if variant in mswtconvnext_pretrained:
            weight_path = mswtconvnext_pretrained[variant]
            print(f"Loading pretrained {variant} from: {weight_path}")
            try:
                checkpoint = torch.load(weight_path, map_location='cpu')
                state_dict = checkpoint_filter_fn(checkpoint, model)
                msg = model.load_state_dict(state_dict, strict=False)
                print(f"Weights loaded successfully. (Missing keys expected for custom layers)")
            except Exception as e:
                print(f"[Error] Load failed: {e}")
    return model


def mswtconvnext_tiny(pretrained=False, **kwargs):
    return _create_mswtconvnext('tiny', pretrained=pretrained, **kwargs)