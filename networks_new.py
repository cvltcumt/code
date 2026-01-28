"""
Author: Xing Xiaohan
Modified: Assistant (Adapted for WSI + CT Dual-Image Fusion)
pathomic fusion model that can simultaneously train the two modalities (WSI + CT).
"""
# Base / Native
import csv
from collections import Counter
import copy
import json
import functools
import gc
import logging
import math
import os
import pdb
import pickle
import random
import sys
import time

# Numerical / Array
import numpy as np

# Torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from keras.src.backend.common.dtypes import INT_TYPES
from torch import Tensor, bilinear
from torch.autograd import Variable
from torch.nn import init, Parameter
from torch.utils.data import DataLoader
from caff_module import CAFFModule
try:
    from torch.hub import load_state_dict_from_url
except ImportError:
    from torch.utils.model_zoo import load_url as load_state_dict_from_url
import torch.optim.lr_scheduler as lr_scheduler


# Env
from fusion import *
from options import parse_args
from utils import *
from resnets import ResNet18, ResNet50
from wtconvnext.wtconvnext import wtconvnext_tiny
from wtconvnext.mswtconvnext import mswtconvnext_tiny
################
# Network Utils
################
def define_net(opt, k, path_only=False, ct_only=False):
    net = None
    act = define_act_layer(act_type=opt.act_type)
    # init_max = True if opt.init_type == "max" else False # CT用ResNet，通常不需要 MaxNet 的初始化逻辑

    # [修改 1] 模式判断逻辑更新：path, ct, fusion
    if opt.mode == "path" or opt.mode == "wsi":
        # 病理单模态
        # net = get_resnet(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim)
        net = get_convnext(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim)
    elif opt.mode == "ct" or opt.mode == "omic":
        # CT单模态 (现在也是图像，使用 ResNet)
        # 注意：这里复用 get_resnet，传入 ct_dim 作为特征维度
        net = get_resnet(path_dim=opt.ct_dim, act=act, label_dim=opt.label_dim)

    elif opt.mode == "fusion" or opt.mode == "pathomic": # 兼容旧名称
        if not path_only and not ct_only:
            if opt.fusion_type == "mmdynamics":
                net = CTPathNet_dynamics(opt=opt, act=act, k=k)
            else:
                # [修改 2] 使用新的 CTPathNet
                net = CTPathNet(opt=opt, act=act, k=k)

        if path_only:
            # net = get_resnet(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim)
            net = get_convnext(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim)
        if ct_only:
            # CT Only 也是 ResNet
            # net = get_resnet(path_dim=opt.ct_dim, act=act, label_dim=opt.label_dim)
            net = get_convnext(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim)
    else:
        raise NotImplementedError('model mode [%s] is not implemented' % opt.mode)

    return init_net(net, opt.init_type, opt.init_gain, opt.gpu_ids)


def define_optimizer(opt, model):
    optimizer = None
    if opt.optimizer_type == 'adabound':
        optimizer = adabound.AdaBound(model.parameters(), lr=opt.lr, final_lr=opt.final_lr)
    elif opt.optimizer_type == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, betas=(opt.beta1, opt.beta2), weight_decay=opt.weight_decay)
    elif opt.optimizer_type == 'adagrad':
        optimizer = torch.optim.Adagrad(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay, initial_accumulator_value=0.1)
    else:
        raise NotImplementedError('initialization method [%s] is not implemented' % opt.optimizer)
    return optimizer


def define_reg(opt, model):
    loss_reg = None

    if opt.reg_type == 'none':
        loss_reg = 0
    elif opt.reg_type == 'path' or opt.reg_type == 'wsi':
        loss_reg = regularize_path_weights(model=model)
    elif opt.reg_type == 'mm':
        loss_reg = regularize_MM_weights(model=model)
    elif opt.reg_type == 'all':
        loss_reg = regularize_weights(model=model)
    elif opt.reg_type == 'ct': # [修改 3] omic -> ct
        # 注意：这里需要确保 regularize_MM_ct 存在，或者复用 regularize_path_weights (因为都是CNN)
        # 假设 regularize_path_weights 是通用的 CNN 正则化
        loss_reg = regularize_path_weights(model=model)
    else:
        # 默认回退
        loss_reg = 0
        # raise NotImplementedError('reg method [%s] is not implemented' % opt.reg_type)
    return loss_reg


def define_scheduler(opt, optimizer):
    if opt.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + opt.epoch_count - opt.niter) / float(opt.niter_decay + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif opt.lr_policy == 'exp':
        scheduler = lr_scheduler.ExponentialLR(optimizer, 0.1, last_epoch=-1)
    elif opt.lr_policy == 'step':
       scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
    elif opt.lr_policy == 'plateau':
       scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.2, threshold=0.01, patience=5)
    elif opt.lr_policy == 'cosine':
       total_epochs = opt.niter + opt.niter_decay
       scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=0)
    elif opt.lr_policy == 'onecycle':
       scheduler = lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, epochs=opt.niter+opt.niter_decay, steps_per_epoch=200)
    else:
       return NotImplementedError('learning rate policy [%s] is not implemented', opt.lr_policy)
    return scheduler


def define_act_layer(act_type='Tanh'):
    if act_type == 'Tanh':
        act_layer = nn.Tanh()
    elif act_type == 'ReLU':
        act_layer = nn.ReLU()
    elif act_type == 'Sigmoid':
        act_layer = nn.Sigmoid()
    elif act_type == 'LSM':
        act_layer = nn.LogSoftmax(dim=1)
    elif act_type == "none":
        act_layer = None
    else:
        raise NotImplementedError('activation layer [%s] is not found' % act_type)
    return act_layer


def define_bifusion(fusion_type, skip=1, use_bilinear=1, gate1=1, gate2=1, dim1=32, dim2=32, scale_dim1=1, scale_dim2=1, mmhid=32, dropout_rate=0.25):
    fusion = None
    if fusion_type == 'pofusion':
        fusion = BilinearFusion(skip=skip, use_bilinear=use_bilinear, gate1=gate1, gate2=gate2, dim1=dim1, dim2=dim2, scale_dim1=scale_dim1, scale_dim2=scale_dim2, mmhid=mmhid, dropout_rate=dropout_rate)
    else:
        raise NotImplementedError('fusion type [%s] is not found' % fusion_type)
    return fusion

# ... (LMF 和 HFB 代码保持不变，如果需要适配 CT 维度需自行检查 opt.omic_dim -> opt.ct_dim) ...

############
# [移除] Omic Model (MaxNet)
# CT 是图像数据，不再需要 MLP 网络
############
# class MaxNet(nn.Module): ...


############
# CNN Model (Shared for Path and CT)
############
def get_convnext(path_dim=32, act=None, label_dim=1, **kwargs):
    # 这里假设 ResNet18 的实现是通用的，path_dim 控制输出特征维度
    return wtconvnext_tiny(path_dim=path_dim, act=act, num_classes=label_dim, **kwargs)

def get_resnet(path_dim=32, act=None, label_dim=1, **kwargs):
    # 这里假设 ResNet18 的实现是通用的，path_dim 控制输出特征维度
    return ResNet18(path_dim=path_dim, act=act, num_classes=label_dim, **kwargs)


##############################################################################
# Path + CT Fusion Model
##############################################################################

# class CTPathNet(nn.Module):
#     def __init__(self, opt, act, k):
#         super(CTPathNet, self).__init__()
#
#         # [修改 4] Path 分支 (WSI)
#         # self.path_net = get_resnet(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim, return_grad=opt.return_grad)
#         self.path_net = get_resnet(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim, return_grad=opt.return_grad)
#         # [修改 5] CT 分支 (现在使用 ResNet 处理图像)
#         # 注意：opt.ct_dim 来自 options.py 修改后的参数
#         self.ct_net = get_resnet(path_dim=opt.ct_dim, act=act, label_dim=opt.label_dim, return_grad=opt.return_grad)
#
#         self.bilinear_dim = 20
#         self.task = opt.task
#
#         # [修改 6] Fusion 定义：dim2 改为 ct_dim，gate2 改为 ct_gate
#         self.fusion = define_bifusion(fusion_type=opt.fusion_type, skip=opt.skip,
#                             use_bilinear=opt.use_bilinear, gate1=opt.path_gate,
#                             gate2=opt.ct_gate, dim1=opt.path_dim, dim2=opt.ct_dim,
#                             scale_dim1=opt.path_scale, scale_dim2=opt.ct_scale,
#                             mmhid=opt.mmhid, dropout_rate=opt.dropout_rate)
#
#         self.classifier = nn.Sequential(nn.Linear(opt.mmhid, opt.label_dim))
#
#         self.act = act
#         self.return_grad = opt.return_grad
#         self.cut_fuse_grad = opt.cut_fuse_grad
#         self.fusion_type = opt.fusion_type
#
#         self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
#         self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)
#
#     def forward(self, **kwargs):
#         # [修改 7] Forward 逻辑
#         # Path 分支输入：x_path
#         path_vec_f3, path_vec, hazard_path, pred_path, path_grads = self.path_net(x_path=kwargs['x_path'])
#
#         # Resnet返回 5 个值：
#         # feat_f3: Layer3 的特征
#         # features: Layer4 经过 fc_new1 后的特征 (用于融合)
#         # hazard: Logits (用于计算 Loss)
#         # pred: 最终预测结果
#         # path_grads: 梯度 (此处为 None)
#
#         # CT 分支输入：x_ct (现在是图像，调用 ResNet)
#         # 注意：这里我们调用 ct_net，并传入 x_path=kwargs['x_ct']，因为 ResNet18 内部参数名可能是 x_path
#         # 或者为了更稳健，ResNet18 的 forward 最好只接收一个位置参数 x
#         # 假设 resnets.py 里的 ResNet18 forward(self, x_path)
#         ct_vec_f3, ct_vec, hazard_ct, pred_ct, ct_grads = self.ct_net(x_path=kwargs['x_ct'])
#
#         # print("path feature:", torch.mean(path_vec), torch.max(path_vec))
#         # print("ct feature:", torch.mean(ct_vec), torch.max(ct_vec))
#
#         # Fusion 逻辑 (omic_vec -> ct_vec)
#         if self.cut_fuse_grad:
#             if self.fusion_type == "concat":
#                 features = torch.cat((path_vec.clone().detach(), ct_vec.clone().detach()), 1)
#             else:
#                 features = self.fusion(path_vec.clone().detach(), ct_vec.clone().detach())
#         else:
#             if self.fusion_type == "concat":
#                 features = torch.cat((path_vec, ct_vec), 1)
#             else:
#                 features = self.fusion(path_vec, ct_vec)
#
#         hazard = self.classifier(features)
#
#         if self.return_grad == "True":
#             fuse_grads = get_grad_embedding(hazard, features).detach().cpu().numpy()
#         else:
#             fuse_grads = None
#
#         if self.act is not None:
#             pred = self.act(hazard)
#             if isinstance(self.act, nn.Sigmoid):
#                 pred = pred * self.output_range + self.output_shift
#
#         ### logits for the three branches.
#         logits = [hazard_path, hazard_ct, hazard]
#
#         # 返回值更新：omic -> ct
#         return features, path_vec, ct_vec, path_vec_f3, logits, pred, pred_path, pred_ct, \
#             fuse_grads, path_grads, ct_grads
#
#
#     def __hasattr__(self, name):
#         if '_parameters' in self.__dict__:
#             _parameters = self.__dict__['_parameters']
#             if name in _parameters: return True
#         if '_buffers' in self.__dict__:
#             _buffers = self.__dict__['_buffers']
#             if name in _buffers: return True
#         if '_modules' in self.__dict__:
#             modules = self.__dict__['_modules']
#             if name in modules: return True
#         return False
# ______________________________________________________________________
#  CTPATHNET + CAFF
# ______________________________________________________________________
# ==========================================
# 1. 定义 SelfGating 模块 (新加入的部分)
# ==========================================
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


class SEBlock(nn.Module):
    def __init__(self, input_channels, reduction=16):
        """
        Squeeze-and-Excitation Block (适配 1D 向量输入)
        Args:
            input_channels: 输入通道数 (例如 512)
            reduction: 降维比例，SE 论文默认推荐 16
        """
        super(SEBlock, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_channels, input_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(input_channels // reduction, input_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [Batch, Channel]
        # 1. Excitation: 计算通道注意力权重 (Scale)
        scale = self.fc(x)

        # 2. Scale: 将权重作用回原始特征
        return x * scale
class SelfGating(nn.Module):
    def __init__(self, dim, reduction=2):
        super(SelfGating, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // reduction),
            nn.ReLU(),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: [Batch, Dim]
        # 计算门控系数 (0~1之间)
        gate = self.fc(x)
        # 对原始特征进行加权筛选
        return x * gate


class CTPathNet(nn.Module):
    def __init__(self, opt, act, k):
        super(CTPathNet, self).__init__()

        # --- 配置参数 ---
        # 如果使用 ResNet18/34，Layer4 输出通道为 512
        # 如果使用 ResNet50，请改为 2048
        resnet_out_channels = 512

        # --- 1. 特征提取器 ---
        self.path_net = get_resnet(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim, return_grad=opt.return_grad)
        self.ct_net = get_resnet(path_dim=opt.ct_dim, act=act, label_dim=opt.label_dim, return_grad=opt.return_grad)

        # --- 2. CAFF 空间融合模块 ---
        self.caff_fusion = CAFFModule(in_channels=resnet_out_channels, correlation_dim=64)

        # --- 3. Self-Gating 特征筛选模块 (替代原来的 BilinearFusion) ---
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.feature_gating = SelfGating(dim=resnet_out_channels, reduction=2)

        self.feature_gating = CBAMLayer(resnet_out_channels)
        # --- 4. 分类器 ---
        # 输入维度是经过 Gating 后的特征维度 (512)
        self.classifier = nn.Sequential(
            nn.Linear(resnet_out_channels, opt.mmhid),  # 512 -> mmhid
            nn.BatchNorm1d(opt.mmhid),
            nn.ReLU(),
            nn.Dropout(opt.dropout_rate),
            nn.Linear(opt.mmhid, opt.label_dim)  # mmhid -> label_dim
        )

        # --- 5. 其他辅助参数 ---
        self.act = act
        self.return_grad = opt.return_grad
        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, **kwargs):
        # -----------------------------------------------------------
        # Step 1: 提取特征 (需要 ResNet 修改为返回特征图)
        # -----------------------------------------------------------
        # fmap_path, fmap_ct 形状应为 [B, 512, H, W]
        fmap_path, path_vec_f3, path_vec, hazard_path, pred_path, path_grads = self.path_net(x_path=kwargs['x_path'])
        fmap_ct, ct_vec_f3, ct_vec, hazard_ct, pred_ct, ct_grads = self.ct_net(x_path=kwargs['x_ct'])

        # -----------------------------------------------------------
        # Step 2: 空间尺寸对齐 (以 Path 为基准)
        # -----------------------------------------------------------
        if fmap_path.shape[2:] != fmap_ct.shape[2:]:
            fmap_ct = F.interpolate(fmap_ct, size=fmap_path.shape[2:],
                                    mode='bilinear', align_corners=False)

        # -----------------------------------------------------------
        # Step 3: CAFF 融合
        # -----------------------------------------------------------
        # 输出: [B, 512, H, W]
        fused_fmap = self.caff_fusion(fmap_path, fmap_ct)

        # -----------------------------------------------------------
        # Step 4: 全局池化 + Self-Gating 筛选
        # -----------------------------------------------------------
        # 4.1 池化: [B, 512, H, W] -> [B, 512]
        # features = self.avgpool(fused_fmap).flatten(1)

        # 4.2 筛选: 自适应调整特征权重 (核心修改点)
        features = self.feature_gating(fused_fmap)
        features = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
        # -----------------------------------------------------------
        # Step 5: 分类与输出
        # -----------------------------------------------------------
        hazard = self.classifier(features)

        # 后处理逻辑
        pred = None
        if self.act is not None:
            pred = self.act(hazard)
            if isinstance(self.act, nn.Sigmoid):
                pred = pred * self.output_range + self.output_shift

        # 辅助 Loss 的 Logits
        logits = [hazard_path, hazard_ct, hazard]

        fuse_grads = None  # 暂不计算融合层梯度

        return features, path_vec, ct_vec, path_vec_f3, logits, pred, pred_path, pred_ct, \
            fuse_grads, path_grads, ct_grads


    def __hasattr__(self, name):
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters: return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers: return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules: return True
        return False

class CTPathNet_dynamics(nn.Module):
    def __init__(self, opt, act, k):
        super(CTPathNet_dynamics, self).__init__()
        # [修改 8] 动态融合网络也适配 CT
        self.path_net = get_resnet(path_dim=opt.path_dim, act=act, label_dim=opt.label_dim, return_grad=opt.return_grad)

        # CT 分支使用 ResNet
        self.ct_net = get_resnet(path_dim=opt.ct_dim, act=act, label_dim=opt.label_dim, return_grad=opt.return_grad)

        dim_list = [opt.path_dim, opt.ct_dim]
        self.fusion = MMDynamic(dim_list, hidden_dim=[opt.mmhid], num_class=opt.label_dim, dropout=0.5)

        self.act = act
        self.return_grad = opt.return_grad
        self.cut_fuse_grad = opt.cut_fuse_grad

        self.output_range = Parameter(torch.FloatTensor([6]), requires_grad=False)
        self.output_shift = Parameter(torch.FloatTensor([-3]), requires_grad=False)

    def forward(self, labels, infer, **kwargs):
        path_vec_f3, path_vec, hazard_path, pred_path, path_grads = self.path_net(x_path=kwargs['x_path'])

        # CT Forward
        ct_vec_f3, ct_vec, hazard_ct, pred_ct, ct_grads = self.ct_net(x_path=kwargs['x_ct'])

        features_list = [path_vec, ct_vec]
        if infer:
            MMlogit = self.fusion.infer(features_list)
            return MMlogit
        else:
            MMLoss, MMlogit, TCPLogit = self.fusion(features_list, labels)
            return MMLoss, MMlogit, TCPLogit

    def __hasattr__(self, name):
        # ... (保持原样)
        if '_parameters' in self.__dict__:
            _parameters = self.__dict__['_parameters']
            if name in _parameters: return True
        if '_buffers' in self.__dict__:
            _buffers = self.__dict__['_buffers']
            if name in _buffers: return True
        if '_modules' in self.__dict__:
            modules = self.__dict__['_modules']
            if name in modules: return True
        return False


