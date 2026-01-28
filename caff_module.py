import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleCrossAttention(nn.Module):
    """
    对应图中 Part (1): Cross-attention with hierarchical operations
    实现了不同卷积核尺寸(1, 5, 7)下的交叉注意力计算
    """
    def __init__(self, in_channels, kernel_sizes=[1, 5, 7]):
        super(MultiScaleCrossAttention, self).__init__()
        self.branches = nn.ModuleList()
        
        for k in kernel_sizes:
            # 动态创建不同kernel size的注意力分支
            self.branches.append(
                CrossAttentionBranch(in_channels, kernel_size=k)
            )
            
    def forward(self, x_vis, x_therm):
        # 收集所有分支的输出
        outputs = []
        for branch in self.branches:
            outputs.append(branch(x_vis, x_therm))
            
        # 对应图中的 "Stack the attention matrices" -> "Cat"
        # 此时 outputs 是一个列表，每个元素形状为 [B, C, H, W]
        # 在通道维度拼接，结果形状 [B, 3*C, H, W]
        return torch.cat(outputs, dim=1)


class CrossAttentionBranch(nn.Module):
    """
    单个核尺寸的交叉注意力分支
    对应公式 (1)
    """
    def __init__(self, in_channels, kernel_size):
        super(CrossAttentionBranch, self).__init__()
        
        # 保持空间尺寸不变的Padding计算
        padding = kernel_size // 2
        
        # 使用卷积生成 Q, K, V
        # Q 来自 Visible, K, V 来自 Thermal
        self.query_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding, bias=False)
        self.key_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding, bias=False)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding, bias=False)
        
        self.scale = in_channels ** -0.5

    def forward(self, x_vis, x_therm):
        B, C, H, W = x_vis.shape
        N = H * W
        
        # Projection & Reshape
        # Q: [B, C, H, W] -> [B, C, N] -> [B, N, C]
        proj_query = self.query_conv(x_vis).view(B, C, N).permute(0, 2, 1)
        
        # K: [B, C, H, W] -> [B, C, N]
        proj_key = self.key_conv(x_therm).view(B, C, N)
        
        # V: [B, C, H, W] -> [B, C, N] -> [B, N, C]
        proj_value = self.value_conv(x_therm).view(B, C, N).permute(0, 2, 1)
        
        # 计算 Attention Map (公式 1)
        # energy: [B, N, N]
        energy = torch.bmm(proj_query, proj_key) * self.scale
        attention = F.softmax(energy, dim=-1)
        
        # 加权求和
        # out: [B, N, C]
        out = torch.bmm(attention, proj_value)
        
        # 还原回特征图形状 [B, C, H, W]
        out = out.permute(0, 2, 1).contiguous().view(B, C, H, W)
        
        return out


class CAFFModule(nn.Module):
    """
    完整的 CAFF 融合模块
    包含 Cross-Attention, Redim Convolution, Stacking 和 Final Fusion
    """
    def __init__(self, in_channels, correlation_dim=64):
        super(CAFFModule, self).__init__()
        
        # 1. 交叉注意力部分 (Kernel sizes: 1, 5, 7)
        self.cross_attn = MultiScaleCrossAttention(in_channels, kernel_sizes=[1, 5, 7])
        
        # 2. Redim convolution (对应图中黄色梯形部分)
        # 输入通道数 = in_channels * 3 (因为有3个分支)
        # 输出通道数 = 64 (根据图中 "2C+64 channels" 推断)
        self.redim_conv = nn.Conv2d(in_channels * 3, correlation_dim, kernel_size=1)
        
        # 3. Final Fusion Convolution (对应公式 3)
        # 输入: Visible(C) + Thermal(C) + Correlations(64)
        # 输出: C
        self.final_conv = nn.Conv2d(in_channels * 2 + correlation_dim, in_channels, kernel_size=1)
        
    def forward(self, x_vis, x_therm):
        """
        参数:
        x_vis: 可见光特征 [B, C, H, W]
        x_therm: 红外特征 [B, C, H, W]
        """
        
        # Step 1: 获取多尺度交叉注意力特征 (Concatenated Attention Matrices)
        # Shape: [B, 3*C, H, W]
        attn_feats = self.cross_attn(x_vis, x_therm)
        
        # Step 2: 降维生成 F_Correlations
        # Shape: [B, 64, H, W]
        f_correlations = self.redim_conv(attn_feats)
        
        # Step 3: Stack (Concatenate) (对应公式 2)
        # 拼接 Visible, Thermal 和 Correlations
        # Shape: [B, C + C + 64, H, W]
        f_stacked = torch.cat([x_vis, x_therm, f_correlations], dim=1)
        
        # Step 4: Final Fusion (对应公式 3)
        # 恢复到原始通道数 C
        # Shape: [B, C, H, W]
        f_fused = self.final_conv(f_stacked)
        
        return f_fused

# ================= 使用示例 =================
if __name__ == "__main__":
    # 假设输入特征通道数为 256，特征图大小为 32x32
    C = 256
    H, W = 32, 32
    batch_size = 2
    
    # 模拟输入数据
    vis_feats = torch.randn(batch_size, C, H, W)
    therm_feats = torch.randn(batch_size, C, H, W)
    
    # 初始化模块
    caff_model = CAFFModule(in_channels=C, correlation_dim=64)
    
    # 前向传播
    fused_output = caff_model(vis_feats, therm_feats)
    
    print(f"Visible Input Shape: {vis_feats.shape}")
    print(f"Thermal Input Shape: {therm_feats.shape}")
    print(f"Fused Output Shape:  {fused_output.shape}") # 应该也是 [2, 256, 32, 32]