# -*- coding: utf-8 -*-
# Kalman Filter Module for DBNet - Clean Implementation
# 完整的卡尔曼滤波用于文本检测概率图优化

import torch
import torch.nn as nn
import torch.nn.functional as F


class KalmanFilterForImageMap(nn.Module):
    """
    边缘感知的自适应卡尔曼滤波器，用于优化DBNet的概率图和阈值图
    
    卡尔曼滤波的核心思想：
    1. 预测步骤：基于系统模型预测当前状态
    2. 更新步骤：结合观测值修正预测
    
    创新点：边缘感知的自适应增益
    - 在文本边缘：减小增益，保持锐度
    - 在平滑区域：增大增益，降噪效果强
    
    对于图像处理：
    - 状态 x: 滤波后的概率图
    - 观测 z: DBHead输出的原始概率图
    - 过程噪声 Q: 模型不确定性
    - 观测噪声 R: 测量不确定性
    """
    def __init__(self, in_channels=1):
        super().__init__()
        
        # 卡尔曼滤波参数（可学习）
        # 过程噪声协方差 Q - 表示对模型预测的信任度
        self.log_Q = nn.Parameter(torch.tensor(-2.0))  # Q = exp(-2) ≈ 0.135
        
        # 观测噪声协方差 R - 表示对观测值的信任度  
        self.log_R = nn.Parameter(torch.tensor(-1.0))  # R = exp(-1) ≈ 0.368
        
        # 状态转移矩阵 A 的参数（简化为标量，表示时间衰减）
        self.A = nn.Parameter(torch.tensor(0.95))  # 0.95表示保留95%的历史信息
        
        # 边缘感知权重（可学习）
        self.edge_weight = nn.Parameter(torch.tensor(0.8))  # 边缘处减小增益的强度
        
        # Sobel边缘检测算子（固定，不可学习）
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
        
        # 用于预测的轻量级卷积（模拟空间相关性）
        self.spatial_predictor = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, in_channels, 3, padding=1)
        )
        
        # 自适应增益预测器（根据局部特征调整卡尔曼增益）
        self.gain_adapter = nn.Sequential(
            nn.Conv2d(in_channels * 2, 16, 3, padding=1),  # 输入：当前观测 + 预测
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()  # 输出 [0, 1] 的调整因子
        )
        
        # 初始化协方差矩阵 P（每个像素独立）
        self.register_buffer('P', torch.ones(1, 1, 1, 1))
        
    def detect_edges(self, x):
        """
        使用Sobel算子检测边缘
        
        Args:
            x: [B, C, H, W] - 输入图像
        Returns:
            edge_map: [B, C, H, W] - 边缘强度图，范围[0, 1]
        """
        # 对每个通道分别计算梯度
        grad_x = F.conv2d(x, self.sobel_x.repeat(x.size(1), 1, 1, 1), padding=1, groups=x.size(1))
        grad_y = F.conv2d(x, self.sobel_y.repeat(x.size(1), 1, 1, 1), padding=1, groups=x.size(1))
        
        # 计算梯度幅值
        edge_magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        
        # 归一化到[0, 1]，使用sigmoid使边缘更明显
        # 梯度大于0.3的认为是边缘
        edge_map = torch.sigmoid((edge_magnitude - 0.3) * 10)
        
        return edge_map
    
    def predict(self, x_prev):
        """
        预测步骤：x_pred = A * x_prev + 空间平滑
        
        Args:
            x_prev: [B, C, H, W] - 上一时刻的状态估计
        Returns:
            x_pred: [B, C, H, W] - 预测的当前状态
            P_pred: [B, C, H, W] - 预测的协方差
        """
        # 状态预测：结合时间衰减和空间平滑
        x_pred = self.A * x_prev + (1 - self.A) * self.spatial_predictor(x_prev)
        
        # 协方差预测：P_pred = A^2 * P + Q
        Q = torch.exp(self.log_Q)
        P_pred = self.A ** 2 * self.P + Q
        
        return x_pred, P_pred
    
    def update(self, x_pred, P_pred, z):
        """
        更新步骤：结合观测值修正预测（边缘感知）
        
        Args:
            x_pred: [B, C, H, W] - 预测状态
            P_pred: [B, C, H, W] - 预测协方差
            z: [B, C, H, W] - 观测值（DBHead输出）
        Returns:
            x_updated: [B, C, H, W] - 更新后的状态
            P_updated: [B, C, H, W] - 更新后的协方差
            K: [B, C, H, W] - 卡尔曼增益
            edge_map: [B, C, H, W] - 边缘图（用于可视化）
        """
        # 计算基础卡尔曼增益：K = P_pred / (P_pred + R)
        R = torch.exp(self.log_R)
        K_base = P_pred / (P_pred + R + 1e-8)
        
        # 自适应调整增益（根据局部特征）
        gain_input = torch.cat([z, x_pred], dim=1)
        gain_adjustment = self.gain_adapter(gain_input)
        K_adapted = K_base * gain_adjustment
        
        # 边缘感知：在边缘处减小增益，保持锐度
        edge_map = self.detect_edges(z)
        edge_suppression = 1 - torch.clamp(self.edge_weight, 0, 1) * edge_map
        K = K_adapted * edge_suppression
        
        # 状态更新：x = x_pred + K * (z - x_pred)
        innovation = z - x_pred  # 新息（观测与预测的差异）
        x_updated = x_pred + K * innovation
        
        # 协方差更新：P = (1 - K) * P_pred
        P_updated = (1 - K) * P_pred
        
        return x_updated, P_updated, K, edge_map
    
    def forward(self, z, x_prev=None):
        """
        完整的边缘感知卡尔曼滤波流程
        
        Args:
            z: [B, C, H, W] - 观测值（DBHead输出的原始图）
            x_prev: [B, C, H, W] - 上一时刻的状态（首次为None）
        Returns:
            x_filtered: [B, C, H, W] - 滤波后的图
            state: dict - 包含中间状态，用于下一次迭代和可视化
        """
        B, C, H, W = z.size()
        
        # 初始化：如果没有历史状态，使用观测值作为初始状态
        if x_prev is None:
            x_prev = z
            self.P = torch.ones(B, C, H, W, device=z.device) * 0.5
        
        # 确保 P 的尺寸匹配
        if self.P.size() != (B, C, H, W):
            self.P = torch.ones(B, C, H, W, device=z.device) * 0.5
        
        # 预测步骤
        x_pred, P_pred = self.predict(x_prev)
        
        # 更新步骤（边缘感知）
        x_filtered, P_updated, K, edge_map = self.update(x_pred, P_pred, z)
        
        # 更新协方差矩阵（用于下一次迭代）
        self.P = P_updated.detach()
        
        # 返回滤波结果和状态信息
        state = {
            'x_pred': x_pred,
            'x_filtered': x_filtered,
            'kalman_gain': K,
            'innovation': z - x_pred,
            'edge_map': edge_map,  # 新增：边缘图
            'P': P_updated
        }
        
        return x_filtered, state


class IntegratedKalmanFilterModule(nn.Module):
    """
    集成的边缘感知卡尔曼滤波模块，用于DBNet
    同时处理概率图(prob_map)和阈值图(thresh_map)
    
    创新点：
    1. 自适应卡尔曼滤波：根据局部特征调整增益
    2. 边缘感知机制：在文本边缘保持锐度，在平滑区域降噪
    3. 跨图一致性约束：确保prob和thresh的合理配合
    """
    def __init__(self):
        super().__init__()
        
        # 为概率图和阈值图分别创建卡尔曼滤波器
        self.kalman_prob = KalmanFilterForImageMap(in_channels=1)
        self.kalman_thresh = KalmanFilterForImageMap(in_channels=1)
        
        # 跨图一致性约束
        self.consistency_net = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, 3, padding=1),
            nn.Tanh()  # 输出 [-1, 1] 的调整量
        )
        
    def forward(self, prob_map, thresh_map, prev_state=None):
        """
        Args:
            prob_map: [B, 1, H, W] - DBHead输出的概率图
            thresh_map: [B, 1, H, W] - DBHead输出的阈值图
            prev_state: dict - 上一时刻的状态（用于视频或迭代训练）
        Returns:
            prob_filtered: [B, 1, H, W] - 滤波后的概率图
            thresh_filtered: [B, 1, H, W] - 滤波后的阈值图
            aux_outputs: dict - 辅助输出（用于loss计算和可视化）
        """
        # 获取上一时刻的状态
        if prev_state is not None:
            prob_prev = prev_state.get('prob_filtered', None)
            thresh_prev = prev_state.get('thresh_filtered', None)
        else:
            prob_prev = None
            thresh_prev = None
        
        # 对概率图应用卡尔曼滤波
        prob_filtered, prob_state = self.kalman_prob(prob_map, prob_prev)
        
        # 对阈值图应用卡尔曼滤波
        thresh_filtered, thresh_state = self.kalman_thresh(thresh_map, thresh_prev)
        
        # 跨图一致性调整（确保prob和thresh的关系合理）
        # 在文本区域：prob应该高，thresh应该低
        # 在背景区域：prob应该低，thresh应该高
        consistency_input = torch.cat([prob_filtered, thresh_filtered], dim=1)
        consistency_adjustment = self.consistency_net(consistency_input) * 0.05  # 小幅调整
        
        prob_filtered = prob_filtered + consistency_adjustment[:, 0:1, :, :]
        thresh_filtered = thresh_filtered + consistency_adjustment[:, 1:2, :, :]
        
        # 限制在有效范围内
        prob_filtered = torch.clamp(prob_filtered, 0, 1)
        thresh_filtered = torch.clamp(thresh_filtered, 0, 1)
        
        # 收集辅助输出（用于loss计算和分析）
        aux_outputs = {
            'prob_pred': prob_state['x_pred'],
            'prob_filtered': prob_filtered,
            'prob_kalman_gain': prob_state['kalman_gain'],
            'prob_innovation': prob_state['innovation'],
            'prob_edge_map': prob_state['edge_map'],  # 新增：概率图的边缘
            'thresh_pred': thresh_state['x_pred'],
            'thresh_filtered': thresh_filtered,
            'thresh_kalman_gain': thresh_state['kalman_gain'],
            'thresh_innovation': thresh_state['innovation'],
            'thresh_edge_map': thresh_state['edge_map'],  # 新增：阈值图的边缘
            'consistency_adjustment': consistency_adjustment
        }
        
        return prob_filtered, thresh_filtered, aux_outputs


if __name__ == '__main__':
    # 测试代码
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建测试输入
    batch_size = 2
    H, W = 640, 640
    prob_map = torch.rand(batch_size, 1, H, W).to(device)
    thresh_map = torch.rand(batch_size, 1, H, W).to(device)
    
    # 初始化卡尔曼滤波模块
    kalman_module = IntegratedKalmanFilterModule().to(device)
    
    # 前向传播
    print("Testing Kalman Filter Module...")
    prob_filtered, thresh_filtered, aux_outputs = kalman_module(prob_map, thresh_map)
    
    print(f"Input prob_map shape: {prob_map.shape}")
    print(f"Input thresh_map shape: {thresh_map.shape}")
    print(f"Output prob_filtered shape: {prob_filtered.shape}")
    print(f"Output thresh_filtered shape: {thresh_filtered.shape}")
    print(f"Auxiliary outputs: {list(aux_outputs.keys())}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in kalman_module.parameters())
    trainable_params = sum(p.numel() for p in kalman_module.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # 测试显存占用
    if torch.cuda.is_available():
        print(f"\nGPU memory allocated: {torch.cuda.memory_allocated(device) / 1024**2:.2f} MB")
        print(f"GPU memory reserved: {torch.cuda.memory_reserved(device) / 1024**2:.2f} MB")
    
    print("\nKalman Filter test completed successfully!")
