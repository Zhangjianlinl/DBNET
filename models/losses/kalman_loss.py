# -*- coding: utf-8 -*-
# Kalman Filter Loss for DBNet

import torch
import torch.nn as nn
import torch.nn.functional as F


class KalmanFilterLoss(nn.Module):
    """
    边缘感知卡尔曼滤波的辅助损失函数
    
    主要目标：
    1. 平滑性约束：滤波后的图应该比原图更平滑（在非边缘区域）
    2. 保真度约束：不能过度偏离原始观测
    3. 边缘保持约束：在边缘区域保持锐度
    4. 一致性约束：prob和thresh应该保持合理关系
    """
    def __init__(self, lambda_smooth=0.3, lambda_fidelity=0.5, lambda_edge=0.4, lambda_consistency=0.2):
        super().__init__()
        self.lambda_smooth = lambda_smooth
        self.lambda_fidelity = lambda_fidelity
        self.lambda_edge = lambda_edge  # 新增：边缘保持权重
        self.lambda_consistency = lambda_consistency
        
    def smoothness_loss(self, x, edge_map):
        """
        平滑性损失：鼓励空间平滑（在非边缘区域）
        使用总变差(Total Variation)，但在边缘处权重降低
        """
        # 水平方向梯度
        diff_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        # 垂直方向梯度
        diff_v = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        
        # 在非边缘区域鼓励平滑
        edge_h = edge_map[:, :, 1:, :]
        edge_v = edge_map[:, :, :, 1:]
        
        # 边缘处权重降低，非边缘处权重高
        weight_h = 1 - edge_h
        weight_v = 1 - edge_v
        
        loss = (diff_h * weight_h).mean() + (diff_v * weight_v).mean()
        return loss
    
    def edge_preservation_loss(self, x_filtered, x_original, edge_map):
        """
        边缘保持损失：在边缘区域，滤波后应该接近原图
        """
        # 在边缘区域，滤波后的值应该接近原始值
        edge_diff = torch.abs(x_filtered - x_original) * edge_map
        return edge_diff.mean()
    
    def fidelity_loss(self, x_filtered, x_original):
        """
        保真度损失：不能过度偏离原始观测
        """
        return F.mse_loss(x_filtered, x_original)
    
    def consistency_loss(self, prob_map, thresh_map):
        """
        一致性损失：在文本区域，prob应该高于thresh
        """
        # 在高概率区域(prob > 0.5)，prob应该明显高于thresh
        text_mask = (prob_map > 0.5).float()
        diff = prob_map - thresh_map
        
        # 在文本区域，鼓励 prob > thresh
        consistency = torch.relu(0.2 - diff) * text_mask
        
        return consistency.mean()
    
    def forward(self, prob_filtered, thresh_filtered, prob_original, thresh_original, aux_outputs=None):
        """
        Args:
            prob_filtered: 滤波后的概率图
            thresh_filtered: 滤波后的阈值图
            prob_original: 原始概率图
            thresh_original: 原始阈值图
            aux_outputs: 辅助输出（包含边缘图）
        Returns:
            loss: 总损失
            loss_dict: 各项损失的字典
        """
        # 获取边缘图
        prob_edge_map = aux_outputs.get('prob_edge_map', torch.zeros_like(prob_filtered)) if aux_outputs else torch.zeros_like(prob_filtered)
        thresh_edge_map = aux_outputs.get('thresh_edge_map', torch.zeros_like(thresh_filtered)) if aux_outputs else torch.zeros_like(thresh_filtered)
        
        # 1. 平滑性损失（在非边缘区域）
        smooth_loss_prob = self.smoothness_loss(prob_filtered, prob_edge_map)
        smooth_loss_thresh = self.smoothness_loss(thresh_filtered, thresh_edge_map)
        smooth_loss = (smooth_loss_prob + smooth_loss_thresh) / 2
        
        # 2. 保真度损失
        fidelity_loss_prob = self.fidelity_loss(prob_filtered, prob_original)
        fidelity_loss_thresh = self.fidelity_loss(thresh_filtered, thresh_original)
        fidelity_loss = (fidelity_loss_prob + fidelity_loss_thresh) / 2
        
        # 3. 边缘保持损失（新增）
        edge_loss_prob = self.edge_preservation_loss(prob_filtered, prob_original, prob_edge_map)
        edge_loss_thresh = self.edge_preservation_loss(thresh_filtered, thresh_original, thresh_edge_map)
        edge_loss = (edge_loss_prob + edge_loss_thresh) / 2
        
        # 4. 一致性损失
        consistency_loss = self.consistency_loss(prob_filtered, thresh_filtered)
        
        # 总损失
        total_loss = (self.lambda_smooth * smooth_loss + 
                     self.lambda_fidelity * fidelity_loss + 
                     self.lambda_edge * edge_loss +
                     self.lambda_consistency * consistency_loss)
        
        loss_dict = {
            'kalman_loss': total_loss,
            'kalman_smooth': smooth_loss,
            'kalman_fidelity': fidelity_loss,
            'kalman_edge': edge_loss,  # 新增
            'kalman_consistency': consistency_loss
        }
        
        return total_loss, loss_dict


# 为了兼容性，保留旧的类名
IntegratedKalmanLoss = KalmanFilterLoss


if __name__ == '__main__':
    # 测试
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    prob_filtered = torch.rand(2, 1, 256, 256).to(device)
    thresh_filtered = torch.rand(2, 1, 256, 256).to(device)
    prob_original = torch.rand(2, 1, 256, 256).to(device)
    thresh_original = torch.rand(2, 1, 256, 256).to(device)
    
    criterion = KalmanFilterLoss().to(device)
    loss, loss_dict = criterion(prob_filtered, thresh_filtered, prob_original, thresh_original)
    
    print("Kalman Loss Test:")
    print(f"Total loss: {loss.item():.4f}")
    for key, value in loss_dict.items():
        print(f"  {key}: {value.item():.4f}")
