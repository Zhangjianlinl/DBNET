# -*- coding: utf-8 -*-
# Custom Loss Functions for Kalman Filter Module

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgePreservationLoss(nn.Module):
    """
    L_edge: Preserve edge sharpness after filtering
    ||∇(filtered_map) - ∇(gt_map)||²
    """
    def __init__(self):
        super().__init__()
        
        # Sobel operators for gradient computation
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
        
    def compute_gradient(self, x):
        """Compute gradient magnitude"""
        grad_x = F.conv2d(x, self.sobel_x, padding=1)
        grad_y = F.conv2d(x, self.sobel_y, padding=1)
        gradient = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        return gradient
    
    def forward(self, filtered_map, gt_map, gt_mask):
        """
        Args:
            filtered_map: [B, 1, H, W] - filtered probability map
            gt_map: [B, 1, H, W] - ground truth probability map
            gt_mask: [B, 1, H, W] - text region mask
        """
        # Compute gradients
        grad_filtered = self.compute_gradient(filtered_map)
        grad_gt = self.compute_gradient(gt_map)
        
        # Create edge mask (8-pixel boundary around text)
        kernel = torch.ones(1, 1, 17, 17, device=gt_mask.device) / 289.0
        dilated_mask = F.conv2d(gt_mask, kernel, padding=8)
        edge_mask = (dilated_mask > 0.1).float() * (dilated_mask < 0.9).float()
        
        # Compute loss only at edges
        loss = ((grad_filtered - grad_gt) ** 2) * edge_mask
        loss = loss.sum() / (edge_mask.sum() + 1e-8)
        
        return loss


class RecallEnhancementLoss(nn.Module):
    """
    L_recall: Encourage higher probability values in weak text regions
    max(0, threshold - filtered_prob) in GT text regions
    """
    def __init__(self, target_threshold=0.7):
        super().__init__()
        self.target_threshold = target_threshold
        
    def forward(self, filtered_map, original_map, gt_mask):
        """
        Args:
            filtered_map: [B, 1, H, W] - filtered probability map
            original_map: [B, 1, H, W] - original probability map
            gt_mask: [B, 1, H, W] - text region mask
        """
        # Identify weak text regions (original prob < 0.6)
        weak_text_mask = ((original_map < 0.6) & (gt_mask > 0.5)).float()
        
        # Penalize if filtered prob is still below threshold
        loss = F.relu(self.target_threshold - filtered_map) * weak_text_mask
        loss = loss.sum() / (weak_text_mask.sum() + 1e-8)
        
        return loss


class ConsistencyLoss(nn.Module):
    """
    L_consist: Cross-map consistency between probability and threshold
    ||(P' - P_gt) + (T' - T_gt)||²
    """
    def __init__(self):
        super().__init__()
        
    def forward(self, prob_filtered, prob_gt, thresh_filtered, thresh_gt):
        """
        Args:
            prob_filtered: [B, 1, H, W]
            prob_gt: [B, 1, H, W]
            thresh_filtered: [B, 1, H, W]
            thresh_gt: [B, 1, H, W]
        """
        prob_error = prob_filtered - prob_gt
        thresh_error = thresh_filtered - thresh_gt
        
        # Errors should be complementary (opposite signs)
        consistency_error = prob_error + thresh_error
        loss = (consistency_error ** 2).mean()
        
        return loss


class DirectionConsistencyLoss(nn.Module):
    """
    L_direction: Ensure predicted text direction matches GT
    ||predicted_direction - gt_direction||²
    """
    def __init__(self):
        super().__init__()
        
    def forward(self, pred_direction, gt_mask):
        """
        Args:
            pred_direction: [B, 2, H, W] - predicted direction [cos, sin]
            gt_mask: [B, 1, H, W] - text region mask
        
        Note: GT direction is computed from text mask gradient
        """
        # Compute GT direction from mask gradient
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=torch.float32, device=gt_mask.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=torch.float32, device=gt_mask.device).view(1, 1, 3, 3)
        
        grad_x = F.conv2d(gt_mask, sobel_x, padding=1)
        grad_y = F.conv2d(gt_mask, sobel_y, padding=1)
        
        # GT direction (perpendicular to gradient)
        gt_direction = torch.cat([-grad_y, grad_x], dim=1)
        gt_direction = F.normalize(gt_direction, p=2, dim=1)
        
        # Compute loss only in text regions
        direction_error = ((pred_direction - gt_direction) ** 2).sum(dim=1, keepdim=True)
        loss = (direction_error * gt_mask).sum() / (gt_mask.sum() + 1e-8)
        
        return loss


class UncertaintyCalibrationLoss(nn.Module):
    """
    L_uncertainty: Calibrate predicted uncertainty with actual error
    KL(predicted_uncertainty || true_uncertainty)
    """
    def __init__(self):
        super().__init__()
        
    def forward(self, predicted_uncertainty, filtered_map, gt_map):
        """
        Args:
            predicted_uncertainty: [B, 1, H, W]
            filtered_map: [B, 1, H, W]
            gt_map: [B, 1, H, W]
        """
        # Compute true uncertainty as prediction error
        true_error = torch.abs(filtered_map - gt_map)
        true_uncertainty = true_error / (true_error.max() + 1e-8)
        
        # KL divergence
        eps = 1e-8
        pred_u = torch.clamp(predicted_uncertainty, eps, 1 - eps)
        true_u = torch.clamp(true_uncertainty, eps, 1 - eps)
        
        kl_loss = true_u * torch.log(true_u / pred_u) + \
                  (1 - true_u) * torch.log((1 - true_u) / (1 - pred_u))
        
        loss = kl_loss.mean()
        
        return loss


class IntegratedKalmanLoss(nn.Module):
    """
    Integrated loss function for Kalman Filter Module
    
    Total Loss = L_db + λ1·L_edge + λ2·L_recall + λ3·L_consist + 
                 λ4·L_direction + λ5·L_uncertainty
    """
    def __init__(self, 
                 lambda_edge=0.5,
                 lambda_recall=0.8,
                 lambda_consist=0.3,
                 lambda_direction=0.2,
                 lambda_uncertainty=0.1):
        super().__init__()
        
        self.lambda_edge = lambda_edge
        self.lambda_recall = lambda_recall
        self.lambda_consist = lambda_consist
        self.lambda_direction = lambda_direction
        self.lambda_uncertainty = lambda_uncertainty
        
        # Individual loss modules
        self.edge_loss = EdgePreservationLoss()
        self.recall_loss = RecallEnhancementLoss(target_threshold=0.7)
        self.consistency_loss = ConsistencyLoss()
        self.direction_loss = DirectionConsistencyLoss()
        self.uncertainty_loss = UncertaintyCalibrationLoss()
        
    def forward(self, 
                prob_filtered, 
                thresh_filtered, 
                prob_original, 
                thresh_original,
                prob_gt, 
                thresh_gt, 
                gt_mask,
                aux_outputs):
        """
        Args:
            prob_filtered: [B, 1, H, W] - filtered probability map
            thresh_filtered: [B, 1, H, W] - filtered threshold map
            prob_original: [B, 1, H, W] - original probability map
            thresh_original: [B, 1, H, W] - original threshold map
            prob_gt: [B, 1, H, W] - ground truth probability map
            thresh_gt: [B, 1, H, W] - ground truth threshold map
            gt_mask: [B, 1, H, W] - text region mask
            aux_outputs: dict - auxiliary outputs from Kalman module
        
        Returns:
            total_loss: scalar
            loss_dict: dict of individual losses
        """
        loss_dict = {}
        
        # L_edge: Edge preservation
        loss_edge = self.edge_loss(prob_filtered, prob_gt, gt_mask)
        loss_dict['loss_edge'] = loss_edge
        
        # L_recall: Recall enhancement
        loss_recall = self.recall_loss(prob_filtered, prob_original, gt_mask)
        loss_dict['loss_recall'] = loss_recall
        
        # L_consist: Cross-map consistency
        loss_consist = self.consistency_loss(prob_filtered, prob_gt, 
                                            thresh_filtered, thresh_gt)
        loss_dict['loss_consist'] = loss_consist
        
        # L_direction: Direction consistency
        if 'direction' in aux_outputs:
            loss_direction = self.direction_loss(aux_outputs['direction'], gt_mask)
            loss_dict['loss_direction'] = loss_direction
        else:
            loss_direction = torch.tensor(0.0, device=prob_filtered.device)
            loss_dict['loss_direction'] = loss_direction
        
        # L_uncertainty: Uncertainty calibration
        if 'uncertainty' in aux_outputs:
            loss_uncertainty = self.uncertainty_loss(aux_outputs['uncertainty'], 
                                                    prob_filtered, prob_gt)
            loss_dict['loss_uncertainty'] = loss_uncertainty
        else:
            loss_uncertainty = torch.tensor(0.0, device=prob_filtered.device)
            loss_dict['loss_uncertainty'] = loss_uncertainty
        
        # Total Kalman loss (excluding L_db which is computed separately)
        total_kalman_loss = (
            self.lambda_edge * loss_edge +
            self.lambda_recall * loss_recall +
            self.lambda_consist * loss_consist +
            self.lambda_direction * loss_direction +
            self.lambda_uncertainty * loss_uncertainty
        )
        
        loss_dict['total_kalman_loss'] = total_kalman_loss
        
        return total_kalman_loss, loss_dict


if __name__ == '__main__':
    # Test loss functions
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create test data
    B, H, W = 2, 256, 256
    prob_filtered = torch.rand(B, 1, H, W).to(device)
    thresh_filtered = torch.rand(B, 1, H, W).to(device)
    prob_original = torch.rand(B, 1, H, W).to(device)
    thresh_original = torch.rand(B, 1, H, W).to(device)
    prob_gt = torch.rand(B, 1, H, W).to(device)
    thresh_gt = torch.rand(B, 1, H, W).to(device)
    gt_mask = (torch.rand(B, 1, H, W) > 0.5).float().to(device)
    
    aux_outputs = {
        'direction': torch.randn(B, 2, H, W).to(device),
        'uncertainty': torch.rand(B, 1, H, W).to(device)
    }
    
    # Test integrated loss
    loss_fn = IntegratedKalmanLoss().to(device)
    total_loss, loss_dict = loss_fn(
        prob_filtered, thresh_filtered,
        prob_original, thresh_original,
        prob_gt, thresh_gt, gt_mask,
        aux_outputs
    )
    
    print("Loss function test:")
    print(f"Total Kalman loss: {total_loss.item():.4f}")
    for key, value in loss_dict.items():
        print(f"  {key}: {value.item():.4f}")
    
    print("\nLoss function test completed successfully!")
