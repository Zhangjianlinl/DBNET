# -*- coding: utf-8 -*-
# Simple test script for Kalman Filter modules (standalone)

import torch
import torch.nn as nn
import sys
import os

# Add path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models', 'head'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models', 'losses'))

# Import modules directly
from KalmanFilter import IntegratedKalmanFilterModule
from kalman_loss import IntegratedKalmanLoss

def test_integrated_module():
    """Test the integrated Kalman filter module"""
    print("="*60)
    print("Testing Integrated Kalman Filter Module")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}\n")
    
    # Test parameters
    B, H, W = 2, 256, 256
    
    # Create test inputs
    print("Creating test inputs...")
    prob_map = torch.rand(B, 1, H, W).to(device)
    thresh_map = torch.rand(B, 1, H, W).to(device)
    print(f"  prob_map shape: {prob_map.shape}")
    print(f"  thresh_map shape: {thresh_map.shape}")
    
    # Initialize module
    print("\nInitializing Integrated Kalman Filter Module...")
    try:
        kalman_module = IntegratedKalmanFilterModule(enable_all_modules=True).to(device)
        print("  ✓ Module initialized successfully")
    except Exception as e:
        print(f"  ✗ Failed to initialize: {e}")
        return False
    
    # Count parameters
    total_params = sum(p.numel() for p in kalman_module.parameters())
    trainable_params = sum(p.numel() for p in kalman_module.parameters() if p.requires_grad)
    print(f"\n  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Forward pass
    print("\nTesting forward pass...")
    try:
        kalman_module.train()
        prob_filtered, thresh_filtered, aux_outputs = kalman_module(prob_map, thresh_map)
        print(f"  ✓ Forward pass successful")
        print(f"  Output prob_filtered shape: {prob_filtered.shape}")
        print(f"  Output thresh_filtered shape: {thresh_filtered.shape}")
        print(f"  Auxiliary outputs: {list(aux_outputs.keys())}")
    except Exception as e:
        print(f"  ✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test loss function
    print("\nTesting Integrated Kalman Loss...")
    try:
        loss_fn = IntegratedKalmanLoss().to(device)
        
        prob_original = torch.rand(B, 1, H, W).to(device)
        thresh_original = torch.rand(B, 1, H, W).to(device)
        prob_gt = torch.rand(B, 1, H, W).to(device)
        thresh_gt = torch.rand(B, 1, H, W).to(device)
        gt_mask = (torch.rand(B, 1, H, W) > 0.5).float().to(device)
        
        total_loss, loss_dict = loss_fn(
            prob_filtered, thresh_filtered,
            prob_original, thresh_original,
            prob_gt, thresh_gt, gt_mask,
            aux_outputs
        )
        
        print(f"  ✓ Loss computation successful")
        print(f"  Total Kalman loss: {total_loss.item():.4f}")
        for key, value in loss_dict.items():
            print(f"    {key}: {value.item():.4f}")
    except Exception as e:
        print(f"  ✗ Loss computation failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test backward pass
    print("\nTesting backward pass...")
    try:
        total_loss.backward()
        print(f"  ✓ Backward pass successful")
    except Exception as e:
        print(f"  ✗ Backward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test inference mode
    print("\nTesting inference mode...")
    try:
        kalman_module.eval()
        with torch.no_grad():
            prob_filtered_eval, thresh_filtered_eval, aux_outputs_eval = kalman_module(prob_map, thresh_map)
        print(f"  ✓ Inference mode successful")
        print(f"  Output shapes: {prob_filtered_eval.shape}, {thresh_filtered_eval.shape}")
    except Exception as e:
        print(f"  ✗ Inference mode failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "="*60)
    print("🎉 All tests passed! Module is ready to use.")
    print("="*60)
    
    return True


if __name__ == '__main__':
    success = test_integrated_module()
    sys.exit(0 if success else 1)
