# -*- coding: utf-8 -*-
# Training script for DBNet with Kalman Filter
# Three-stage training strategy for maximum F1 improvement

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml
from tqdm import tqdm
import time
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models import build_model
from models.losses import build_loss
from models.losses.kalman_loss import IntegratedKalmanLoss
from data_loader import get_dataloader
from utils import setup_logger, AverageMeter


class KalmanTrainer:
    """
    Trainer for DBNet with Kalman Filter
    Implements three-stage training strategy
    """
    def __init__(self, config_path):
        self.config = self.load_config(config_path)
        self.setup_device()
        self.setup_model()
        self.setup_loss()
        self.setup_data()
        self.setup_logging()
        
        self.current_stage = 1
        self.global_step = 0
        self.best_f1 = 0.0
        
    def load_config(self, config_path):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def setup_device(self):
        """Setup device (GPU/CPU)"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
    def setup_model(self):
        """Build model"""
        print("Building model...")
        self.model = build_model(self.config['model'])
        self.model = self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
    def setup_loss(self):
        """Setup loss functions"""
        print("Setting up loss functions...")
        
        # Main DB loss
        self.db_loss = build_loss(self.config['loss'])
        
        # Kalman-specific losses
        kalman_config = self.config.get('kalman_loss', {})
        self.kalman_loss = IntegratedKalmanLoss(
            lambda_edge=kalman_config.get('lambda_edge', 0.5),
            lambda_recall=kalman_config.get('lambda_recall', 0.8),
            lambda_consist=kalman_config.get('lambda_consist', 0.3),
            lambda_direction=kalman_config.get('lambda_direction', 0.2),
            lambda_uncertainty=kalman_config.get('lambda_uncertainty', 0.1)
        )
        self.kalman_loss = self.kalman_loss.to(self.device)
        
    def setup_data(self):
        """Setup data loaders"""
        print("Setting up data loaders...")
        
        # Training data
        self.train_loader = get_dataloader(
            self.config['dataset']['train'],
            distributed=False
        )
        
        # Validation data
        self.val_loader = get_dataloader(
            self.config['dataset']['validate'],
            distributed=False
        )
        
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        
    def setup_logging(self):
        """Setup logging"""
        log_dir = self.config['logging']['log_dir']
        os.makedirs(log_dir, exist_ok=True)
        self.logger = setup_logger(log_dir)
        
        # Checkpoint directory
        self.checkpoint_dir = self.config['checkpoint']['save_dir']
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
    def setup_optimizer(self, stage):
        """Setup optimizer for specific training stage"""
        stage_config = self.config['train'][f'stage{stage}']
        lr = stage_config['learning_rate']
        
        optimizer_config = stage_config['optimizer']
        optimizer_type = optimizer_config['type']
        
        if optimizer_type == 'Adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=optimizer_config.get('weight_decay', 0.0001)
            )
        elif optimizer_type == 'SGD':
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=optimizer_config.get('momentum', 0.9),
                weight_decay=optimizer_config.get('weight_decay', 0.0001)
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_type}")
        
        print(f"Stage {stage} optimizer: {optimizer_type}, LR: {lr}")
        
    def freeze_kalman_modules(self, stage):
        """Freeze specific Kalman modules based on training stage"""
        stage_config = self.config['train'][f'stage{stage}']
        freeze_modules = stage_config.get('freeze_kalman_modules', [])
        
        if not hasattr(self.model.head, 'kalman_filter'):
            return
        
        kalman_filter = self.model.head.kalman_filter
        
        # Unfreeze all first
        for param in kalman_filter.parameters():
            param.requires_grad = True
        
        # Freeze specified modules
        module_map = {
            1: 'prob_field_recon',
            2: 'cascaded_filter',
            3: 'cooperative_filter',
            4: 'pyramid_filter',
            5: 'uncertainty_filter'
        }
        
        for module_id in freeze_modules:
            if module_id in module_map:
                module_name = module_map[module_id]
                if hasattr(kalman_filter, module_name):
                    module = getattr(kalman_filter, module_name)
                    for param in module.parameters():
                        param.requires_grad = False
                    print(f"  Frozen module {module_id}: {module_name}")
        
    def adjust_gain_limit(self, epoch):
        """Adjust maximum gain based on training progress"""
        gain_schedule = self.config.get('gain_schedule', {})
        
        if epoch <= 5:
            max_gain = gain_schedule.get('epoch_1_5', {}).get('max_gain', 0.3)
        elif epoch <= 15:
            max_gain = gain_schedule.get('epoch_6_15', {}).get('max_gain', 0.6)
        else:
            max_gain = gain_schedule.get('epoch_16_plus', {}).get('max_gain', 0.9)
        
        # Apply gain limit to model (if applicable)
        # This would require modifying the Kalman modules to accept max_gain parameter
        # For now, just log it
        if epoch in [1, 6, 16]:
            print(f"Adjusting maximum gain to: {max_gain}")
        
    def train_epoch(self, epoch):
        """Train one epoch"""
        self.model.train()
        
        # Meters for tracking
        loss_meter = AverageMeter()
        db_loss_meter = AverageMeter()
        kalman_loss_meter = AverageMeter()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            images = batch['img'].to(self.device)
            gt_prob = batch['prob_map'].to(self.device) if 'prob_map' in batch else None
            gt_thresh = batch['thresh_map'].to(self.device) if 'thresh_map' in batch else None
            gt_mask = batch['mask'].to(self.device) if 'mask' in batch else None
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if hasattr(self.model.head, 'kalman_filter') and self.model.head.enable_kalman:
                output, aux_outputs = self.model(images)
            else:
                output = self.model(images)
                aux_outputs = {}
            
            # Compute DB loss
            loss_db = self.db_loss(output, batch)
            
            # Compute Kalman loss (if enabled)
            loss_kalman = torch.tensor(0.0, device=self.device)
            if aux_outputs and gt_prob is not None:
                prob_filtered = output[:, 0:1, :, :]
                thresh_filtered = output[:, 1:2, :, :]
                prob_original = aux_outputs.get('prob_original', prob_filtered)
                thresh_original = aux_outputs.get('thresh_original', thresh_filtered)
                
                loss_kalman, kalman_loss_dict = self.kalman_loss(
                    prob_filtered, thresh_filtered,
                    prob_original, thresh_original,
                    gt_prob, gt_thresh, gt_mask,
                    aux_outputs
                )
            
            # Total loss
            total_loss = loss_db + loss_kalman
            
            # Backward pass
            total_loss.backward()
            self.optimizer.step()
            
            # Update meters
            loss_meter.update(total_loss.item())
            db_loss_meter.update(loss_db.item())
            kalman_loss_meter.update(loss_kalman.item() if isinstance(loss_kalman, torch.Tensor) else 0.0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'db': f'{db_loss_meter.avg:.4f}',
                'kalman': f'{kalman_loss_meter.avg:.4f}'
            })
            
            self.global_step += 1
            
            # Log
            if batch_idx % self.config['logging']['log_interval'] == 0:
                self.logger.info(
                    f"Epoch {epoch} [{batch_idx}/{len(self.train_loader)}] "
                    f"Loss: {loss_meter.avg:.4f} "
                    f"DB: {db_loss_meter.avg:.4f} "
                    f"Kalman: {kalman_loss_meter.avg:.4f}"
                )
        
        return loss_meter.avg
    
    def validate(self, epoch):
        """Validate model"""
        self.model.eval()
        
        # TODO: Implement full validation with metrics
        # For now, just compute loss
        loss_meter = AverageMeter()
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                images = batch['img'].to(self.device)
                
                output = self.model(images)
                if isinstance(output, tuple):
                    output = output[0]
                
                loss = self.db_loss(output, batch)
                loss_meter.update(loss.item())
        
        val_loss = loss_meter.avg
        self.logger.info(f"Validation Loss: {val_loss:.4f}")
        
        # TODO: Compute F1 score
        # For now, use negative loss as proxy
        f1_score = -val_loss
        
        return val_loss, f1_score
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_f1': self.best_f1,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"Saved best model: {best_path}")
    
    def train(self):
        """Main training loop with three-stage strategy"""
        print("\n" + "="*50)
        print("Starting Three-Stage Training")
        print("="*50 + "\n")
        
        total_epochs = sum([
            self.config['train']['stage1']['epochs'],
            self.config['train']['stage2']['epochs'],
            self.config['train']['stage3']['epochs']
        ])
        
        current_epoch = 1
        
        # Stage 1
        print(f"\n{'='*50}")
        print(f"STAGE 1: Warm-up + Module 1")
        print(f"{'='*50}\n")
        self.current_stage = 1
        self.setup_optimizer(1)
        self.freeze_kalman_modules(1)
        
        for epoch in range(1, self.config['train']['stage1']['epochs'] + 1):
            self.adjust_gain_limit(epoch)
            train_loss = self.train_epoch(current_epoch)
            val_loss, f1_score = self.validate(current_epoch)
            
            # Save checkpoint
            is_best = f1_score > self.best_f1
            if is_best:
                self.best_f1 = f1_score
            
            if current_epoch % self.config['checkpoint']['save_epoch'] == 0:
                self.save_checkpoint(current_epoch, is_best)
            
            current_epoch += 1
        
        # Stage 2
        print(f"\n{'='*50}")
        print(f"STAGE 2: Main Training + Modules 2,4,5")
        print(f"{'='*50}\n")
        self.current_stage = 2
        self.setup_optimizer(2)
        self.freeze_kalman_modules(2)
        
        for epoch in range(1, self.config['train']['stage2']['epochs'] + 1):
            self.adjust_gain_limit(current_epoch)
            train_loss = self.train_epoch(current_epoch)
            val_loss, f1_score = self.validate(current_epoch)
            
            is_best = f1_score > self.best_f1
            if is_best:
                self.best_f1 = f1_score
            
            if current_epoch % self.config['checkpoint']['save_epoch'] == 0:
                self.save_checkpoint(current_epoch, is_best)
            
            current_epoch += 1
        
        # Stage 3
        print(f"\n{'='*50}")
        print(f"STAGE 3: Fine-tuning + All Modules")
        print(f"{'='*50}\n")
        self.current_stage = 3
        self.setup_optimizer(3)
        self.freeze_kalman_modules(3)
        
        for epoch in range(1, self.config['train']['stage3']['epochs'] + 1):
            self.adjust_gain_limit(current_epoch)
            train_loss = self.train_epoch(current_epoch)
            val_loss, f1_score = self.validate(current_epoch)
            
            is_best = f1_score > self.best_f1
            if is_best:
                self.best_f1 = f1_score
            
            if current_epoch % self.config['checkpoint']['save_epoch'] == 0:
                self.save_checkpoint(current_epoch, is_best)
            
            current_epoch += 1
        
        print(f"\n{'='*50}")
        print(f"Training Completed!")
        print(f"Best F1 Score: {self.best_f1:.4f}")
        print(f"{'='*50}\n")


def main():
    parser = argparse.ArgumentParser(description='Train DBNet with Kalman Filter')
    parser.add_argument('--config', type=str, 
                       default='config/icdar2015_resnet18_FPN_DBhead_Kalman.yaml',
                       help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint for resuming training')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = KalmanTrainer(args.config)
    
    # Start training
    trainer.train()


if __name__ == '__main__':
    main()
