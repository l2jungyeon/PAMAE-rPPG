import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import math
import sys
sys.path.append('/data/intern_rPPG')

from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from evaluation.post_process import _detrend

from MAE_py.base import *
from MAE_py.dataset_loader import *
from MAE_py.loss import *
from MAE_py.HRBranch import HRBranch
from MAE_py.TransformerEncoderBlock import TransformerEncoderBlock


def create_block_mask(signal, peak_mask_radius=4, peak_selection_ratio=0.75):
    if torch.is_tensor(signal):
        seq_len = len(signal)
    else:
        seq_len = len(np.asarray(signal))

    mask = torch.zeros(seq_len, dtype=torch.bool)
    total_len_to_mask = int(seq_len * peak_selection_ratio)
    if total_len_to_mask == 0:
        return mask
    block_size = 2 * peak_mask_radius + 1
    num_blocks_to_create = math.ceil(total_len_to_mask / block_size)
    random_centers = np.random.randint(0, seq_len, size=num_blocks_to_create)

    for center_idx in random_centers:
        start_idx = max(0, center_idx - peak_mask_radius)
        end_idx = min(seq_len, center_idx + peak_mask_radius + 1)
        mask[start_idx:end_idx] = True
    return mask

class MaskedAutoencoder(nn.Module):
    def __init__(self, seq_len=160, embed_dim=64, num_heads=4, num_transformer_layers=2):
        super().__init__()
        self.seq_len = seq_len
        self.embed_dim = embed_dim

        self.hr_branch = HRBranch(embed_dim)

        self.conv_encoder = nn.Sequential(
            nn.Conv1d(1, embed_dim//4, kernel_size=12, stride=2, padding=5),
            nn.BatchNorm1d(embed_dim//4),
            nn.GELU(),
            
            nn.Conv1d(embed_dim//4, embed_dim//2, kernel_size=12, stride=2, padding=5),
            nn.BatchNorm1d(embed_dim//2),
            nn.GELU(),
            
            nn.Conv1d(embed_dim//2, embed_dim, kernel_size=12, stride=2, padding=5),
            nn.BatchNorm1d(embed_dim),
            nn.GELU()
        )

        self.transformer_encoder = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads) 
            for _ in range(num_transformer_layers)
        ])

        self.pos_embed = create_sincos_pos_embed(seq_len//8, embed_dim)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(embed_dim, embed_dim, kernel_size=12, stride=2, padding=5),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            
            nn.ConvTranspose1d(embed_dim, embed_dim, kernel_size=12, stride=2, padding=5),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            
            nn.ConvTranspose1d(embed_dim, embed_dim, kernel_size=12, stride=2, padding=5),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            
            nn.Conv1d(embed_dim, 1, kernel_size=1)
        )

    def forward(self, x):
        B, L = x.shape
        device = x.device

        masks = []

        peak_mask_radius = 4
        peak_selection_ratio = 0.75

        for i in range(B):
            detrended_x = _detrend(np.cumsum(x[i].detach().cpu().numpy()), 100)
            mask_i = create_block_mask(detrended_x, peak_mask_radius, peak_selection_ratio)
            masks.append(mask_i)
        masks = torch.stack(masks).to(device)

        x = x.unsqueeze(1)

        x_masked = x.clone()
        x_masked = x_masked.masked_fill(masks.unsqueeze(1), 0)

        conv_encoded = self.conv_encoder(x_masked)
        
        transformer_input = conv_encoded.transpose(1, 2)
        transformer_input = transformer_input + self.pos_embed 
        
        transformer_encoded = transformer_input
        for transformer_block in self.transformer_encoder:
            transformer_encoded = transformer_block(transformer_encoded)
        
        hr_dist = self.hr_branch(transformer_encoded)
        
        gt_hrs = []
        for i in range(B):
            gt_hr = calculate_hr(x.squeeze(1)[i]) 
            gt_hrs.append(gt_hr)
        gt_hrs = torch.stack(gt_hrs).to(device)
        
        hr_loss_val = hr_soft_label_loss(hr_dist, gt_hrs)
        
        decoder_input = transformer_encoded.transpose(1, 2)
        
        reconstruction = self.decoder(decoder_input)

        reconstruction = reconstruction.squeeze(1)

        x=x.squeeze(1)
        
        reconstruction_cumsum = torch.cumsum(reconstruction, dim=1)
        reconstructed_aligned = reconstruction_cumsum - reconstruction_cumsum[:, 0:1]

        x_cumsum = torch.cumsum(x, dim=1)
        x_aligned = x_cumsum - x_cumsum[:, 0:1]
        
        huber_loss_val = huber_loss(reconstructed_aligned, x_aligned)
        pearson_loss = Neg_Pearson().forward(reconstructed_aligned, x_aligned)
        si_snr_loss_val = si_snr_loss(reconstructed_aligned, x_aligned)
        psd_loss_val = psd_loss(reconstructed_aligned, x_aligned)

        return pearson_loss, si_snr_loss_val, huber_loss_val, hr_loss_val, psd_loss_val, reconstruction, masks


def train_mae(model, dataloader, epochs, device):
    total_batches = len(dataloader)
    train_size = int(0.8 * total_batches)  
    train_dataloader = torch.utils.data.Subset(dataloader.dataset, range(train_size))
    val_dataloader = torch.utils.data.Subset(dataloader.dataset, range(train_size, total_batches))
    
    train_dataloader = DataLoader(train_dataloader, batch_size=1, shuffle=False)
    val_dataloader = DataLoader(val_dataloader, batch_size=1, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=epochs, eta_min=1e-7)
    best_val_loss = float('inf')
    
    patience = 3  
    min_delta = 1e-1  
    patience_counter = 0
    best_model_state = None
    
    from tqdm import tqdm
    
    for epoch in range(epochs):
        model.train()
        train_losses = {'total': 0.0, 'pearson': 0.0, 'huber': 0.0, 'si_snr': 0.0, 'hr': 0.0, 'psd': 0.0}
        num_train_batches = 0
        
        train_bar = tqdm(train_dataloader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for data in train_bar:
            data = data.to(device)
            pearson_loss, si_snr_loss_val, huber_loss_val, hr_loss_val, psd_loss_val, reconstruction, masks = model(data)
            
            ############
            batch_total_loss = 0.3 * pearson_loss + 0.3 * huber_loss_val + 0.05 * si_snr_loss_val + 0.15 * hr_loss_val + 0.2 * psd_loss_val
            ##########

            optimizer.zero_grad()
            batch_total_loss.backward()
            optimizer.step()
            
            for k, v in zip(['total', 'pearson', 'huber', 'si_snr', 'hr', 'psd'],
                          [batch_total_loss, pearson_loss, huber_loss_val, si_snr_loss_val, hr_loss_val, psd_loss_val]):
                train_losses[k] += v.item()
            num_train_batches += 1
            
            train_bar.set_postfix({k: f'{v/len(train_dataloader):.4f}' for k, v in train_losses.items()})
        
        model.eval()
        val_losses = {'total': 0.0, 'pearson': 0.0, 'huber': 0.0, 'si_snr': 0.0, 'hr': 0.0, 'psd': 0.0}
        num_val_batches = 0
        
        val_bar = tqdm(val_dataloader, desc=f'Epoch {epoch+1}/{epochs} [Valid]')
        with torch.no_grad():
            for val_data in val_bar:
                val_data = val_data.to(device)
                pearson_loss, si_snr_loss_val, huber_loss_val, hr_loss_val, psd_loss_val, reconstruction, _ = model(val_data)
                
                ############
                val_batch_total_loss = 0.3 * pearson_loss + 0.3 * huber_loss_val + 0.05 * si_snr_loss_val + 0.15 * hr_loss_val + 0.2 * psd_loss_val
                ##########
                
                for k, v in zip(['total', 'pearson', 'huber', 'si_snr', 'hr', 'psd'],
                              [val_batch_total_loss, pearson_loss, huber_loss_val, si_snr_loss_val, hr_loss_val, psd_loss_val]):
                    val_losses[k] += v.item()
                num_val_batches += 1
                
                val_bar.set_postfix({k: f'{v/len(val_dataloader):.4f}' for k, v in val_losses.items()})
        
        scheduler.step()
        
        for key in train_losses:
            train_losses[key] /= num_train_batches
            val_losses[key] /= num_val_batches

        val_loss_no_sisdr = val_losses['total']

        if val_loss_no_sisdr < (best_val_loss - min_delta):
            print(f"improved!!best_val_loss: {best_val_loss:.4f} -> cur_val_loss: {val_loss_no_sisdr:.4f}")
            best_val_loss = val_loss_no_sisdr
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            torch.save(best_model_state, 'best_mae_rPPG_prev.pth')
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter} epochs")
            
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            model.load_state_dict(best_model_state)  # 최적의 모델 상태로 복원
            break
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"Train - Total: {train_losses['total']:.4f}, Pearson: {train_losses['pearson']:.4f}, Huber: {train_losses['huber']:.4f}, SI-SNR: {train_losses['si_snr']:.4f}, HR: {train_losses['hr']:.4f}, PSD: {train_losses['psd']:.4f}")
        print(f"Valid - Total: {val_losses['total']:.4f}, Pearson: {val_losses['pearson']:.4f}, Huber: {val_losses['huber']:.4f}, SI-SNR: {val_losses['si_snr']:.4f}, HR: {val_losses['hr']:.4f}, PSD: {val_losses['psd']:.4f}\n")


if __name__ == '__main__':
    set_seed(42)
    
    local_dir = './physionet.org/files/bidmc/1.0.0'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    dataset = BIDMCDataset(local_dir, overlap_ratio=0.75)
    print(f"Dataset length: {len(dataset)}")
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    print(f"Dataloader length: {len(dataloader)}")
    
    for data in dataloader:
        print(f"Batch shape: {data.shape}")
        break

    model = MaskedAutoencoder(
        seq_len=160, 
        embed_dim=64,
        num_heads=8,
        num_transformer_layers=4
    ).to(device)
    print("모델 초기화 완료")

    epochs = 3
    train_mae(model, dataloader, epochs, device)

    model.eval()
             
    print('Pre-training done!!')