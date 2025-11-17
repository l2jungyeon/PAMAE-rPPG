import torch
import torch.nn as nn

from MAE_py.base import *
from MAE_py.HRBranch import HRBranch
from MAE_py.TransformerEncoderBlock import TransformerEncoderBlock
from MAE_py.loss import *

class rPPGSignalReconstructor(nn.Module):
    def __init__(self, pretrained_mae_path, seq_len=160, embed_dim=64, num_heads=4, num_transformer_layers=2):
        super().__init__()
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        
        self.hr_branch = HRBranch(embed_dim)

        # Encoder layers with Conv1d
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
            TransformerEncoderBlock(embed_dim, num_heads, drop=0.15)
            for _ in range(num_transformer_layers)
        ])

        # Position Encoding for transformer
        self.pos_embed = create_sincos_pos_embed(seq_len//8, embed_dim)

        # Decoder layers with TransConv1d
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

        self.load_pretrained_weights(pretrained_mae_path)

    def load_pretrained_weights(self, pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path}")
        
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        current_state = self.state_dict()
        loaded_state = {}
        
        for name, param in checkpoint.items():
            if ('conv_encoder' in name or 'transformer_encoder' in name) and name in current_state:
                if current_state[name].shape == param.shape:
                    loaded_state[name] = param
                    print(f"Loaded: {name}")
                else:
                    print(f"Shape mismatch, skipped: {name}")
            else:
                continue
                # print(f"Skipped: {name}")
        
        self.load_state_dict(loaded_state, strict=False)
        print("Pretrained weights loaded successfully!")

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        
        x = x.transpose(1, 2)
        
        encoded = self.conv_encoder(x)
        
        encoded = encoded.transpose(1, 2)
        
        encoded = encoded + self.pos_embed.to(encoded.device)
        
        for transformer_block in self.transformer_encoder:
            encoded = transformer_block(encoded)
            
        hr_dist = self.hr_branch(encoded)
        
        gt_hrs = []
        for i in range(x.shape[0]):
            gt_hr = calculate_hr(x.squeeze(1)[i])
            gt_hrs.append(gt_hr)
        gt_hrs = torch.stack([t.to(x.device) for t in gt_hrs])

        hr_loss_val = hr_soft_label_loss(hr_dist, gt_hrs)
        encoded = encoded.transpose(1, 2)
        reconstructed = self.decoder(encoded)
        reconstructed = reconstructed.squeeze(1)
        
        return reconstructed, hr_loss_val, hr_dist, gt_hrs  # [B, L], scalar, [B, num_bins], [B]