import torch.nn as nn

class HRBranch(nn.Module):
    def __init__(self, embed_dim=64, num_bins=50):
        super().__init__()
        self.num_bins = num_bins
        
        self.global_pool = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1), 
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.hr_predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim//2),
            nn.GELU(),
            nn.Linear(embed_dim//2, embed_dim//4),
            nn.GELU(),
            nn.Linear(embed_dim//4, num_bins) 
        )
    
    def forward(self, x):
        x = x.transpose(1, 2)
        
        x = self.global_pool(x) 
        x = x.squeeze(-1) 
        
        hr_dist = self.hr_predictor(x) 
        
        return hr_dist