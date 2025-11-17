import torch
import math
import torch.nn as nn
import numpy as np
import random

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# positional encoding for Transformer
def create_sincos_pos_embed(seq_len, embed_dim):
    position = torch.arange(seq_len).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
    pe = torch.zeros(1, seq_len, embed_dim)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)
    return nn.Parameter(pe, requires_grad=False)

# cosine annealing scheduling
def schedule_weight_cosine(current_epoch, start_epoch, end_epoch, start_value, end_value):
    if current_epoch < start_epoch:
        return start_value
    if current_epoch > end_epoch:
        return end_value

    progress = (current_epoch - start_epoch) / (end_epoch - start_epoch)
    cosine_progress = 0.5 * (1 - np.cos(progress * np.pi))
    current_weight = start_value + cosine_progress * (end_value - start_value)
    return current_weight