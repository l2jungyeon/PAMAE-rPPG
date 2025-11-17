import torch
from torch import nn
import torch.nn.functional as F
from scipy.signal import find_peaks
import numpy as np
from evaluation.post_process import _detrend

class Neg_Pearson(nn.Module):
    def __init__(self):
        super(Neg_Pearson, self).__init__()
        return

    def forward(self, preds, labels):
        cos = nn.CosineSimilarity(dim=1, eps=1e-6)
        pearson = cos(preds - preds.mean(dim=1, keepdim=True), labels - labels.mean(dim=1, keepdim=True))
        return torch.mean(1 - pearson)


def huber_loss(pred, target, delta=1.0, peak_weight=2.0, non_peak_weight=3.0, window_size=2):
    abs_diff = torch.abs(pred - target)
    quadratic = torch.clamp(abs_diff, max=delta)
    linear = abs_diff - quadratic
    huber_loss_tensor = 0.5 * quadratic.pow(2) + delta * linear
    
    weight_mask = torch.full_like(target, non_peak_weight, device=target.device)
    
    for i in range(target.shape[0]):
        target_np = target[i].detach().cpu().numpy()

        peaks, _ = find_peaks(target_np, prominence=target_np.std())
        
        for peak in peaks:
            start_idx = max(0, peak - window_size)
            end_idx = min(target.shape[1], peak + window_size + 1)
            weight_mask[i, start_idx:end_idx] = peak_weight
            
    weighted_loss = huber_loss_tensor * weight_mask
    
    return torch.mean(weighted_loss)

def si_snr_loss(est, ref, eps=1e-8, zero_mean=True, reduction='mean'):
    if est.shape != ref.shape:
        raise ValueError(f"Shape mismatch: est {est.shape} vs ref {ref.shape}")

    if est.ndim == 1:
        est, ref = est.unsqueeze(0), ref.unsqueeze(0)

    if zero_mean:
        est = est - est.mean(dim=-1, keepdim=True)
        ref = ref - ref.mean(dim=-1, keepdim=True)

    dot = torch.sum(est * ref, dim=-1, keepdim=True)
    ref_energy = torch.sum(ref ** 2, dim=-1, keepdim=True)
    scale = dot / (ref_energy + eps)

    s_target = scale * ref
    e_noise = est - s_target

    target_energy = torch.sum(s_target ** 2, dim=-1)
    noise_energy = torch.sum(e_noise ** 2, dim=-1)

    si_snr = (target_energy + eps) / (noise_energy + eps)
    
    loss = -si_snr

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss
    

def psd_loss(pred, target):
    batch_size = pred.shape[0]
    
    psd_losses = []
    for i in range(batch_size):
        pred_flat = pred[i].flatten()
        target_flat = target[i].flatten()
        
        N = pred_flat.numel()

        pred_fft = torch.fft.fft(pred_flat) / N
        target_fft = torch.fft.fft(target_flat) / N
        
        pred_psd = torch.log(torch.abs(pred_fft)**2 + 1e-6)
        target_psd = torch.log(torch.abs(target_fft)**2 + 1e-6)
        
        psd_diff = torch.mean((pred_psd - target_psd)**2)
        psd_losses.append(psd_diff)
    
    return torch.mean(torch.stack(psd_losses))

def calculate_hr(signal, fs=30):
    device = signal.device if torch.is_tensor(signal) else torch.device('cpu')
    detrended = _detrend(np.cumsum(signal.detach().cpu().numpy()), 100)
    
    ppg_std, ppg_mean = np.std(detrended), np.mean(detrended)
    ppg_height = ppg_mean + 0.5*ppg_std

    peaks, _ = find_peaks(detrended, distance=12, prominence=ppg_std, height=ppg_height)
    
    if len(peaks) < 2:
        return torch.tensor(60.0)
    
    peak_intervals = np.diff(peaks)
    mean_interval = np.mean(peak_intervals)
    
    hr = 60 * fs / mean_interval
    
    return torch.tensor(float(hr)).to(device)

def create_hr_soft_label(hr_value, num_bins=50, min_hr=40, max_hr=180, sigma=2.0):
    device = hr_value.device if torch.is_tensor(hr_value) else torch.device('cpu')
    
    bins = torch.linspace(min_hr, max_hr, num_bins).to(device)
    bin_width = (max_hr - min_hr) / (num_bins - 1)
    
    hr_idx = ((hr_value - min_hr) / bin_width).round().long()
    hr_idx = torch.clamp(hr_idx, 0, num_bins-1)
    
    x = torch.arange(num_bins).to(device)
    distribution = torch.exp(-((x - hr_idx) ** 2) / (2 * sigma ** 2))
    distribution = distribution / distribution.sum() 
    
    return distribution

def hr_soft_label_loss(pred_distribution, gt_hr, num_bins=50, min_hr=40, max_hr=180, sigma=2.0):
    # GT HR에 대한 soft label distribution 생성
    gt_distributions = []
    for hr in gt_hr:
        gt_dist = create_hr_soft_label(hr, num_bins, min_hr, max_hr, sigma)
        gt_distributions.append(gt_dist)
    gt_distributions = torch.stack(gt_distributions)  # [B, num_bins]
    
    # KL divergence 계산
    kl_div = F.kl_div(
        F.log_softmax(pred_distribution, dim=1),
        gt_distributions,
        reduction='batchmean'
    )
    
    return kl_div