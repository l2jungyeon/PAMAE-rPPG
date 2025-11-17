import torch
import torch.nn as nn
import torch.nn.functional as F

def spectral_convergence_loss(x_mag, y_mag):
    """스펙트럼 수렴 손실 (Spectral Convergence Loss)"""
    return torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro")

def log_stft_magnitude_loss(x_mag, y_mag):
    """로그 스케일 STFT 크기 손실 (Log STFT Magnitude Loss)"""
    return F.l1_loss(torch.log(y_mag + 1e-7), torch.log(x_mag + 1e-7))

class MultiResolutionSTFTLoss(nn.Module):
    """
    여러 해상도(Multi-resolution)를 사용하여 STFT 손실을 계산하는 클래스
    """
    # ===> 핵심 수정 사항: 입력 길이 160에 맞는 기본 파라미터로 변경
    def __init__(self,
                 fft_sizes=[160, 80, 40],  # 신호 길이와 동일한 크기부터 시작
                 hop_sizes=[40, 20, 10],   # 각 FFT 크기의 1/4로 설정하여 충분한 시간 해상도 확보
                 win_lengths=[160, 80, 40]): # FFT 크기와 동일하게 설정하여 주파수 해상도 최대화
        """
        Args:
            fft_sizes (list): FFT를 수행할 크기 리스트
            hop_sizes (list): Hop(stride) 크기 리스트
            win_lengths (list): Window 크기 리스트
        """
        super(MultiResolutionSTFTLoss, self).__init__()
        
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        
        self.windows = []
        for win_len in win_lengths:
            self.windows.append(torch.hann_window(win_len))

    def forward(self, pred, target):
        """
        Args:
            pred (Tensor): 모델의 예측값 (B, 1, T) 또는 (B, T)
            target (Tensor): 실제 정답값 (B, 1, T) 또는 (B, T)
        """
        # 입력이 (B, 1, T) 형태일 경우 (B, T)로 변경
        if pred.dim() == 3:
            pred = pred.squeeze(1)
        if target.dim() == 3:
            target = target.squeeze(1)

        sc_loss_total = 0.0
        mag_loss_total = 0.0

        for fft_size, hop_size, win_length, window in zip(self.fft_sizes, self.hop_sizes, self.win_lengths, self.windows):
            
            pred_stft = torch.stft(pred, n_fft=fft_size, hop_length=hop_size,
                                   win_length=win_length, window=window.to(pred.device),
                                   return_complex=True)
            
            target_stft = torch.stft(target, n_fft=fft_size, hop_length=hop_size,
                                     win_length=win_length, window=window.to(target.device),
                                     return_complex=True)

            pred_mag = pred_stft.abs()
            target_mag = target_stft.abs()
            
            sc_loss = spectral_convergence_loss(pred_mag, target_mag)
            mag_loss = log_stft_magnitude_loss(pred_mag, target_mag)
            
            sc_loss_total += sc_loss
            mag_loss_total += mag_loss
            
        sc_loss_total /= len(self.fft_sizes)
        mag_loss_total /= len(self.fft_sizes)

        total_loss = sc_loss_total + mag_loss_total
        
        return total_loss