import sys
sys.path.append('/data/intern_rPPG')

import numpy as np
import scipy
from scipy.signal import find_peaks, butter
from scipy.stats import pearsonr
import pickle
import torch

from evaluation.post_process import _detrend, _calculate_SNR, _compute_macc

def _calculate_peak_hr(ppg_signal, fs):
    """Calculate heart rate based on PPG using peak detection."""
    ppg_peaks, _ = scipy.signal.find_peaks(ppg_signal, prominence=ppg_signal.std())

    hr_peak = 60 / (np.mean(np.diff(ppg_peaks)) / fs)
    # print("hr_peak", hr_peak)
    return hr_peak

def _next_power_of_2(x):
    """Calculate the next power of 2."""
    return 2**(int(np.ceil(np.log2(x))))

def _calculate_fft_hr(ppg_signal, fs=60, low_pass=0.75, high_pass=2.5):
    # Note: to more closely match results in the NeurIPS 2023 toolbox paper,
    # we recommend low_pass=0.75 and high_pass=2.5 instead of the defaults above.
    """Calculate heart rate based on PPG using Fast Fourier transform (FFT)."""
    ppg_signal = np.expand_dims(ppg_signal, 0)
    N = _next_power_of_2(ppg_signal.shape[1])
    f_ppg, pxx_ppg = scipy.signal.periodogram(ppg_signal, fs=fs, nfft=N, detrend=False)
    fmask_ppg = np.argwhere((f_ppg >= low_pass) & (f_ppg <= high_pass))
    mask_ppg = np.take(f_ppg, fmask_ppg)
    mask_pxx = np.take(pxx_ppg, fmask_ppg)
    fft_hr = np.take(mask_ppg, np.argmax(mask_pxx, 0))[0] * 60
    return fft_hr


def calculate_metric_per_video(predictions, labels, fs=30, diff_flag=True, use_bandpass=True, hr_method='Peak'):
    """Calculate video-level HR and SNR"""
    if diff_flag:  # if the predictions and labels are 1st derivative of PPG signal.
        predictions = _detrend(np.cumsum(predictions), 100)
        labels = _detrend(np.cumsum(labels), 100)
    else:
        predictions = _detrend(predictions, 100)
        labels = _detrend(labels, 100)
    if use_bandpass:
        # bandpass filter between [0.75, 2.5] Hz, equals [45, 150] beats per min
        # bandpass filter between [0.6, 3.3] Hz, equals [36, 198] beats per min
        #
        # Note: to more closely match results in the NeurIPS 2023 toolbox paper,
        # we recommend using 0.75 in place of 0.6 and 2.5 in place of 3.3 in the 
        # below line.
        [b, a] = butter(1, [0.75 / fs * 2, 2.5 / fs * 2], btype='bandpass')
        predictions = scipy.signal.filtfilt(b, a, np.double(predictions))
        labels = scipy.signal.filtfilt(b, a, np.double(labels))
    
    macc = _compute_macc(predictions, labels)

    if hr_method == 'FFT':
        hr_pred = _calculate_fft_hr(predictions, fs=fs)
        hr_label = _calculate_fft_hr(labels, fs=fs)
    elif hr_method == 'Peak':
        hr_pred = _calculate_peak_hr(predictions, fs=fs)
        hr_label = _calculate_peak_hr(labels, fs=fs)
    else:
        raise ValueError('Please use FFT or Peak to calculate your HR.')
    SNR = _calculate_SNR(predictions, hr_label, fs=fs)
    return hr_label, hr_pred, SNR, macc

def _reform_data_from_dict(data, flatten=True):
    """Helper func for calculate metrics: reformat predictions and labels from dicts. """
    sort_data = sorted(data.items(), key=lambda x: x[0])
    sort_data = [i[1] for i in sort_data]
    sort_data = torch.cat(sort_data, dim=0)

    if flatten:
        sort_data = np.reshape(sort_data.cpu(), (-1))
    else:
        sort_data = np.array(sort_data.cpu())

    return sort_data

def main():
    # Load data
    #####################################
    data_name = "UBFC"      #PURE, UBFC

    model_name = 'physformer'  
    label_type = 'std'     # diff, std

    # data_path =  f"./PURE_pickle/PURE_ef_{label_type}_{model_name}_mod.pickle"
    data_path = f"./UBFCrPPG_pickle/UBFC_ef_{label_type}_{model_name}_mod.pickle"


    # data_path =  f"./UBFC->PURE_pickle/UBFC->PURE_ef_{label_type}_{model_name}_mod.pickle"
    # data_path = f"./PURE->UBFC_pickle/PURE->UBFC_ef_{label_type}_{model_name}_mod.pickle"
    #####################################

    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    predict_hr_peak_all = []
    gt_hr_peak_all = []
    SNR_all = []
    MACC_all = []    
    
    if data_name=="PURE":
        selected_keys = [9,10]                      #intra
        # selected_keys = [1,2,3,4,5,6,7,8,9,10]    #cross
    else:
        # selected_keys = ['subject3', 'subject11', 'subject22', 'subject25','subject26', 'subject27', 'subject42', 'subject44', 'subject47'] #intra
        selected_keys = data['labels'].keys()   #cross

    dict_data = []
    
    for index in data['predictions'].keys():
        i = index
        if data_name=="PURE":
            i = int(index)//100

        if i in selected_keys:
            prediction = _reform_data_from_dict(data['predictions'][index])
            label = _reform_data_from_dict(data['labels'][index])

            dict_data.append(f"{index}")
                
            gt_hr_peak, pred_hr_peak, SNR, macc = calculate_metric_per_video(
                prediction, label,
                diff_flag=(data['label_type'] == 'DiffNormalized'),
                fs=data.get('fs', 30),
                hr_method='Peak',
                use_bandpass=False
            )
            
            if gt_hr_peak is not None and pred_hr_peak is not None:
                predict_hr_peak_all.append(pred_hr_peak)
                gt_hr_peak_all.append(gt_hr_peak)
                SNR_all.append(SNR)
                MACC_all.append(macc)
                print(f"{index} - HR(GT/Pred): {gt_hr_peak:.1f}/{pred_hr_peak:.1f}")
    
    gt_hr_peak_all = np.array(gt_hr_peak_all)
    predict_hr_peak_all = np.array(predict_hr_peak_all)
    SNR_all = np.array(SNR_all)
    MACC_all = np.array(MACC_all)
    
    MAE_PEAK = np.mean(np.abs(predict_hr_peak_all - gt_hr_peak_all))
    squared_errors = np.square(predict_hr_peak_all - gt_hr_peak_all)
    RMSE_PEAK = np.sqrt(np.mean(squared_errors))
    Pearson_PEAK = np.corrcoef(predict_hr_peak_all, gt_hr_peak_all)
    pearson = Pearson_PEAK[0][1]
    
    print("\nTest Dataset Evaluation Metrics:")
    print("===================")
    print(f"MAE: {MAE_PEAK:.2f}")
    print(f"RMSE: {RMSE_PEAK:.2f}")
    print(f"Pearson Correlation: {pearson:.2f}")

if __name__ == "__main__":
    main()