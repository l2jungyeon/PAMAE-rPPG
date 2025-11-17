import sys
sys.path.append('/data/intern_rPPG/')

import numpy as np
from scipy.stats import ttest_rel
import pickle
import pandas as pd
import torch
from evaluation.post_process import _detrend, _calculate_fft_hr, _calculate_SNR, _compute_macc
from scipy.signal import butter
import scipy

import neurokit2 as nk
import warnings
from neurokit2.misc import NeuroKitWarning

warnings.filterwarnings('ignore', category=NeuroKitWarning)

def _calculate_peak_hr(ppg_signal, fs):
    """Calculate heart rate based on PPG using peak detection."""
    ppg_peaks, _ = scipy.signal.find_peaks(ppg_signal, prominence=ppg_signal.std()/2)
    
    if len(ppg_peaks) < 2:
        return np.nan
        
    hr_peak = 60 / (np.mean(np.diff(ppg_peaks)) / fs)
    return hr_peak


def calculate_hrv_metrics(signal, fs=30, signal_type='label'):
    try:
        methods = ['elgendi', 'bishop']
        
        peaks_dict = None
        for method in methods:
            try:
                peaks_dict = nk.ppg_findpeaks(signal, sampling_rate=fs, method=method)
                if len(peaks_dict['PPG_Peaks']) > 2:
                    break
            except Exception:
                continue
        
        if peaks_dict is None or len(peaks_dict['PPG_Peaks']) < 3:
            peaks, _ = scipy.signal.find_peaks(signal, prominence=signal.std()/2)
            
            if len(peaks) < 3:
                return None
            
            peaks_dict = {'PPG_Peaks': peaks}
        
        hrv_metrics = nk.hrv(peaks_dict, sampling_rate=fs, show=False, hrv_nonlinear=False)
        
        important_cols = [col for col in hrv_metrics.columns 
                         if any(x in col for x in ['HRV_MeanNN', 'HRV_SDNN', 'HRV_RMSSD', 
                                                    'HRV_pNN50', 'HRV_LF', 'HRV_HF', 'HRV_LFHF'])]
        if important_cols:
            hrv_metrics = hrv_metrics[important_cols]
        
        return hrv_metrics
        
    except Exception:
        return None


def calculate_mae_comparison(hrv_gt_all, hrv_pred_all, hrv_prev_all):
    if not hrv_gt_all or not hrv_pred_all or not hrv_prev_all:
        return None
    
    df_gt = pd.concat(hrv_gt_all, ignore_index=True)
    df_pred = pd.concat(hrv_pred_all, ignore_index=True)
    df_prev = pd.concat(hrv_prev_all, ignore_index=True)
    
    time_domain_metrics = ['HRV_MeanNN', 'HRV_SDNN', 'HRV_RMSSD', 'HRV_pNN50']
    
    results = []
    for metric in time_domain_metrics:
        if metric in df_gt.columns and metric in df_pred.columns and metric in df_prev.columns:
            gt_vals = df_gt[metric].values
            pred_vals = df_pred[metric].values
            prev_vals = df_prev[metric].values
            
            mae_prev = np.mean(np.abs(gt_vals - prev_vals))
            mae_pred = np.mean(np.abs(gt_vals - pred_vals))
            
            improvement = ((mae_prev - mae_pred) / mae_prev) * 100
            
            errors_prev = np.abs(gt_vals - prev_vals)
            errors_pred = np.abs(gt_vals - pred_vals)
            
            t_stat, p_value = ttest_rel(errors_prev, errors_pred)
            
            results.append({
                'Metric': metric,
                'MAE_Prev': mae_prev,
                'MAE_Current': mae_pred,
                'Improvement (%)': improvement,
                'p-value': p_value
            })
    
    return pd.DataFrame(results)


def calculate_metric_per_video(predictions, labels, fs=30, diff_flag=True, use_bandpass=True, hr_method='FFT'):
    if diff_flag:
        predictions = _detrend(np.cumsum(predictions), 100)
        labels = _detrend(np.cumsum(labels), 100)
    else:
        predictions = _detrend(predictions, 100)
        labels = _detrend(labels, 100)
        
    if use_bandpass:
        [b, a] = butter(1, [0.75 / fs * 2, 2.5 / fs * 2], btype='bandpass')
        predictions = scipy.signal.filtfilt(b, a, np.double(predictions))
        labels = scipy.signal.filtfilt(b, a, np.double(labels))
    
    hrv_metrics_label = calculate_hrv_metrics(labels, fs=fs, signal_type='Label')
    hrv_metrics_pred = calculate_hrv_metrics(predictions, fs=fs, signal_type='Pred')
    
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
    
    return hr_label, hr_pred, SNR, macc, hrv_metrics_label, hrv_metrics_pred


def _reform_data_from_dict(data, flatten=True):
    """Helper func for calculate metrics: reformat predictions and labels from dicts."""
    sort_data = sorted(data.items(), key=lambda x: x[0])
    sort_data = [i[1] for i in sort_data]
    sort_data = torch.cat(sort_data, dim=0)

    if flatten:
        sort_data = np.reshape(sort_data.cpu(), (-1))
    else:
        sort_data = np.array(sort_data.cpu())

    return sort_data


def main():
    data_name = "UBFC" #UBFC or PURE
    label_type = 'std'
    model_name = 'rhythmformer'
    
    data_path_current =f"./PURE->UBFC_pickle/PURE->UBFC_ef_{label_type}_{model_name}_mod.pickle"

    data_path_prev = "runs/exp/UBFC-rPPG_SizeW128_SizeH128_ClipLength160_DataTypeStandardized_DataAugNone_LabelTypeStandardized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/saved_test_outputs/PURE_UBFC_RhythmFormer_outputs.pickle"

    with open(data_path_current, 'rb') as f:
        data_current = pickle.load(f)
    
    with open(data_path_prev, 'rb') as f:
        data_prev = pickle.load(f)
    
    hrv_gt_all = []
    hrv_pred_all = []
    hrv_prev_all = []
    
    if data_name=="PURE":
        selected_keys = [9,10]                      #intra
        # selected_keys = [1,2,3,4,5,6,7,8,9,10]    #cross
    else:
        # selected_keys = ['subject3', 'subject11', 'subject22', 'subject25','subject26', 'subject27', 'subject42', 'subject44', 'subject47'] #intra
        selected_keys = data_path_current['labels'].keys()   #cross

    dict_data = []
    
    for index in data_path_current['predictions'].keys():
        i = index
        if data_name=="PURE":
            i = int(index)//100

        if i in selected_keys:
            print(f"Processing: {index}")
            
            prediction_current = _reform_data_from_dict(data_current['predictions'][index])
            label = _reform_data_from_dict(data_prev['labels'][index])
            
            prediction_prev = _reform_data_from_dict(data_prev['predictions'][index])

            if len(prediction_current) != len(label) or len(prediction_prev) != len(label):
                continue
                
            _, _, _, _, _, hrv_pred = calculate_metric_per_video(
                prediction_current, label,
                diff_flag=(data_current['label_type'] == 'DiffNormalized'),
                fs=data_current.get('fs', 30),
                hr_method='Peak',
                use_bandpass=False       
            )
            
            _, _, _, _, hrv_gt, hrv_prev = calculate_metric_per_video(
                prediction_prev, label,
                diff_flag=(data_prev['label_type'] == 'DiffNormalized'),
                fs=data_prev.get('fs', 30),
                hr_method='Peak',
                use_bandpass= True       
            )
            
            if hrv_gt is not None:
                hrv_gt_all.append(hrv_gt)
                
            if hrv_pred is not None:
                hrv_pred_all.append(hrv_pred)
            
            if hrv_prev is not None:
                hrv_prev_all.append(hrv_prev)

    print("\n" + "="*80)
    print(" HRV 분석 최종 결과")
    print("="*80)
    
    if hrv_gt_all:
        df_hrv_gt_all = pd.concat(hrv_gt_all, ignore_index=True)
        print("\n" + "-"*80)
        print("Ground Truth (Label) 평균 HRV 지표")
        print("-"*80)
        print(df_hrv_gt_all.mean().to_string())
    
    if hrv_prev_all:
        df_hrv_prev_all = pd.concat(hrv_prev_all, ignore_index=True)
        print("\n" + "-"*80)
        print("Previous Model 평균 HRV 지표")
        print("-"*80)
        print(df_hrv_prev_all.mean().to_string())
        
    if hrv_pred_all:
        df_hrv_pred_all = pd.concat(hrv_pred_all, ignore_index=True)
        print("\n" + "-"*80)
        print("Current Model 평균 HRV 지표")
        print("-"*80)
        print(df_hrv_pred_all.mean().to_string())
    
    # MAE 비교 및 통계 검정
    if hrv_gt_all and hrv_pred_all and hrv_prev_all:
        comparison_results = calculate_mae_comparison(hrv_gt_all, hrv_pred_all, hrv_prev_all)
        if comparison_results is not None:
            print("\n" + "-"*80)
            print("time domain HRV MAE comparison (Previous vs Current)")
            print("-"*80)
            pd.set_option('display.max_columns', None)
            pd.set_option('display.width', None)
            pd.set_option('display.float_format', lambda x: f'{x:.4f}')
            print(comparison_results.to_string(index=False))


if __name__ == "__main__":
    main()