import torch
from torch.utils.data import DataLoader
import numpy as np
import pickle
from scipy.signal import butter
import scipy
import sys
sys.path.append('/data/intern_rPPG')

from evaluation.post_process import _detrend

from MAE_py.base import *
from MAE_py.dataset_loader import *
from PAMAE_rPPG.MAE_py.EncoderDecoder import *
from MAE_py.train_finetuning import *


def load_and_process_data(pickle_path):
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
    
    predictions = data['predictions']
    labels = data['labels']
    label_type = data.get('label_type', 'Unknown')
    print(f"Data label type: {label_type}")

    processed_predictions = {}
    processed_labels = {}
    all_subject_ids = list(predictions.keys())

    fs = 30  # sampling rate
    [b, a] = butter(1, [0.75 / fs * 2, 2.5 / fs * 2], btype='bandpass')

    for subject_id in all_subject_ids:
        processed_predictions[subject_id] = {}
        processed_labels[subject_id] = {}
        
        for seq_id in predictions[subject_id].keys():
            if seq_id in labels[subject_id]:
                signal = predictions[subject_id][seq_id]
                if torch.is_tensor(signal):
                    signal = signal.cpu().numpy()
                signal = signal.flatten()
                
                label = labels[subject_id][seq_id]
                if torch.is_tensor(label):
                    label = label.cpu().numpy()
                label = label.flatten()
                
                if 'DiffNormalized' in label_type:
                    signal = _detrend(np.cumsum(signal), 100)
                    label = _detrend(np.cumsum(label), 100)
                else:
                    signal = _detrend(signal, 100)
                    label = _detrend(label, 100)
                
                signal = scipy.signal.filtfilt(b, a, np.double(signal))
                label = scipy.signal.filtfilt(b, a, np.double(label))
                
                processed_predictions[subject_id][seq_id] = torch.FloatTensor(signal.reshape(-1, 1).copy())
                processed_labels[subject_id][seq_id] = torch.FloatTensor(label.reshape(-1, 1).copy())
    
    return processed_predictions, processed_labels


if __name__ == '__main__':
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    #####################################
    data_name = "PURE"      #UBFC, PURE
    model_name = 'rhythmformer'
    pickle_path ="runs/exp/PURE_SizeW128_SizeH128_ClipLength160_DataTypeStandardized_DataAugNone_LabelTypeStandardized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/saved_test_outputs/PURE_UBFC_RhythmFormer_Epoch20_PURE_outputs.pickle"
    # "runs/exp/UBFC-rPPG_SizeW128_SizeH128_ClipLength160_DataTypeStandardized_DataAugNone_LabelTypeStandardized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/saved_test_outputs/UBFC_UBFC_UBFC_RhythmFormer_Epoch22_UBFC-rPPG_outputs.pickle"
    
    # pickle_path_test= "runs/exp/PURE_SizeW128_SizeH128_ClipLength160_DataTypeStandardized_DataAugNone_LabelTypeStandardized_Crop_faceTrue_BackendHC_Large_boxTrue_Large_size1.5_Dyamic_DetFalse_det_len30_Median_face_boxFalse/saved_test_outputs/UBFC_PURE_RhythmFormer_outputs.pickle"
    label_type = 'std'     # diff, std
    #####################################

    predictions, labels = load_and_process_data(pickle_path)
    
    if data_name=="PURE":
        #intra
        # train_subjects = [1, 2, 3, 4, 5, 6, 7]
        # valid_subjects = [8]
        #cross
        train_subjects = [1, 2, 3, 4, 5, 6, 7,8]
        valid_subjects = [9, 10]

        train_dataset = PURErPPGDataset(predictions, labels, train_subjects, is_train=True, 
                                        is_norm=True, noise_aug_prob=0.07, bpm_aug_prob=0.5)
        valid_dataset = PURErPPGDataset(predictions, labels, valid_subjects, is_train=False)
    else:
        train_dataset = UBFCrPPGDataset(predictions, labels, fs=30, is_train=True, 
                                        is_norm = True, noise_aug_prob=0.05, bpm_aug_prob=0.1)
        valid_dataset = UBFCrPPGDataset(predictions, labels, fs=30, is_train=False)

    train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    valid_dataloader = DataLoader(valid_dataset, batch_size=4, shuffle=False)
    
    pretrained_mae_path = f'/data/intern_rPPG/MAE_pretrain_pth/best_mae_diff.pth'

    model = rPPGSignalReconstructor(
        pretrained_mae_path=pretrained_mae_path,
        embed_dim=64,
        num_heads=8, 
        num_transformer_layers=4 
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n총 파라미터 개수: {total_params:,}")
    print(f"학습 가능한 파라미터 개수: {trainable_params:,}\n")
    
    max_epochs = 30

    model = finetune_rppg_reconstruction(model, train_dataloader, valid_dataloader, epochs=max_epochs, device=device)

    predictions_dict = {}
    labels_dict = {}

    # predictions, labels = load_and_process_data(pickle_path_test)
    
    model.eval()
    with torch.no_grad():
        for subject_id in predictions.keys():
            predictions_dict[subject_id] = {}
            labels_dict[subject_id] = {}
            
            for seq_id in predictions[subject_id].keys():
                noisy_signal = predictions[subject_id][seq_id]
                clean_label = labels[subject_id][seq_id]
                
                if torch.is_tensor(clean_label):
                    clean_label = clean_label.cpu().numpy()
                if clean_label.ndim > 1:
                    clean_label = clean_label.flatten()
                clean_label = torch.FloatTensor(clean_label)
                
                if torch.is_tensor(noisy_signal):
                    noisy_signal = noisy_signal.cpu().numpy()
                if noisy_signal.ndim > 1:
                    noisy_signal = noisy_signal.flatten()
                
                input_signal = torch.FloatTensor(noisy_signal).reshape(-1, 1)
                input_signal = input_signal.unsqueeze(0).to(device)

                reconstructed_signal, _, _ ,_= model(input_signal)
                reconstructed_signal = reconstructed_signal.squeeze().cpu() 
                
                if reconstructed_signal.ndim > 1:
                    reconstructed_signal = reconstructed_signal.flatten()

                predictions_dict[subject_id][seq_id] = reconstructed_signal
                labels_dict[subject_id][seq_id] = clean_label

    results = {
        'predictions': predictions_dict,
        'labels': labels_dict,
        'label_type': 'DiffNormalized' if label_type == 'diff' else 'Standardized',
        'fs': 30
    }

    save_path = f'./UBFCrPPG_pickle/UBFC_ef_{label_type}_{model_name}_mod.pickle'
    print(f"result path: {save_path}")
    with open(save_path, 'wb') as f:
        pickle.dump(results, f)
    
    print("Fine-tuning completed!")