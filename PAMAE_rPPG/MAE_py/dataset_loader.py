import torch
from torch.utils.data import Dataset
import wfdb
import numpy as np
import random
from scipy.signal import find_peaks

def diff_normalize(ppg_signal):
    diff_signal = np.diff(ppg_signal, axis=0).astype(np.float32)
    diffnormalized_signal = diff_signal / np.std(diff_signal, dtype=np.float32)
    diffnormalized_signal = np.append(diffnormalized_signal, np.zeros(1, dtype=np.float32), axis=0)
    diffnormalized_signal[np.isnan(diffnormalized_signal)] = 0.0
    
    return diffnormalized_signal.astype(np.float32)

class BIDMCDataset(Dataset):
    def __init__(self, local_dir, overlap_ratio=0.5):
        all_ppg_signals = []
        for i in range(1, 54):
            record_id = f'bidmc{i:02d}'
            try:
                record = wfdb.rdrecord(f"{local_dir}/{record_id}")
                ppg_signal = record.p_signal[:, record.sig_name.index('PLETH,')].astype(np.float32)

                downsample_factor = 125//30
                ppg_signal = ppg_signal[::downsample_factor]

                # ppg_signal = standardized_label(ppg_signal)
                ppg_signal_diff = diff_normalize(ppg_signal)

                all_ppg_signals.append(ppg_signal_diff)

            except Exception as e:
                print(f"Error loading record {record_id}: {e}")
        
        self.ppg_signal = np.concatenate(all_ppg_signals)
        self.seq_len = 160
        self.overlap_ratio = overlap_ratio
        self.stride = int(self.seq_len * (1 - overlap_ratio))

    def __len__(self):
        return (len(self.ppg_signal) - self.seq_len) // self.stride + 1

    def __getitem__(self, idx):
        start_idx = idx * self.stride
        sequence = self.ppg_signal[start_idx:start_idx + self.seq_len]
        return torch.tensor(sequence)
    

def _augment_noise(data, label, fs, original_len):
    """
    Applies sinusoidal noise augmentation based on signal frequency.
    """
    original_peaks, _ = find_peaks(label.flatten(), prominence=label.std() / 2)
    num_beats = len(original_peaks)
    duration_sec = original_len / fs
    
    main_signal_freq = num_beats / duration_sec if duration_sec > 0 else 1.0
    noise_freq = main_signal_freq * random.uniform(1.3, 2.5)
    
    signal_std = np.std(data)
    noise_amplitude = random.uniform(signal_std, 3 * signal_std)
    
    t = np.arange(original_len) / fs
    phase = random.uniform(0, 2 * np.pi)
    sin_noise = noise_amplitude * np.sin(2 * np.pi * noise_freq * t + phase)
    
    augmented_data = data.copy() + sin_noise
    augmented_label = label.copy()
    
    return augmented_data, augmented_label

def _augment_bpm(data, label, fs, original_len):
    """
    Applies time-stretching (low BPM) or compression (high BPM) augmentation.
    Returns (aug_data, aug_label, aug_type) or (None, None, None) if augmentation fails.
    """
    peaks, _ = find_peaks(label.flatten(), prominence=label.std() / 2)
    num_beats = len(peaks)
    duration_sec = original_len / fs

    if not (duration_sec > 0 and num_beats > 0):
        return None, None, None 

    current_bpm = (num_beats / duration_sec) * 60
    original_x = np.arange(original_len)

    if current_bpm > 60:
        # --- Low BPM Simulation (Stretching) ---
        target_bpm = random.uniform(40, 55)
        stretch_factor = current_bpm / target_bpm
        
        if 1.0 < stretch_factor < 3.0:
            new_len = int(original_len * stretch_factor)
            stretched_x = np.linspace(0, original_len - 1, new_len)
            
            stretched_data = np.interp(stretched_x, original_x, data.flatten())
            stretched_label = np.interp(stretched_x, original_x, label.flatten())
            
            start_idx = random.randint(0, len(stretched_data) - original_len)
            aug_data = stretched_data[start_idx : start_idx + original_len]
            aug_label = stretched_label[start_idx : start_idx + original_len]
            
            return aug_data, aug_label, "low_bpm"
            
    else:
        # --- High BPM Simulation (Compression) ---
        target_bpm = random.uniform(80, 100)
        stretch_factor = current_bpm / target_bpm
        
        if 0.3 < stretch_factor < 1.0:
            new_len = int(original_len * stretch_factor)
            compressed_x = np.linspace(0, original_len - 1, new_len)

            compressed_data = np.interp(compressed_x, original_x, data.flatten())
            compressed_label = np.interp(compressed_x, original_x, label.flatten())
            
            num_repeats = original_len // new_len + 1
            tiled_data = np.tile(compressed_data, num_repeats)
            tiled_label = np.tile(compressed_label, num_repeats)
            
            aug_data = tiled_data[:original_len]
            aug_label = tiled_label[:original_len]
            
            return aug_data, aug_label, "high_bpm"

    return None, None, None 


class PURErPPGDataset(Dataset):
    def __init__(self, predictions, labels, target_subject_ids, is_train=True, fs=30, is_norm=False, noise_aug_prob=1.0, bpm_aug_prob=0.1):
        self.data = []
        self.labels = []
        self.fs = fs
        used_subjects = set()
        all_data = []
        noise_augmented_count = 0
        low_bpm_augmented_count = 0
        high_bpm_augmented_count = 0
        original_len = 160
        dataset_type = 'Train' if is_train else 'Valid' # For printing

        for subj_id in sorted(predictions.keys()):
            try:
                subject_num = int(subj_id.replace('-', '')) // 100
            except Exception:
                subject_num = int(subj_id) if subj_id.isdigit() else subj_id
                
            if subject_num in target_subject_ids:
                used_subjects.add(subj_id)
                for seq_id in predictions[subj_id].keys():
                    data = predictions[subj_id][seq_id]
                    label = labels[subj_id][seq_id]
                    
                    if torch.is_tensor(data): data = data.cpu().numpy()
                    if torch.is_tensor(label): label = label.cpu().numpy()
                    
                    data = np.squeeze(data)
                    label = np.squeeze(label)
                    
                    if data.shape[0] != original_len or label.shape[0] != original_len:
                        continue
                    
                    all_data.append((data.copy(), label.copy()))

                    if is_train:
                        if is_norm:
                            mean = np.mean(data)
                            std = np.std(data)
                            if std > 1e-6:
                                data = (data - mean) / std # Note: data var is modified here

                        if random.random() < noise_aug_prob:
                            aug_data, aug_label = _augment_noise(data, label, self.fs, original_len)
                            all_data.append((aug_data, aug_label))
                            noise_augmented_count += 1

                        if random.random() < bpm_aug_prob:
                            aug_data, aug_label, aug_type = _augment_bpm(data, label, self.fs, original_len)
                            if aug_data is not None:
                                all_data.append((aug_data, aug_label))
                                if aug_type == "low_bpm":
                                    low_bpm_augmented_count += 1
                                elif aug_type == "high_bpm":
                                    high_bpm_augmented_count += 1
                                    
        if is_train:
            if noise_augmented_count > 0:
                print(f"Total {noise_augmented_count} samples were augmented with [Peak Interval Noise].")
            if low_bpm_augmented_count > 0:
                print(f"Total {low_bpm_augmented_count} samples were augmented with [Low BPM Simulation].")
            if high_bpm_augmented_count > 0:
                print(f"Total {high_bpm_augmented_count} samples were augmented with [High BPM Simulation].")

        if not all_data:
            print(f"\nNo {dataset_type} data found. Please check the lists.")
            return

        for data_item, label_item in all_data:
            if data_item.shape[0] == original_len:
                self.data.append(data_item.reshape(original_len, 1))
                self.labels.append(label_item.reshape(original_len, 1))
                
        print(f"\n[{dataset_type} Dataset] Dataloader created.")
        print(f"Used Subject IDs ({len(used_subjects)}): {sorted(list(used_subjects))}")
        if self.data:
            print(f"Total samples: {len(self.data)}, Data shape: {self.data[0].shape}")
        else:
            print("No corresponding data found.")

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        data_tensor = torch.from_numpy(self.data[idx]).float()
        label_tensor = torch.from_numpy(self.labels[idx]).float()
        return data_tensor, label_tensor
    

class UBFCrPPGDataset(Dataset):
    def __init__(self, predictions, labels, fs=30, is_train=True, is_norm=False, noise_aug_prob=1.0, bpm_aug_prob=0.1):
        self.data = []
        self.labels = []
        self.fs = fs
        
        #intra
        train_subjects = ['subject35','subject45','subject37','subject5','subject8','subject33',
                          'subject17','subject46','subject10','subject4','subject38','subject39',
                          'subject49','subject16','subject1','subject13','subject43','subject31',
                          'subject32','subject48','subject34','subject12','subject30','subject18',
                          'subject24','subject20','subject14','subject9','subject15']
        
        valid_subjects = ['subject41','subject36','subject40','subject23']

        #cross
        # train_subjects = ['subject35','subject45','subject37','subject5','subject8','subject33','subject17','subject46','subject10',
        #                 'subject4','subject38','subject39','subject49','subject16','subject1','subject13','subject43','subject31',
        #                 'subject32','subject48','subject34','subject12','subject30','subject18','subject24','subject20','subject14',
        #                 'subject9','subject15','subject41','subject36','subject40','subject23']
        # valid_subjects = ['subject3','subject11','subject22','subject25','subject26','subject27','subject42','subject44','subject47']

        all_data = []
        noise_augmented_count = 0
        low_bpm_augmented_count = 0 
        high_bpm_augmented_count = 0
        original_len = 160

        
        for subject_id in predictions.keys():
            subject_data = predictions[subject_id]
            subject_label = labels[subject_id]
            
            if is_train:
                if subject_id not in train_subjects: continue
            else:
                if subject_id not in valid_subjects: continue
                
            for seq_id in subject_data.keys():
                data = subject_data[seq_id]
                if torch.is_tensor(data): data = data.cpu().numpy()
                data = np.squeeze(data)
                
                if seq_id in subject_label:
                    label_data = subject_label[seq_id]
                    if torch.is_tensor(label_data): label_data = label_data.cpu().numpy()
                else:
                    print(f"Warning: No label found for {subject_id} seq {seq_id}")
                    continue
                
                label = np.squeeze(label_data)

                if data.shape[0] != original_len:
                    print(f"Warning: Data shape is not {original_len} for {subject_id} seq {seq_id}. Skipping.")
                    continue

                all_data.append((data.copy(), label.copy()))

                if is_train:
                    if is_norm:
                        mean = np.mean(data)
                        std = np.std(data)
                        if std > 1e-6:
                            data = (data - mean) / std

                    if random.random() < noise_aug_prob:
                        aug_data, aug_label = _augment_noise(data, label, self.fs, original_len)
                        all_data.append((aug_data, aug_label))
                        noise_augmented_count += 1

                    if random.random() < bpm_aug_prob:
                        aug_data, aug_label, aug_type = _augment_bpm(data, label, self.fs, original_len)
                        if aug_data is not None:
                            all_data.append((aug_data, aug_label))
                            if aug_type == "low_bpm":
                                low_bpm_augmented_count += 1
                            elif aug_type == "high_bpm":
                                high_bpm_augmented_count += 1
                        
        if is_train:
            if noise_augmented_count > 0:
                print(f"Total {noise_augmented_count} samples were augmented with [Peak Interval Noise].")
            if low_bpm_augmented_count > 0:
                print(f"Total {low_bpm_augmented_count} samples were augmented with [Low BPM Simulation].")
            if high_bpm_augmented_count > 0:
                print(f"Total {high_bpm_augmented_count} samples were augmented with [High BPM Simulation].")

        if not all_data:
            print(f"\nNo {'Train' if is_train else 'Valid'} data found. Please check the lists.")
            return

        for data_item, label_item in all_data:
            if data_item.shape[0] == original_len:
                self.data.append(data_item.reshape(original_len, 1))
                self.labels.append(label_item.reshape(original_len, 1))

        print(f"\nTotal {'Train' if is_train else 'Valid'} samples: {len(self.data)}")
        if len(self.data) > 0:
            print(f"Data shape: {self.data[0].shape}")
            print(f"Label shape: {self.labels[0].shape}\n")

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        data_tensor = torch.from_numpy(self.data[idx]).float()
        label_tensor = torch.from_numpy(self.labels[idx]).float()
        return data_tensor, label_tensor