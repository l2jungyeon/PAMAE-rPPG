import torch
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm

from MAE_py.base import *
from MAE_py.loss import *

def finetune_rppg_reconstruction(model, train_loader, val_loader, epochs=30, device='cuda'):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=epochs, eta_min=1e-7)
    
    best_loss = float('inf')
    best_model_state = None
    
    TRANSITION_START_EPOCH = epochs //3
    TRANSITION_END_EPOCH = epochs*2//3

    loss_weights = {
        'pearson':    (0.25, 0.3),
        'huber':      (0.6, 0.24), 
        'si_snr':     (0.0, 0.01), 
        'hr':         (0.15, 0.3),
        'psd':        (0.0, 0.15)
    }

    # Early stopping
    patience = 5
    min_delta = 1e-6
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_metrics = {'loss': 0.0, 'pearson': 0.0, 'sisnr': 0.0, 'huber': 0.0, 'hr': 0.0, 'psd': 0.0}
        
        train_bar = tqdm(train_loader, desc=f'Train Epoch {epoch+1}/{epochs}')
        for batch_idx, (input_data, target) in enumerate(train_bar):

            input_data, target = input_data.to(device), target.to(device)
            
            optimizer.zero_grad()
            reconstructed, hr_loss_val, hr_dist, gt_hrs = model(input_data)
            
            target = target.squeeze(-1)

            huber_loss_train = huber_loss(reconstructed, target)
            pearson_loss = Neg_Pearson().forward(reconstructed, target)
            si_snr_loss_train = si_snr_loss(reconstructed, target)
            psd_loss_train = psd_loss(reconstructed, target)

            w_p = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['pearson'][0], loss_weights['pearson'][1])
            w_h = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['huber'][0], loss_weights['huber'][1])
            w_sisnr = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['si_snr'][0], loss_weights['si_snr'][1])
            w_hr = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['hr'][0], loss_weights['hr'][1])
            w_psd = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['psd'][0], loss_weights['psd'][1])

            loss = (w_p * pearson_loss + 
                    w_h * huber_loss_train + 
                    w_sisnr * si_snr_loss_train + 
                    w_hr * hr_loss_val +
                    w_psd * psd_loss_train)
            
            loss.backward()
            optimizer.step()

            for k, v in zip(['loss', 'pearson', 'sisnr', 'huber', 'hr', 'psd'], 
                              [loss, pearson_loss, si_snr_loss_train, huber_loss_train, hr_loss_val, psd_loss_train]):
                train_metrics[k] += v.item()
            
            train_bar.set_postfix({k: f'{v/len(train_loader):.4f}' for k, v in train_metrics.items()})
        
        train_metrics = {k: v/len(train_loader) for k, v in train_metrics.items()}
        
        # Validation
        model.eval()
        val_metrics = {'loss': 0.0, 'pearson': 0.0, 'sisnr': 0.0, 'huber': 0.0, 'hr': 0.0, 'psd': 0.0}
        
        val_bar = tqdm(val_loader, desc=f'Val Epoch {epoch+1}/{epochs}')
        with torch.no_grad():
            for input_data, target in val_bar:
                input_data, target = input_data.to(device), target.to(device)
                reconstructed, hr_loss_val, _, _ = model(input_data)
                
                target = target.squeeze(-1)

                huber_loss_val = huber_loss(reconstructed, target)
                pearson_loss_val = Neg_Pearson().forward(reconstructed, target)
                si_snr_loss_val = si_snr_loss(reconstructed, target)
                psd_loss_val = psd_loss(reconstructed, target)

                w_p = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['pearson'][0], loss_weights['pearson'][1])
                w_h = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['huber'][0], loss_weights['huber'][1])
                w_sisnr = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['si_snr'][0], loss_weights['si_snr'][1])
                w_hr = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['hr'][0], loss_weights['hr'][1])
                w_psd = schedule_weight_cosine(epoch, TRANSITION_START_EPOCH, TRANSITION_END_EPOCH, loss_weights['psd'][0], loss_weights['psd'][1])
                
                loss = (w_p * pearson_loss_val + 
                        w_h * huber_loss_val + 
                        w_sisnr * si_snr_loss_val + 
                        w_hr * hr_loss_val +
                        w_psd * psd_loss_val)
                
                for k, v in zip(['loss', 'pearson', 'sisnr', 'huber', 'hr', 'psd'], 
                                  [loss, pearson_loss_val, si_snr_loss_val, huber_loss_val, hr_loss_val, psd_loss_val]):
                    val_metrics[k] += v.item()
                    
                val_bar.set_postfix({k: f'{v/len(val_loader):.4f}' for k, v in val_metrics.items()})
        
        val_metrics = {k: v/len(val_loader) for k, v in val_metrics.items()}
        
        scheduler.step()
        
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("Train:", " ".join(f"{k}: {v:.4f}" for k,v in train_metrics.items()))
        print("Val:", " ".join(f"{k}: {v:.4f}" for k,v in val_metrics.items()))
        
        val_loss = val_metrics['loss']
        
        if val_loss < best_loss - min_delta:
            print(f"improved!! best_loss: {best_loss:.4f} -> cur_val_loss: {val_loss:.4f}")
            best_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"Best model saved! Loss: {best_loss:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter} epochs")
            
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch+1} epochs")
                break
    
    model.load_state_dict(best_model_state)
    return model
