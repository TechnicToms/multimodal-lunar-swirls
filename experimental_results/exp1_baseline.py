import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt

from trainModel import MaeModel
from experiment_utils import load_pretrained_model, get_dataloader, tc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import normalize
import json
from typing import List, Tuple
import tqdm


def get_embeddings(model: MaeModel, loader: DataLoader, device: str) -> Tuple[NDArray, NDArray]:
    all_embeddings = []
    all_labels = []
    patch_size = 8
    
    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc="Extracting embeddings"):
            batch_data = {mod: d for mod, d in batch.items() if mod in model.modality_info}
            # Teacher forcing: text modalities (e.g. 'pos') carry pre-tokenized tokens that must
            # also be moved to device; use a generic tensor-aware device placement.
            batch_data = {
                mod: ({**d, "tensor": d["tensor"].to(device)} if "tensor" in d
                      else {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in d.items()})
                for mod, d in batch_data.items()
            }
            batch_with_tokens = model.forward_tokenizers(batch_data)
            
            for mod, d in batch_with_tokens.items():
                if mod in model.encoder_embeddings and 'input_mask' not in d:
                    tokens = d.get('tokens')
                    if tokens is not None:
                        d['input_mask'] = torch.zeros(tokens.shape, dtype=torch.bool, device=device)
            
            encoder_mod_dict = {mod: model.encoder_embeddings[mod](d) for mod, d in batch_with_tokens.items() if mod in model.encoder_embeddings}
            encoder_tokens, encoder_emb, encoder_mask, enc_mod_mask = model.encoderMergerModule.forward_predict(encoder_mod_dict)
            enc_x = encoder_tokens + encoder_emb
            encoded_output = model.encoder(enc_x, encoder_mask)
            
            mask: torch.Tensor = batch['swirl-mask']['tensor']
            mask_unfolded = mask.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
            mask_sum = mask_unfolded.flatten(0, 3).flatten(1, 2).sum(dim=-1)
            idx_in = (mask_sum > patch_size**2 / 2).flatten().cpu().numpy()
            
            latents = []
            sorted_mods = sorted(list(model.modality_info.keys()))
            target_patches = 256 
            
            for mod in sorted_mods:
                if mod == 'swirl-mask': 
                    continue
                
                mod_id = model.modality_info[mod]['id']
                mod_token_mask = (enc_mod_mask == mod_id)
                
                if mod_token_mask.any():
                    m_latents = torch.stack([encoded_output[j, mod_token_mask[j, ...], :].detach() for j in range(enc_mod_mask.shape[0])])
                    num_tokens = m_latents.shape[1]
                    
                    if num_tokens == target_patches:
                        latents.append(m_latents)
                    else:
                        pooled_latent = torch.mean(m_latents, dim=1, keepdim=True)
                        expanded_latent = pooled_latent.expand(-1, target_patches, -1)
                        latents.append(expanded_latent)
            
            if not latents: continue
            concat_latent = torch.cat(latents, dim=-1)
            concat_latent = concat_latent.flatten(0, 1).cpu().numpy()
            
            all_embeddings.append(concat_latent)
            all_labels.append(idx_in)
            
    return np.concatenate(all_embeddings, axis=0), np.concatenate(all_labels, axis=0)

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_pretrained_model(device=device)
    modalities = list(model.modality_info.keys())
    
    tc.info("Running Experiment 1: Baseline Evaluation")
    
    train_loader = get_dataloader(modalities, batch_size=8, split='train')
    test_loader = get_dataloader(modalities, batch_size=8, split='test')
    
    X_train, y_train = get_embeddings(model, train_loader, device)
    X_test, y_test = get_embeddings(model, test_loader, device)
    
    n_in = np.sum(y_train == 1)
    n_out = np.sum(y_train == 0)
    if n_in < n_out:
        out_indices = np.where(y_train == 0)[0]
        selected_out = np.random.choice(out_indices, n_in, replace=False)
        in_indices = np.where(y_train == 1)[0]
        balanced_indices = np.concatenate([in_indices, selected_out])
        X_train_bal = X_train[balanced_indices]
        y_train_bal = y_train[balanced_indices]
    else:
        X_train_bal, y_train_bal = X_train, y_train

    X_train_norm = normalize(X_train_bal, norm='l2')
    X_test_norm = normalize(X_test, norm='l2')
    
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', penalty='l2')
    clf.fit(X_train_norm, y_train_bal)
    
    y_pred = clf.predict(X_test_norm)
    tc.success("Experiment 1 Metrics:")
    print(classification_report(y_test, y_pred))
    
    os.makedirs("tb_logs/experiments/exp1", exist_ok=True)
    tc.info("Generating spatial prediction maps...")
    
    test_batch = None
    idx_batch_swirl = None
    for batch in test_loader:
        if batch['swirl-mask']['tensor'].sum() > 2048:
            test_batch = batch
            idx_batch_swirl = torch.where(batch['swirl-mask']['tensor'].sum(dim=[1, 2, 3]) > 100)[0][0].item()
            tc.info("Found a test sample with a swirl for visualization.")
            break
    
    if test_batch is None:
        tc.warning("No swirl found in test set for visualization. Using first batch.")
        test_batch = next(iter(test_loader))

    with torch.no_grad():
        batch_data = {mod: d for mod, d in test_batch.items() if mod in model.modality_info}
        batch_data = {mod: {**d, "tensor": d["tensor"].to(device)} if "tensor" in d.keys() else {**d, "text": d["text"]} for mod, d in batch_data.items()}
        batch_with_tokens = model.forward_tokenizers(batch_data)
        
        for mod, d in batch_with_tokens.items():
            if mod in model.encoder_embeddings and 'input_mask' not in d:
                tokens = d.get('tokens')
                if tokens is not None:
                    d['input_mask'] = torch.zeros(tokens.shape, dtype=torch.bool, device=device)
        
        encoder_mod_dict = {mod: model.encoder_embeddings[mod](d) for mod, d in batch_with_tokens.items() if mod in model.encoder_embeddings}
        encoder_tokens, encoder_emb, encoder_mask, enc_mod_mask = model.encoderMergerModule.forward_predict(encoder_mod_dict)
        enc_x = encoder_tokens + encoder_emb
        encoded_output = model.encoder(enc_x, encoder_mask)
        
        latents = []
        sorted_mods = sorted(list(model.modality_info.keys()))
        target_patches = 256
        
        for mod in sorted_mods:
            if mod == 'swirl-mask': 
                continue
            
            mod_id = model.modality_info[mod]['id']
            mod_token_mask = (enc_mod_mask == mod_id)
            
            if mod_token_mask.any():
                m_latents = encoded_output[idx_batch_swirl, mod_token_mask[0, ...], :].detach()
                num_tokens = m_latents.shape[0]
                
                if num_tokens == target_patches:
                    latents.append(m_latents)
                else:
                    pooled_latent = torch.mean(m_latents, dim=0, keepdim=True)
                    expanded_latent = pooled_latent.expand(target_patches, -1)
                    latents.append(expanded_latent)
        
        concat_latent_img = torch.cat(latents, dim=-1).cpu().numpy()
        concat_latent_norm = normalize(concat_latent_img, norm='l2')
        pred_map = clf.predict(concat_latent_norm).reshape(16, 16)
        
        gt_mask = test_batch['swirl-mask']['tensor'][idx_batch_swirl, 0].cpu().numpy()
        
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(gt_mask, cmap='gray')
        ax[0].set_title("Ground Truth Swirl Mask")
        ax[1].imshow(pred_map, cmap='viridis', extent=[0, 128, 128, 0])
        ax[1].set_title("Predicted Swirl Map (16x16 Patches)")
        plt.tight_layout()
        plt.savefig("tb_logs/experiments/exp1/prediction_map.png")
        plt.close()

    tc.info("Saving results to tb_logs/experiments/exp1/")
    results = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred, average='macro')),
    }
    with open("tb_logs/experiments/exp1/metrics.json", "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()