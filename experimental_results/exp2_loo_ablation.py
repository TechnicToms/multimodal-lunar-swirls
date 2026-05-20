import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tqdm
import json
from experiment_utils import load_pretrained_model, get_dataloader, tc
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize
from sklearn.model_selection import RepeatedStratifiedKFold

SEED = 42
N_SPLITS = 5
N_REPEATS = 10

def get_embeddings_loo(model, loader, device, exclude_mod=None):
    all_embeddings = []
    all_labels = []
    patch_size = 8
    
    sorted_mods = sorted([m for m in model.modality_info.keys() if m != 'swirl-mask'])
    
    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc=f"Extracting embeddings (excluding {exclude_mod})", leave=False):
            batch_data = {mod: d for mod, d in batch.items() if mod in model.modality_info and mod != exclude_mod}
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
            
            mask = batch['swirl-mask']['tensor']
            mask_unfolded = mask.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
            mask_sum = mask_unfolded.flatten(0, 3).flatten(1, 2).sum(dim=-1)
            idx_in = (mask_sum > patch_size**2 / 2).flatten().cpu().numpy()
            
            B = enc_mod_mask.shape[0]
            target_patches = 256
            latents = []
            
            for mod in sorted_mods:
                if mod == exclude_mod:
                    zeros = torch.zeros((B, target_patches, model.hparams["embed_dim"]), device=device)
                    latents.append(zeros)
                else:
                    mod_id = model.modality_info[mod]['id']
                    mod_token_mask = (enc_mod_mask == mod_id)
                    if mod_token_mask.any():
                        m_latents = torch.stack([encoded_output[j, mod_token_mask[j, ...], :].detach() for j in range(B)])
                        num_tokens = m_latents.shape[1]
                        if num_tokens == target_patches:
                            latents.append(m_latents)
                        else:
                            pooled_latent = torch.mean(m_latents, dim=1, keepdim=True)
                            expanded_latent = pooled_latent.expand(-1, target_patches, -1)
                            latents.append(expanded_latent)
                    else:
                        zeros = torch.zeros((B, target_patches, model.hparams["embed_dim"]), device=device)
                        latents.append(zeros)
            
            concat_latent = torch.cat(latents, dim=-1)
            concat_latent = concat_latent.flatten(0, 1).cpu().to(torch.float32).numpy()
            
            all_embeddings.append(concat_latent)
            all_labels.append(idx_in)
            
    return np.concatenate(all_embeddings, axis=0), np.concatenate(all_labels, axis=0)

def cv_evaluate_single(X_baseline, X_loo, y, splits):
    """Evaluate one LOO condition across pre-computed CV splits."""
    scores = []
    for train_idx, val_idx in splits:
        X_tr_norm = normalize(X_baseline[train_idx], norm='l2')
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', penalty='l2', random_state=SEED)
        clf.fit(X_tr_norm, y[train_idx])
        X_loo_val_norm = normalize(X_loo[val_idx], norm='l2')
        scores.append(f1_score(y[val_idx], clf.predict(X_loo_val_norm), average='macro'))
    return scores

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_pretrained_model(device=device)

    modalities_to_ablate = [m for m in model.modality_info.keys() if m not in ['pos', 'swirl-mask']]

    tc.info("Running Experiment 2: Leave-One-Out Ablation (CV on train set)")
    os.makedirs("tb_logs/experiments/exp2", exist_ok=True)

    all_mods = modalities_to_ablate + ['pos']
    train_loader = get_dataloader(all_mods, batch_size=8, split='train')

    tc.info("Extracting baseline embeddings from train set...")
    X_baseline, y = get_embeddings_loo(model, train_loader, device, exclude_mod=None)

    rkf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(rkf.split(X_baseline, y))

    tc.info(f"Running {N_SPLITS}-fold CV x {N_REPEATS} repeats...")
    baseline_scores = cv_evaluate_single(X_baseline, X_baseline, y, splits)
    baseline_mean = np.mean(baseline_scores)
    baseline_std = np.std(baseline_scores)
    tc.info(f"Baseline F1: {baseline_mean:.4f} ± {baseline_std:.4f}")

    results = {
        "baseline": {"mean": baseline_mean, "std": baseline_std},
    }

    for mod in modalities_to_ablate:
        tc.info(f"Extracting & evaluating LOO for: {mod}")
        X_loo, _ = get_embeddings_loo(model, train_loader, device, exclude_mod=mod)
        scores = cv_evaluate_single(X_baseline, X_loo, y, splits)
        del X_loo

        m = np.mean(scores)
        s = np.std(scores)
        drop_mean = baseline_mean - m
        results[mod] = {"mean": m, "std": s, "drop": drop_mean}
        tc.info(f"F1 without {mod}: {m:.4f} ± {s:.4f}  (Drop: {drop_mean:.4f})")

    with open("tb_logs/experiments/exp2/loo_results.json", "w") as f:
        json.dump(results, f, indent=4)

    ranking = sorted(modalities_to_ablate, key=lambda m: results[m]["drop"], reverse=True)
    tc.success("Modality Importance Ranking (by F1 drop):")
    for i, mod in enumerate(ranking):
        print(f"{i+1}. {mod}: {results[mod]['drop']:.4f} (F1: {results[mod]['mean']:.4f} ± {results[mod]['std']:.4f})")

if __name__ == "__main__":
    main()