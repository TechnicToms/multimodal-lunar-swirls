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

def get_embeddings_loi(model, loader, device, include_mod=None):
    all_embeddings = []
    all_labels = []
    patch_size = 8
    target_patches = 256
    
    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc=f"Extracting embeddings (LOI: {include_mod})", leave=False):
            valid_mods = ['pos']
            if include_mod is not None:
                valid_mods.append(include_mod)
                
            batch_data = {mod: d for mod, d in batch.items() if mod in valid_mods and mod in model.modality_info}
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
            
            latents = []
            for mod in sorted(valid_mods):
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
                else:
                    zeros = torch.zeros((batch['swirl-mask']['tensor'].shape[0], target_patches, model.hparams["embed_dim"]), device=device)
                    latents.append(zeros)
                    
            concat_latent = torch.cat(latents, dim=-1)
            all_embeddings.append(concat_latent.flatten(0, 1).cpu().numpy())
            all_labels.append(idx_in)
            
    return np.concatenate(all_embeddings, axis=0), np.concatenate(all_labels, axis=0)

def cv_evaluate_single(X_train, X_eval, y, splits):
    """Evaluate one LOI condition across pre-computed CV splits."""
    scores = []
    for train_idx, val_idx in splits:
        X_tr_norm = normalize(X_train[train_idx], norm='l2')
        clf = LogisticRegression(max_iter=1000, class_weight='balanced', penalty='l2', random_state=SEED)
        clf.fit(X_tr_norm, y[train_idx])
        X_val_norm = normalize(X_eval[val_idx], norm='l2')
        scores.append(f1_score(y[val_idx], clf.predict(X_val_norm), average='macro'))
    return scores

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_pretrained_model(device=device)
    modalities = [m for m in model.modality_info.keys() if m not in ['pos', 'swirl-mask']]

    tc.info("Running Experiment 3: Leave-One-In (LOI) Evaluation (CV on train set)")
    os.makedirs("tb_logs/experiments/exp3", exist_ok=True)

    tc.info("Calculating P_pos baseline (Position tokens ONLY)...")
    train_loader_pos = get_dataloader(['pos'], batch_size=8, split='train')
    X_pos, y = get_embeddings_loi(model, train_loader_pos, device, include_mod=None)

    rkf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(rkf.split(X_pos, y))

    tc.info(f"Running {N_SPLITS}-fold CV x {N_REPEATS} repeats...")
    pos_scores = cv_evaluate_single(X_pos, X_pos, y, splits)
    pos_mean = np.mean(pos_scores)
    pos_std = np.std(pos_scores)
    tc.info(f"P_pos Baseline F1: {pos_mean:.4f} ± {pos_std:.4f}")

    results = {
        "p_pos": {"mean": pos_mean, "std": pos_std},
    }

    for mod in modalities:
        tc.info(f"Extracting & evaluating LOI for: {mod}")

        train_loader = get_dataloader([mod, 'pos'], batch_size=8, split='train')
        X_loi, y_loi = get_embeddings_loi(model, train_loader, device, include_mod=mod)
        loi_splits = list(rkf.split(X_loi, y_loi))
        scores = cv_evaluate_single(X_loi, X_loi, y_loi, loi_splits)
        del X_loi, y_loi, loi_splits

        m = np.mean(scores)
        s = np.std(scores)
        results[mod] = {"mean": m, "std": s}
        tc.info(f"F1 for {mod} + pos: {m:.4f} ± {s:.4f}")

    with open("tb_logs/experiments/exp3/loi_results.json", "w") as f:
        json.dump(results, f, indent=4)

    ranking = sorted(modalities, key=lambda m: results[m]["mean"], reverse=True)
    tc.success("Modality Sufficiency Ranking:")
    for i, mod in enumerate(ranking):
        print(f"{i+1}. {mod}: {results[mod]['mean']:.4f} ± {results[mod]['std']:.4f}")


if __name__ == "__main__":
    main()