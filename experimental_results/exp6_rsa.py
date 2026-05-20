import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import normalize
from typing import Dict
import tqdm
import json

from trainModel import MaeModel
from experiment_utils import load_pretrained_model, get_dataloader, tc

def extract_modality_latents(model: MaeModel, loader, device, max_samples=1000):
    """
    Extracts latent representations for each modality from the model's encoder.
    Tokens for each modality are averaged per sample to get a single vector.
    """
    modality_latents = {mod: [] for mod in model.modality_info.keys() if mod != 'swirl-mask'}
    modality_ids = {mod: [] for mod in model.modality_info.keys() if mod != 'swirl-mask'}
    samples_count = 0
    
    with torch.no_grad():
        for batch in tqdm.tqdm(loader, desc="Extracting latents for RSA"):
            if samples_count >= max_samples:
                break
                
            batch_data = {mod: d for mod, d in batch.items() if mod in model.modality_info}
            # Teacher forcing: text modalities (e.g. 'pos') carry pre-tokenized tokens that must
            # also be moved to device; use a generic tensor-aware device placement.
            batch_data = {
                mod: ({**d, "tensor": d["tensor"].to(device)} if "tensor" in d
                      else {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in d.items()})
                for mod, d in batch_data.items()
            }
            batch_with_tokens = model.forward_tokenizers(batch_data)
            
            # Ensure input_mask is present for all modalities in the dict
            for mod, d in batch_with_tokens.items():
                if mod in model.encoder_embeddings and 'input_mask' not in d:
                    tokens = d.get('tokens')
                    if tokens is not None:
                        d['input_mask'] = torch.zeros(tokens.shape, dtype=torch.bool, device=device)
            
            # Get encoder embeddings
            encoder_mod_dict = {mod: model.encoder_embeddings[mod](d) for mod, d in batch_with_tokens.items() if mod in model.encoder_embeddings}
            # Merge and pass through encoder
            encoder_tokens, encoder_emb, encoder_mask, enc_mod_mask = model.encoderMergerModule.forward_predict(encoder_mod_dict)
            enc_x = encoder_tokens + encoder_emb
            encoded_output = model.encoder(enc_x, encoder_mask) # [B, Total_Tokens, D]
            
            B = encoded_output.shape[0]
            for i in range(B):
                if samples_count >= max_samples:
                    break
                
                # Extract latents for each modality present in this sample
                sample_mods_found = 0
                for mod in modality_latents.keys():
                    mod_id = model.modality_info[mod]['id']
                    mask = (enc_mod_mask[i] == mod_id)
                    if mask.any():
                        latents = encoded_output[i, mask, :] # [N_tokens_for_mod, D]
                        # Average tokens for this modality in this sample to get a global representation
                        avg_latent = latents.mean(dim=0).cpu().numpy()
                        norm = np.linalg.norm(avg_latent)
                        if norm > 0:
                            avg_latent = avg_latent / norm
                        modality_latents[mod].append(avg_latent)
                        modality_ids[mod].append(samples_count)
                        sample_mods_found += 1
                
                if sample_mods_found > 0:
                    samples_count += 1
                
    # Convert lists to numpy arrays with aligned sample ids
    return {
        mod: {"ids": np.array(modality_ids[mod]), "latents": np.stack(latents)}
        for mod, latents in modality_latents.items()
        if len(latents) > 0
    }

def compute_rsa_matrix(modality_latents: Dict[str, Dict[str, np.ndarray]], similarity_method="cosine"):
    """
    Computes the Representational Similarity Analysis (RSA) matrix.
    Calculates the average cosine similarity between latent vectors of different modalities.
    """
    mods = sorted(list(modality_latents.keys()))
    n_mods = len(mods)
    rsa_matrix = np.zeros((n_mods, n_mods))
    
    # Pre-normalize latents for cosine similarity (L2 normalization)
    norm_latents = {
        mod: normalize(payload["latents"], axis=1)
        for mod, payload in modality_latents.items()
    }
    
    tc.info(f"Computing RSA matrix for {n_mods} modalities...")
    
    for i in range(n_mods):
        for j in range(i, n_mods):
            mod_i = mods[i]
            mod_j = mods[j]
            
            l_i = norm_latents[mod_i]
            l_j = norm_latents[mod_j]
            ids_i = modality_latents[mod_i]["ids"]
            ids_j = modality_latents[mod_j]["ids"]
            
            # Align samples by intersection of sample ids
            if len(ids_i) == 0 or len(ids_j) == 0:
                sim = 0.0
            else:
                common_ids = np.intersect1d(ids_i, ids_j, assume_unique=False)
                if len(common_ids) == 0:
                    sim = 0.0
                else:
                    idx_i = np.searchsorted(ids_i, common_ids)
                    idx_j = np.searchsorted(ids_j, common_ids)
                    l_i_aligned = l_i[idx_i]
                    l_j_aligned = l_j[idx_j]
                    if similarity_method == "pearson":
                        # Pearson correlation per sample, averaged across samples
                        l_i_centered = l_i_aligned - l_i_aligned.mean(axis=1, keepdims=True)
                        l_j_centered = l_j_aligned - l_j_aligned.mean(axis=1, keepdims=True)
                        denom = (
                            np.linalg.norm(l_i_centered, axis=1) *
                            np.linalg.norm(l_j_centered, axis=1)
                        )
                        denom = np.where(denom == 0, 1.0, denom)
                        sim = (l_i_centered * l_j_centered).sum(axis=1) / denom
                        sim = sim.mean()
                    else:
                        # Average cosine similarity across aligned samples
                        sim = (l_i_aligned * l_j_aligned).sum(axis=1).mean()
            
            rsa_matrix[i, j] = sim
            rsa_matrix[j, i] = sim
            
    return rsa_matrix, mods

def export_rsa_heatmap_tikz(rsa_matrix: np.ndarray, mods: list, tikz_path: str, similarity_method: str):
    """
    Export RSA heatmap as a TikZ/PGFPlots figure.
    """
    clean_labels = [m.replace('_', '\\_') for m in mods]
    n = len(mods)
    vmin = float(np.min(rsa_matrix)) if rsa_matrix.size > 0 else 0.0
    vmax = float(np.max(rsa_matrix)) if rsa_matrix.size > 0 else 1.0
    title = "RSA Cosine Similarity" if similarity_method == "cosine" else "RSA Pearson Correlation"

    with open(tikz_path, "w") as f:
        f.write("\\begin{tikzpicture}\n")
        f.write("\\begin{axis}[\n")
        f.write("    view={0}{90},\n")
        f.write("    width=15cm,\n")
        f.write("    height=13cm,\n")
        f.write("    xlabel={Modality},\n")
        f.write("    ylabel={Modality},\n")
        f.write(f"    xtick={{0,...,{n-1}}},\n")
        f.write(f"    ytick={{0,...,{n-1}}},\n")
        f.write(f"    xticklabels={{{','.join(clean_labels)}}},\n")
        f.write(f"    yticklabels={{{','.join(clean_labels)}}},\n")
        f.write("    x tick label style={rotate=45,anchor=east,font=\\small},\n")
        f.write("    y tick label style={font=\\small},\n")
        f.write("    colorbar,\n")
        f.write(f"    colorbar style={{title={{{title}}}}},\n")
        f.write("    colormap={viridis}{%\n")
        f.write("        rgb255=(68,1,84) rgb255=(72,40,120) rgb255=(62,74,137) rgb255=(49,104,142) %\n")
        f.write("        rgb255=(38,130,142) rgb255=(31,158,137) rgb255=(53,183,121) rgb255=(109,204,88) %\n")
        f.write("        rgb255=(181,222,43) rgb255=(253,231,37) %\n")
        f.write("    },\n")
        f.write(f"    point meta min={vmin:.4f},\n")
        f.write(f"    point meta max={vmax:.4f},\n")
        f.write("]\n")
        f.write(f"\\addplot3[matrix plot, mesh/cols={n}] table {{\n")
        f.write("x y val\n")
        for i in range(n):
            for j in range(n):
                f.write(f"{j} {i} {rsa_matrix[i, j]:.6f}\n")
        f.write("};\n")
        f.write("\\end{axis}\n")
        f.write("\\end{tikzpicture}\n")

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_pretrained_model(device=device)
    model.eval()
    
    # Use all modalities including 'pos' but excluding 'swirl-mask'
    modalities = [m for m in model.modality_info.keys() if m != 'swirl-mask']
    
    tc.info("Running Experiment 6: Representational Similarity Analysis (RSA)")
    output_dir = "tb_logs/experiments/exp6"
    os.makedirs(output_dir, exist_ok=True)
    
    # Get test dataloader
    loader = get_dataloader(modalities, batch_size=8, split='test')
    
    # Extract latents
    # We use a subset of the test set for efficiency, 1000 samples should be plenty for stable RSA
    max_samples = 1000
    modality_latents = extract_modality_latents(model, loader, device, max_samples=max_samples)
    
    # Compute RSA matrix
    similarity_method = "pearson"
    rsa_matrix, mods = compute_rsa_matrix(modality_latents, similarity_method=similarity_method)
    
    # Save raw matrix and modality list
    results = {
        "modalities": mods,
        "rsa_matrix": rsa_matrix.tolist(),
        "similarity_method": similarity_method
    }
    with open(os.path.join(output_dir, "rsa_results.json"), "w") as f:
        json.dump(results, f, indent=4)
    
    # Plotting
    tc.info("Generating RSA heatmap...")
    plt.figure(figsize=(14, 12))
    
    # Use seaborn for a nicer heatmap
    # Mask the upper triangle for better readability if desired, 
    # but full matrix is also fine
    mask = np.triu(np.ones_like(rsa_matrix, dtype=bool), k=1)
    
    # Use a diverging or sequential colormap. 
    # Since cosine similarity is usually positive in these latent spaces, viridis or rocket is good.
    label = "Average Cosine Similarity" if similarity_method == "cosine" else "Average Pearson Correlation"
    sns.heatmap(rsa_matrix, annot=True, fmt=".2f", cmap="viridis", mask=mask,
                xticklabels=mods, yticklabels=mods, square=True,
                cbar_kws={"label": label})
    
    plt.title("Representational Similarity Analysis (RSA)\nLatent Space Modality Correlations", fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    heatmap_path = os.path.join(output_dir, "rsa_heatmap.png")
    plt.savefig(heatmap_path, dpi=300)
    plt.close()

    tikz_path = os.path.join(output_dir, "rsa_heatmap.tex")
    export_rsa_heatmap_tikz(rsa_matrix, mods, tikz_path, similarity_method)
    
    tc.success(f"RSA Experiment complete. Results saved to {output_dir}")
    
    # Scientific insight summary (placeholder/log)
    tc.info("Scientific Insight Analysis:")
    # Find most similar and least similar pairs (excluding self-similarity)
    sim_pairs = []
    for i in range(len(mods)):
        for j in range(i+1, len(mods)):
            sim_pairs.append((mods[i], mods[j], rsa_matrix[i, j]))
    
    sim_pairs.sort(key=lambda x: x[2], reverse=True)
    
    tc.info(f"Top 3 Most Similar Modalities:")
    for m1, m2, s in sim_pairs[:3]:
        tc.info(f"  - {m1} & {m2}: {s:.4f}")
        
    tc.info(f"Top 3 Most Orthogonal Modalities:")
    for m1, m2, s in sim_pairs[-3:]:
        tc.info(f"  - {m1} & {m2}: {s:.4f}")

if __name__ == "__main__":
    main()
