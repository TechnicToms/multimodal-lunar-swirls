import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from trainModel import MaeModel

import numpy as np
import tqdm
import json
import matplotlib.pyplot as plt

from typing import Dict, List, Tuple

from experiment_utils import load_pretrained_model, get_dataloader, tc
from prediction.prediction_utils import init_full_input_modality, init_empty_target_modality

def my_forward_wrapper_cross_attention(attn_obj: torch.nn.Module):
    def my_forward_cross(x: torch.Tensor, context: torch.Tensor, mask: torch.Tensor=None):
        B, N, C = x.shape
        _, M, _ = context.shape
        q = attn_obj.q(x).reshape(B, N, attn_obj.num_heads, C // attn_obj.num_heads).permute(0, 2, 1, 3)
        kv = attn_obj.kv(context).reshape(B, M, 2, attn_obj.num_heads, C // attn_obj.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * attn_obj.scale
        attn = attn.softmax(dim=-1)
        attn = attn_obj.attn_drop(attn)
        attn_obj.attn_map = attn
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = attn_obj.proj(x)
        x = attn_obj.proj_drop(x)
        return x
    return my_forward_cross

def get_attention_maps(model: MaeModel, batch: Dict[str, Dict[str, torch.Tensor]], target_mod: str, source_mods: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.decoder.transformer[-1].cross_attn.forward = my_forward_wrapper_cross_attention(model.decoder.transformer[-1].cross_attn)
    
    # Teacher forcing: text modalities (e.g. 'pos') carry pre-tokenized tokens that must
    # also be moved to device; use a generic tensor-aware device placement.
    batch = {
        mod: ({**d, "tensor": d["tensor"].to(model.device)} if "tensor" in d
              else {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in d.items()})
        for mod, d in batch.items() if mod != 'meta'
    }
    batch_with_tokens = model.forward_tokenizers(batch)

    masked_batch = batch_with_tokens
    for mod in masked_batch:
        if mod in model.modality_info:
            if mod in source_mods:
                masked_batch = init_full_input_modality(masked_batch, model.modality_info, mod)
                # Teacher forcing: text source modalities (e.g. 'pos') need decoder_attention_mask
                # set to all-ones so every token participates — matching the teacher forcing
                # training convention where the full token sequence attends via a causal mask.
                if model.modality_info[mod].get('type') == 'text':
                    masked_batch[mod]['decoder_attention_mask'][:] = 1
            else:
                shape = masked_batch[mod]['tokens'].shape
                device = masked_batch[mod]['tokens'].device
                if 'input_mask' not in masked_batch[mod]:
                    masked_batch[mod]['input_mask'] = torch.zeros(shape, dtype=torch.bool, device=device)
                if 'target_mask' not in masked_batch[mod]:
                    masked_batch[mod]['target_mask'] = torch.zeros(shape, dtype=torch.bool, device=device)
    
    token_per_target = model.modality_info[target_mod]["max_tokens"]
    masked_batch = init_empty_target_modality(masked_batch, model.modality_info, target_mod, 1, token_per_target)

    for mod, d in masked_batch.items():
        if mod in model.encoder_embeddings and 'input_mask' not in d:
            device = d['tokens'].device
            d['input_mask'] = torch.zeros(d['tokens'].shape, dtype=torch.bool, device=device)
    
    encoder_mod_dict = {mod: model.encoder_embeddings[mod](d) for mod, d in masked_batch.items() if mod in model.encoder_embeddings}
    decoder_mod_dict = {mod: model.decoder_embeddings[mod].forward_embed(d) for mod, d in masked_batch.items() if mod in model.decoder_embeddings}

    encoder_tokens, encoder_emb, encoder_mask, enc_mod_mask = model.encoderMergerModule.forward_predict(encoder_mod_dict)
    decoder_tokens, decoder_emb, decoder_mask, dec_mod_mask, mod_pos = model.decoderMergerModule.forward_predict(decoder_mod_dict=decoder_mod_dict, target_mod=target_mod)

    enc_x = encoder_tokens + encoder_emb
    dec_y = decoder_tokens + decoder_emb

    _ = model(enc_x, encoder_mask, dec_y, encoder_emb, None)

    attn_map = model.decoder.transformer[-1].cross_attn.attn_map.detach().mean(dim=1).squeeze(0)
    
    return attn_map, enc_mod_mask.squeeze(0), dec_mod_mask.squeeze(0)

def plot_attention_interactions_tikz(json_path: str, tikz_path: str):
    """
    Plots the attention interaction matrix as a TikZ file.
    """
    with open(json_path, 'r') as f:
        interaction_matrix = json.load(f)
    
    labels_y = list(interaction_matrix.keys())
    # Assume all rows have same columns
    labels_x = list(interaction_matrix[labels_y[0]].keys())
    
    with open(tikz_path, "w") as f:
        f.write("\\begin{tikzpicture}\n")
        f.write("\\begin{axis}[\n")
        f.write("    view={0}{90},\n")
        f.write("    width=15cm,\n")
        f.write("    height=12cm,\n")
        f.write("    xlabel={Source Modality (Encoder)},\n")
        f.write("    ylabel={Target Modality (Decoder)},\n")
        f.write(f"    xtick={{0,...,{len(labels_x)-1}}},\n")
        f.write(f"    ytick={{0,...,{len(labels_y)-1}}},\n")
        # Replace underscores for LaTeX
        clean_labels_x = [l.replace('_', '\\_') for l in labels_x]
        clean_labels_y = [l.replace('_', '\\_') for l in labels_y]
        f.write(f"    xticklabels={{{','.join(clean_labels_x)}}},\n")
        f.write(f"    yticklabels={{{','.join(clean_labels_y)}}},\n")
        f.write("    x tick label style={rotate=45,anchor=east,font=\\small},\n")
        f.write("    y tick label style={font=\\small},\n")
        f.write("    colorbar,\n")
        f.write("    colorbar style={title={Mass}},\n")
        f.write("    colormap={viridis}{% \n")
        f.write("        rgb255=(68,1,84) rgb255=(72,40,120) rgb255=(62,74,137) rgb255=(49,104,142) %\n")
        f.write("        rgb255=(38,130,142) rgb255=(31,158,137) rgb255=(53,183,121) rgb255=(109,204,88) %\n")
        f.write("        rgb255=(181,222,43) rgb255=(253,231,37) %\n")
        f.write("    },\n")
        f.write("    point meta min=0,\n")
        f.write("    point meta max=1,\n")
        f.write("]\n")
        f.write(f"\\addplot3[matrix plot, mesh/cols={len(labels_x)}] table {{\n")
        f.write("x y val\n")
        for i, tmod in enumerate(labels_y):
            for j, smod in enumerate(labels_x):
                val = interaction_matrix[tmod][smod]
                f.write(f"{j} {i} {val:.4f}\n")
        f.write("};\n")
        f.write("\\end{axis}\n")
        f.write("\\end{tikzpicture}\n")

def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_pretrained_model(device=device)
    
    physical_modalities = [m for m in model.modality_info.keys() if m not in ['pos', 'swirl-mask']]
    all_source_modalities = physical_modalities + ['pos']
    
    tc.info("Running Experiment 4: Attention Weight Analysis")
    os.makedirs("tb_logs/experiments/exp4", exist_ok=True)
    
    loader = get_dataloader(all_source_modalities, batch_size=1, split='test')
    
    interaction_matrix = {tmod: {smod: 0.0 for smod in all_source_modalities} for tmod in physical_modalities}
    
    count = 0
    for batch in tqdm.tqdm(loader, desc="Analyzing attention", total=100):
        if count >= 100: break
        
        for tmod in physical_modalities:
            source_mods = [m for m in all_source_modalities if m != tmod]
            attn, enc_mask, dec_mask = get_attention_maps(model, batch, tmod, source_mods)
            
            for smod in source_mods:
                s_id = model.modality_info[smod]['id']
                s_indices = (enc_mask == s_id)
                if s_indices.any():
                    # CORRECTED AGGREGATION: Sum across the source tokens to find total mass, then average over target tokens
                    attention_mass = attn[:, s_indices].sum(dim=1).mean().item()
                    interaction_matrix[tmod][smod] += attention_mass
        
        count += 1
    
    # Normalize interaction matrix to percentages
    for tmod in interaction_matrix:
        total = sum(interaction_matrix[tmod].values()) + 1e-9
        for smod in interaction_matrix[tmod]:
            interaction_matrix[tmod][smod] /= total
    
    with open("tb_logs/experiments/exp4/attention_interactions.json", "w") as f:
        json.dump(interaction_matrix, f, indent=4)
    
    labels_y = physical_modalities
    labels_x = all_source_modalities
    matrix = np.zeros((len(labels_y), len(labels_x)))
    
    for i, tmod in enumerate(labels_y):
        for j, smod in enumerate(labels_x):
            matrix[i, j] = interaction_matrix[tmod][smod]
    
    plt.figure(figsize=(12, 10))
    plt.imshow(matrix, cmap='viridis')
    plt.colorbar(label='Normalized Attention Mass')
    plt.xticks(range(len(labels_x)), labels_x, rotation=45)
    plt.yticks(range(len(labels_y)), labels_y)
    plt.title("Cross-Modality Attention Interactions")
    plt.xlabel("Source Modality (Encoder)")
    plt.ylabel("Target Modality (Decoder)")
    plt.tight_layout()
    plt.savefig("tb_logs/experiments/exp4/attention_heatmap.png")
    
    # Save as TikZ
    plot_attention_interactions_tikz("tb_logs/experiments/exp4/attention_interactions.json", 
                                     "tb_logs/experiments/exp4/attention_heatmap.tex")
    
    tc.success("Attention analysis complete. Heatmap and TikZ saved.")

if __name__ == "__main__":
    main()