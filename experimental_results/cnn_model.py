"""Experiment 3 - CNN ablation: a slim ResNet-18-style encoder over the 11 image modalities stacked as channels.

Encoder:  stem (3x3 conv, stride 2) -> 3 stages of 2 BasicBlocks each (widths 56 / 112 / 132, strides 1 / 2 / 2)
          -> feature map (B, 132, 16, 16): one 132-d vector per 8x8 patch, i.e. the MAE token grid.
Decoder:  light head: 2 x (3x3 conv 132->132, SiLU) then per-modality 1x1 conv to the modality's VQ vocabulary;
          target = the Cosmos VQ tokens (cross-entropy), exactly the MAE reconstruction target.
Masking analogue: during training each modality's channel is dropped (zeroed, plus a "missing" indicator channel)
          independently with probability 1 - 0.804 so that on average the same fraction of information is visible
          as in the MAE (2315 / 2880 tokens); the loss is computed on all tokens of all modalities.
"""
import os
import sys
from typing import Dict, List
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as pl

from data.modalityInfo import MODALITY_INFO


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.silu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.silu(y + (x if self.short is None else self.short(x)))


class ResNetEncoder(nn.Module):
    def __init__(self, in_ch: int, widths=(56, 112, 132), embed_dim: int = 132):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, widths[0], 3, 2, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.SiLU())  # 128 -> 64
        self.stage1 = nn.Sequential(BasicBlock(widths[0], widths[0], 1), BasicBlock(widths[0], widths[0], 1))            # 64
        self.stage2 = nn.Sequential(BasicBlock(widths[0], widths[1], 2), BasicBlock(widths[1], widths[1], 1))            # 32
        self.stage3 = nn.Sequential(BasicBlock(widths[1], widths[2], 2), BasicBlock(widths[2], widths[2], 1))            # 16
        self.out = nn.Conv2d(widths[2], embed_dim, 1) if widths[2] != embed_dim else nn.Identity()
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):                       # (B, C, 128, 128) -> (B, 132, 16, 16)
        f = self.out(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        return self.norm(f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class LightDecoder(nn.Module):
    def __init__(self, embed_dim: int, vocab_sizes: Dict[str, int]):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(embed_dim, embed_dim, 3, 1, 1), nn.SiLU(), nn.Conv2d(embed_dim, embed_dim, 3, 1, 1), nn.SiLU())
        self.heads = nn.ModuleDict({m: nn.Conv2d(embed_dim, v, 1) for m, v in vocab_sizes.items()})

    def forward(self, f):
        h = self.body(f)
        return {m: head(h) for m, head in self.heads.items()}   # (B, V, 16, 16)


class CnnAutoencoder(pl.LightningModule):
    def __init__(self, hparams: Dict, modality_info: Dict, tokenizers: Dict[str, nn.Module]):
        super().__init__()
        for k, v in hparams.items():
            self.hparams[k] = v
        self.modality_info = modality_info
        self.image_mods: List[str] = [m for m in modality_info if modality_info[m]['type'] == 'img']
        self.tokenizers = nn.ModuleDict(tokenizers).eval()
        self.tokenizers.requires_grad_(False)
        n_in = len(self.image_mods) * 2                       # value channel + missing-indicator channel per modality
        self.encoder = ResNetEncoder(n_in, widths=tuple(self.hparams["widths"]), embed_dim=self.hparams["embed_dim"])
        self.decoder = LightDecoder(self.hparams["embed_dim"], {m: modality_info[m]["vocabSize"] for m in self.image_mods})
        self.p_drop = 1.0 - self.hparams["visible_fraction"]

    # ---- helpers ----
    def stack_input(self, batch, present: torch.Tensor = None):
        """present: (B, M) bool - which modalities are visible.  Returns (B, 2M, 128, 128)."""
        xs = [batch[m]['tensor'].float() for m in self.image_mods]
        x = torch.cat(xs, dim=1)                                           # (B, M, H, W)
        B, M = x.shape[:2]
        if present is None:
            present = torch.ones(B, M, dtype=torch.bool, device=x.device)
        pm = present.float()[:, :, None, None]
        x = x * pm
        ind = (1.0 - pm).expand(-1, -1, x.shape[2], x.shape[3])
        return torch.cat([x, ind], dim=1)

    @torch.no_grad()
    def tokens(self, batch):
        return {m: self.tokenizers[m].tokenize(batch[m]['tensor'].float()).reshape(batch[m]['tensor'].shape[0], 16, 16) for m in self.image_mods}

    def encode(self, batch, present=None):
        return self.encoder(self.stack_input(batch, present))                 # (B, D, 16, 16)

    def forward(self, batch, present=None):
        return self.decoder(self.encode(batch, present))

    def loss_dict(self, logits, toks):
        mod_loss = {m: F.cross_entropy(logits[m], toks[m].long()) for m in self.image_mods}
        return sum(mod_loss.values()) / len(mod_loss), mod_loss                # equal token count per modality -> same as the MAE's token-weighted sum

    def _step(self, batch, train: bool):
        toks = self.tokens(batch)
        B = toks[self.image_mods[0]].shape[0]
        M = len(self.image_mods)
        if train and self.p_drop > 0:
            present = torch.rand(B, M, device=self.device) >= self.p_drop
            # never drop everything
            allgone = ~present.any(dim=1)
            if allgone.any():
                present[allgone, torch.randint(0, M, (int(allgone.sum()),), device=self.device)] = True
        else:
            present = None
        logits = self(batch, present)
        return self.loss_dict(logits, toks)

    def training_step(self, batch, batch_idx):
        loss, mod_loss = self._step(batch, train=True)
        self.log('train_loss', loss, on_step=True, on_epoch=True, logger=True)
        for m, v in mod_loss.items():
            self.log('train_loss_' + m, v, on_step=True, on_epoch=True, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, mod_loss = self._step(batch, train=True)   # same modality dropout as training so val is comparable
        self.log('val_loss', loss, logger=True)
        for m, v in mod_loss.items():
            self.log('val_loss_' + m, v, logger=True)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams["lr"], betas=tuple(self.hparams["betas"]), weight_decay=self.hparams["weight_decay"])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-8)
        return [opt], [sch]

    @torch.no_grad()
    def predict_tokens(self, batch, target_mod: str, exclude_mods: List[str] = ()):
        """Logits (B, 256, V) for target_mod with target_mod and exclude_mods withheld from the input."""
        B = batch[self.image_mods[0]]['tensor'].shape[0]
        present = torch.ones(B, len(self.image_mods), dtype=torch.bool, device=self.device)
        for m in [target_mod] + list(exclude_mods):
            if m in self.image_mods:
                present[:, self.image_mods.index(m)] = False
        logits = self(batch, present)[target_mod]                           # (B, V, 16, 16)
        return logits.flatten(2).transpose(1, 2)                            # (B, 256, V)

    @torch.no_grad()
    def embed_tokens(self, batch, exclude_mods: List[str] = ()):
        """Per-token embedding (B, 256, D) used by the probe (all modalities visible unless excluded)."""
        B = batch[self.image_mods[0]]['tensor'].shape[0]
        present = torch.ones(B, len(self.image_mods), dtype=torch.bool, device=self.device)
        for m in exclude_mods:
            if m in self.image_mods:
                present[:, self.image_mods.index(m)] = False
        f = self.encode(batch, present)
        return f.flatten(2).transpose(1, 2)


def load_cnn_model(run_dir: str, device) -> CnnAutoencoder:
    import yaml
    from tokenizer.loadCosmosTokenizer import loadCosmosTokenizer
    from common import DATA_DIR
    with open(os.path.join(run_dir, "hparams.yaml")) as f:
        hp = yaml.unsafe_load(f) or {}
    if "used_modalities" not in hp:   # CnnAutoencoder does not log hyper-parameters itself; config.json has them
        import json
        hp = json.load(open(os.path.join(run_dir, "config.json")))["hparams"]
    mods = hp["used_modalities"]
    tok = loadCosmosTokenizer(tensorboard_logdir=DATA_DIR, network_name=".tokenizerCosmos8px", modality_names=mods, eval=True)
    model = CnnAutoencoder(hp, {m: MODALITY_INFO[m] for m in mods}, tok)
    ck = torch.load(os.path.join(run_dir, "checkpoints", "mae.ckpt"), map_location="cpu", weights_only=False)
    sd = {k: v for k, v in ck["state_dict"].items() if not k.startswith("tokenizers.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert all(k.startswith("tokenizers.") for k in missing), missing
    return model.to(device).eval()


if __name__ == "__main__":
    enc = ResNetEncoder(22)
    print("encoder params:", sum(p.numel() for p in enc.parameters()))
    dec = LightDecoder(132, {m: MODALITY_INFO[m]["vocabSize"] for m in ["titan", "iron", "aluminum", "calcium", "wac", "pyroxene", "brightness_temperature", "ibd1", "sc-pol", "op-pol", "plagioclase"]})
    print("decoder params:", sum(p.numel() for p in dec.parameters()))
    print(enc(torch.randn(2, 22, 128, 128)).shape)
