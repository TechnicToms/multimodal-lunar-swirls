import lightning as pl
from lightning.pytorch.loggers import TensorBoardLogger

import torch
import torch.optim as optim
import torchvision

from losses.perceptual_loss import PerceptualLoss

from tokenizer.cosmos_tokenizer.layers import Encoder, Decoder
from tokenizer.VectorQuantizer import VectorQuantizer

from data.mmAllLoader import mmAllSwirls
from data.transformations.transformation_dict import transformation_dict
from data.modalityInfo import MODALITY_INFO

from helpers.shading import lambert_shading

from typing import Dict, Union, Tuple
import matplotlib

import math
import os


class CosmosTokenizer(pl.LightningModule):
    def __init__(self, hparams: Dict[str, Union[str, int, float]]):
        super().__init__()
        for key in hparams.keys():
            self.hparams[key]=hparams[key]

        self.construct_model_configs()
        self.build_models()

        self.l1_loss = torch.nn.L1Loss()
        self.perceptual_loss = PerceptualLoss(num_features_layer_vgg=30).eval()

    def construct_model_configs(self):
        self.img_size = MODALITY_INFO[self.hparams["modality"]]["img_size"]
        self.image_channels = MODALITY_INFO[self.hparams["modality"]]["in_channels"]
        self.patch_size = MODALITY_INFO[self.hparams["modality"]]["patchSize"]
        self.embedding_dim = MODALITY_INFO[self.hparams["modality"]]["embed_dim"]
        self.vocab_size = MODALITY_INFO[self.hparams["modality"]]["vocabSize"]

        self.encoder_config = {'in_channels': self.image_channels, 'channels': self.hparams["layer_channels"], 'channels_mult': self.hparams["channels_mult"], 'num_res_blocks': self.hparams["num_res_blocks"], 'attn_resolutions': self.hparams["attn_resolutions"], 'dropout': self.hparams["dropout"], 'resolution': self.img_size, 'z_channels': self.embedding_dim, 'spatial_compression': self.hparams["spatial_compression"], "patch_size": self.patch_size}
        self.decoder_config = {'out_channels': self.image_channels, 'channels': self.hparams["layer_channels"], 'channels_mult': self.hparams["channels_mult"], 'num_res_blocks': self.hparams["num_res_blocks"], 'attn_resolutions': self.hparams["attn_resolutions"], 'dropout': self.hparams["dropout"], 'resolution': self.img_size, 'z_channels': self.embedding_dim, 'spatial_compression': self.hparams["spatial_compression"], "patch_size": self.patch_size}
        self.vq_config = {'embedding_dim': self.embedding_dim, 'num_embeddings': self.vocab_size, 'use_ema': self.hparams["use_ema"], 'decay': 0.99, 'epsilon': 1e-5}

        # self.hparams["encoder_config"] = self.encoder_config
        # self.hparams["decoder_config"] = self.decoder_config
        # self.hparams["vq_config"] = self.vq_config

    def build_models(self):
        self.encoder = Encoder(**self.encoder_config)
        self.decoder = Decoder(**self.decoder_config)
        self.vq = VectorQuantizer(**self.vq_config)

    def on_fit_start(self):
        self.logger.log_hyperparams(self.hparams)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_encoder = self.encoder(x)
        (quantized_z, dictionary_loss, commitment_loss, tokens) = self.vq(z_encoder)
        x_hat = self.decoder(quantized_z)
        return x_hat, dictionary_loss, commitment_loss, tokens
    
    @torch.no_grad()
    def tokenize(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize the input tensor and return the quantized tensor and the tokens.

        Args:
            x (torch.Tensor): Input tensor to tokenize (e.g. an image).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Tuple containing the quantized tensor and the tokens.
        """
        z_encoder = self.encoder(x)
        (quantized_z, dictionary_loss, commitment_loss, tokens) = self.vq(z_encoder)
        return tokens
    
    @torch.no_grad()
    def detokenize(self, tokens: torch.Tensor) -> torch.Tensor:
        """Detokenize the tokens and return the reconstructed tensor.

        Args:
            tokens (torch.Tensor): Tokens to detokenize.

        Returns:
            torch.Tensor: Reconstructed tensor.
        """
        z_quantized: torch.Tensor = self.vq.e_i_ts[:, tokens]    # Shape (embed_dim, batch_size, num_tokens)
        embed_dim, batch_size, num_tokens = z_quantized.shape
        z_quantized = z_quantized.permute(1, 0, 2).reshape(batch_size, embed_dim, int(math.sqrt(num_tokens)), int(math.sqrt(num_tokens)))
        x_recon = self.decoder(z_quantized)
        return x_recon
    
    def training_step(self, batch: Dict[str, Dict[str, torch.Tensor]], batch_idx) -> torch.Tensor:
        input_x = batch[self.hparams["modality"]]["tensor"]
        input_x = input_x.to(torch.float)

        x_hat, dictionary_loss, commitment_loss, tokens = self(input_x)

        L1loss: torch.Tensor = self.l1_loss(x_hat, input_x)
        PerceptLoss = self.perceptual_loss(x_hat, input_x)
        loss: torch.Tensor = L1loss + commitment_loss + PerceptLoss

        # Log all metrics and values
        self.log('train_loss', loss.item(), logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log('train_l1_loss', L1loss.item(), logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log('train_commitment_loss', commitment_loss.item(), logger=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log('train_perceptual_loss', PerceptLoss.item(), logger=True, on_step=True, on_epoch=True, sync_dist=True)
        # Log images
        if batch_idx % 400 == 0:
            self.__log_image_pair(input_x, x_hat, "train")

        return loss
    
    def validation_step(self, batch: Dict[str, Dict[str, torch.Tensor]], batch_idx):
        input_x = batch[self.hparams["modality"]]["tensor"]
        input_x = input_x.to(torch.float)

        x_hat, dictionary_loss, commitment_loss, tokens = self(input_x)

        L1loss: torch.Tensor = self.l1_loss(x_hat, input_x)
        PerceptLoss: torch.Tensor = self.perceptual_loss(x_hat, input_x)
        val_loss: torch.Tensor = L1loss + commitment_loss + PerceptLoss

        # Log all metrics and values
        self.log('val_loss', val_loss.item(), logger=True, sync_dist=True)
        self.log('val_l1_loss', L1loss.item(), logger=True, sync_dist=True)
        self.log('val_commitment_loss', commitment_loss.item(), logger=True, sync_dist=True)
        self.log('val_perceptual_loss', PerceptLoss.item(), logger=True, sync_dist=True)

        return val_loss
    
    def test_step(self, batch: Dict[str, Dict[str, torch.Tensor]], batch_idx):
        input_x = batch[self.hparams["modality"]]["tensor"]
        input_x = input_x.to(torch.float)

        x_hat, dictionary_loss, commitment_loss, tokens = self(input_x)

        L1loss: torch.Tensor = self.l1_loss(x_hat, input_x)
        PerceptLoss: torch.Tensor = self.perceptual_loss(x_hat, input_x)
        test_loss: torch.Tensor = L1loss + commitment_loss + PerceptLoss

        # Log all metrics and values
        self.log('test_loss', test_loss.item(), logger=True, sync_dist=True)
        self.log('test_l1_loss', L1loss.item(), logger=True, sync_dist=True)
        self.log('test_commitment_loss', commitment_loss.item(), logger=True, sync_dist=True)
        self.log('test_perceptual_loss', PerceptLoss.item(), logger=True, sync_dist=True)
        self.__log_image_pair(input_x, x_hat, "test")

        return test_loss

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=1e-3, weight_decay=1e-5)
        return optimizer

    def __log_image_pair(self, x: torch.Tensor, x_hat: torch.Tensor, logging_name: str):
        """Log the original and reconstructed image to tensorboard.

        Args:
            x (torch.Tensor): Original image tensor.
            x_hat (torch.Tensor): Reconstructed image tensor.
            logging_name (str): Name to use for logging the images.
        """
        local_tensorboard = self.logger.experiment
        viridisColorMap = matplotlib.colormaps.get_cmap("viridis")
        grayColorMap = matplotlib.colormaps.get_cmap("gray")
        terrainColorMap = matplotlib.colormaps.get_cmap("terrain")
        temperatureColorMap = matplotlib.colormaps.get_cmap("magma")

        # Transform back to ogirinal scale
        if "mean" in self.hparams.keys() and "std" in self.hparams.keys():
            if x.shape[1] > 1:
                x       = x * self.hparams["std"][None, :, None, None].to(x.device) + self.hparams["mean"][None, :, None, None].to(x.device)
                x_hat   = x_hat * self.hparams["std"][None, :, None, None].to(x.device) + self.hparams["mean"][None, :, None, None].to(x.device)
            else:
                x       = x * self.hparams["std"] + self.hparams["mean"]
                x_hat   = x_hat * self.hparams["std"] + self.hparams["mean"]


        if self.hparams["modality"] == "wac":
            # WAC GRAYSCALE IMAGE
            norm_recon_img: torch.Tensor = x_hat[0, 0, ...] / x_hat[0, 0, ...].max() * 0.7
            norm_input_img: torch.Tensor = x[0, 0, ...]  / x[0, 0, ...].max() * 0.7
            reconstructed_img = grayColorMap(norm_recon_img.detach().cpu())
            input_img = grayColorMap(norm_input_img.detach().cpu())
        elif self.hparams["modality"] == "dem":
            # DEM IMAGE DO LAMBERT SHADING
            norm_recon_img: torch.Tensor = (x_hat[0, 0, ...] - x_hat[0, 0, ...].min()) / (x_hat[0, 0, ...].max() - x_hat[0, 0, ...].min())
            norm_input_img: torch.Tensor = (x[0, 0, ...] - x[0, 0, ...].min()) / (x[0, 0, ...].max() - x[0, 0, ...].min())
            
            # Apply lambert shading
            shaded_recon = lambert_shading(norm_recon_img, L=torch.tensor([1.0, 0.0, 0.25]))
            shaded_input = lambert_shading(norm_input_img, L=torch.tensor([1.0, 0.0, 0.25]))
            shaded_recon_norm = (shaded_recon - shaded_recon.min()) / (shaded_recon.max() - shaded_recon.min()) * 0.2 + 0.8
            shaded_input_norm = (shaded_input - shaded_input.min()) / (shaded_input.max() - shaded_input.min()) * 0.2 + 0.8

            # Apply color map
            reconstructed_img = torch.from_numpy(terrainColorMap(norm_recon_img.detach().cpu())).to(self.device)
            input_img = torch.from_numpy(terrainColorMap(norm_input_img.detach().cpu())).to(self.device)

            # Apply shading to RGB channels
            reconstructed_img[:, :, 0:3] = reconstructed_img[:, :, 0:3] * shaded_recon_norm[:, :, None].to(self.device)
            input_img[:, :, 0:3] = input_img[:, :, 0:3] * shaded_input_norm[:, :, None].to(self.device)

        elif self.hparams["modality"] == "brightness_temperature":
            # BRIGHTNESS TEMPERATURE IMAGE
            norm_recon_img: torch.Tensor = (x_hat[0, 0, ...] - x_hat[0, 0, ...].min()) / (x_hat[0, 0, ...].max() - x_hat[0, 0, ...].min())
            norm_input_img: torch.Tensor = (x[0, 0, ...] - x[0, 0, ...].min()) / (x[0, 0, ...].max() - x[0, 0, ...].min())
            reconstructed_img = temperatureColorMap(norm_recon_img.detach().cpu())
            input_img = temperatureColorMap(norm_input_img.detach().cpu())
        elif self.hparams["modality"] == "stokes":
            # STOKES IMAGE
            norm_recon_img: torch.Tensor = (x_hat[0, ...] - torch.amin(x_hat[0, ...], dim=(1, 2))[:, None, None]) / (torch.amax(x_hat[0, ...], dim=(1, 2))[:, None, None] - torch.amin(x_hat[0, ...], dim=(1, 2))[:, None, None])
            norm_input_img: torch.Tensor = (x[0, ...] - torch.amin(x[0, ...], dim=(1, 2))[:, None, None]) / (torch.amax(x[0, ...], dim=(1, 2))[:, None, None] - torch.amin(x[0, ...], dim=(1, 2))[:, None, None])
            reconstructed_img = norm_recon_img[(0, 2, 3), ...].detach().cpu().permute(1, 2, 0)
            input_img = norm_input_img[(0, 2, 3), ...].detach().cpu().permute(1, 2, 0)
        else:
            # SOMETHING ELSE
            norm_recon_img: torch.Tensor = (x_hat[0, 0, ...] - x_hat[0, 0, ...].min()) / (x_hat[0, 0, ...].max() - x_hat[0, 0, ...].min())
            norm_input_img: torch.Tensor = (x[0, 0, ...] - x[0, 0, ...].min()) / (x[0, 0, ...].max() - x[0, 0, ...].min())
            reconstructed_img = viridisColorMap(norm_recon_img.detach().cpu())
            input_img = viridisColorMap(norm_input_img.detach().cpu())
        
        local_tensorboard.add_image(f'{logging_name}_img_recon', reconstructed_img[:, :, 0:3], global_step=self.global_step, dataformats="HWC")
        local_tensorboard.add_image(f'{logging_name}_img_orig', input_img[:, :, 0:3], global_step=self.global_step, dataformats="HWC")


if __name__ == '__main__':
    # torch.set_float32_matmul_precision('high')
    # torch.multiprocessing.set_sharing_strategy('file_system')

    all_possible_modalities = list(MODALITY_INFO.keys())
    remove_mod = os.listdir("tb_logs/tokenizerCosmos")   # Already trained
    all_possible_modalities = [mod for mod in all_possible_modalities if mod not in remove_mod]
    for i, c_mod in enumerate(all_possible_modalities):
        hparams = {
            # Dataset parameters
            "root": "/home/tsa/lunar-data/swirl-correlations",
            "stride": 16,
            "modality": c_mod,              # Modality to use for training, e.g. "wac", "dem", "brightness_temperature", "stokes"
            
            # Model related
            ## Cosmos model
            "layer_channels": 32,           # Number of channels in the first layer of the encoder and decoder
            "num_res_blocks": 2,            # Number of residual blocks in the encoder and decoder
            "dropout": 0.1,                 # Dropout rate
            "spatial_compression": 4,       # Spatial compression factor
            "channels_mult": [1, 2],        # Multiplier for the number of channels in each layer
            "attn_resolutions": [2, 4],     # Resolutions at which to use self-attention
            ## VQ-VAE model
            "use_ema": True,                # Wether to use the Exponential Moving Average for the encoder

            # training related
            "num_epochs": 200,              # Number of epochs to train for   
            "batch_size": 128,
            "num_workers": 4,
        }
        
        current_mod_info = {hparams["modality"]: MODALITY_INFO[hparams["modality"]]}
        
        transformation_single_mod = {cID: {hparams["modality"]: mod_dict[hparams["modality"]]} for cID, mod_dict in transformation_dict.items()}
        random_id = next(iter(transformation_single_mod.keys()))
        if isinstance(transformation_single_mod[random_id][hparams["modality"]], torchvision.transforms.Normalize):
            if transformation_single_mod[random_id][hparams["modality"]].mean.numel() > 1:
                hparams['mean'] = transformation_single_mod[random_id][hparams["modality"]].mean
                hparams['std'] = transformation_single_mod[random_id][hparams["modality"]].std
            else:
                hparams['mean'] = float(transformation_single_mod[random_id][hparams["modality"]].mean)
                hparams['std'] = float(transformation_single_mod[random_id][hparams["modality"]].std)
        
        dataModule = mmAllSwirls(data_dir=hparams["root"], modality_info=current_mod_info, batch_size=hparams["batch_size"], 
                                img_size=MODALITY_INFO[hparams["modality"]]["img_size"], stride=hparams["stride"], num_workers=hparams["num_workers"],
                                transform=transformation_single_mod)
        
        model = CosmosTokenizer(hparams=hparams)
        
        logger = TensorBoardLogger("tb_logs", name="tokenizerCosmos", version=hparams["modality"])
        trainer = pl.Trainer(accelerator='gpu', max_epochs=hparams["num_epochs"], strategy="ddp", logger=logger, enable_checkpointing=True, devices=1)
        # Train the model
        trainer.fit(model, dataModule)
        # Test the model
        trainer.test(model, dataModule)
    
    print('finished!')