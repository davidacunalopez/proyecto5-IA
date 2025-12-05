# resnet_scratch.py
from __future__ import annotations

from typing import Tuple

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import Tensor

from .resnet_base import ResNet18Base


class ResNetScratchModule(pl.LightningModule):
    """
    Modelo A (teacher) del enunciado:
    - CNN basada en ResNet-18 usando SOLO las primeras 3 convoluciones:
        conv1, conv2_x (layer1), conv3_x (layer2)
      según la Figura 1 del paper.
    - A partir de ahí usa una cabeza de embedding + clasificador FC
      definida "a gusto" en ResNet18Base.
    - Se entrena DESDE CERO (pretrained=False), es decir, pesos aleatorios.

    Además:
    - Expone un vector de embeddings a partir de las capas convolucionales,
      que luego se usa para el detector de anomalías (Mahalanobis, PCA, t-SNE,
      DBSCAN, etc.).
    - Sus logits podrán ser usados como teacher en el modelo B (student).
    """

    def __init__(
        self,
        num_classes: int = 2,
        embedding_dim: int = 128,
        lr: float = 5e-4,
        weight_decay: float = 1e-5,
        use_bn_in_head: bool = False,
        dropout_p: float = 0.0,
    ) -> None:
        """
        Args:
            num_classes: número de clases de salida (normal / anomalía, etc.).
            embedding_dim: tamaño del embedding intermedio que sale de la cabeza.
            lr: learning rate para el optimizador.
            weight_decay: factor de regularización L2 (weight decay).
            use_bn_in_head: si True, añade BatchNorm1d en la cabeza de embedding.
            dropout_p: probabilidad de dropout en la cabeza de embedding.
        """
        super().__init__()

        # Guardamos hiperparámetros para que Lightning los registre
        self.save_hyperparameters()

        # ------------------------------------------------------------------
        # Backbone: estructura base ResNet-18 para las primeras 3 convoluciones
        # Entrenado DESDE CERO: pretrained=False  -> pesos aleatorios
        # ------------------------------------------------------------------
        self.backbone = ResNet18Base(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            pretrained=False,          # ⬅⬅⬅ modelo A "from scratch"
            use_bn_in_head=use_bn_in_head,
            dropout_p=dropout_p,
        )

    # ----------------------------------------------------------------------
    # Forward
    # ----------------------------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward estándar: imagen -> logits de clasificación.

        Este método se usa tanto en entrenamiento como cuando el modelo A
        actúa como teacher (produce logits para el student).
        """
        return self.backbone(x)

    # ----------------------------------------------------------------------
    # Pasos compartidos de entrenamiento / validación / test
    # ----------------------------------------------------------------------
    def _shared_step(
        self,
        batch: Tuple[Tensor, Tensor],
        stage: str,
    ) -> Tensor:
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)

        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()

        # Logs por época (coherente con el resto de modelos del proyecto)
        self.log(f"{stage}_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_acc",  acc,  prog_bar=True, on_step=False, on_epoch=True)

        return loss

    def training_step(self, batch: Tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._shared_step(batch, "val")

    def test_step(self, batch: Tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        return self._shared_step(batch, "test")

    # ----------------------------------------------------------------------
    # Optimizador
    # ----------------------------------------------------------------------
    def configure_optimizers(self):
        """
        Usamos Adam con lr y weight_decay definidos en los YAML (cfg.optim).
        """
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        return optimizer

    # ----------------------------------------------------------------------
    # Embeddings para detector de anomalías / distillation
    # ----------------------------------------------------------------------
    def extract_embeddings(self, x: Tensor) -> Tensor:
        """
        Devuelve el embedding compacto que sale de la parte convolucional +
        cabeza de embedding del modelo base.

        Este vector:
        - se usa para Mahalanobis, PCA, t-SNE, DBSCAN, etc.
        - también puede servir como representación "rica" para guiar al student
          en un esquema de distillation basado en features.
        """
        return self.backbone.extract_embeddings(x)
    
    def get_embeddings(self, x: Tensor) -> Tensor:
        """
        Alias estándar usado por callbacks y análisis.
        Devuelve los embeddings latentes del modelo.
        """
        return self.extract_embeddings(x)


    def extract_conv_features(self, x: Tensor) -> Tensor:
        """
        Devuelve SOLO las features convolucionales de conv1 + conv2_x + conv3_x
        (salida de layer2). Útil si en el futuro quisieras hacer distillation
        a nivel de mapas de activación.
        """
        return self.backbone.forward_conv_features(x)


__all__ = ["ResNetScratchModule"]
