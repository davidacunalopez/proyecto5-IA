# resnet_base.py
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torchvision import models


class ResNet18Base(nn.Module):
    """
    Base de modelo tipo ResNet-18 siguiendo las primeras 3 'convoluciones'
    mencionadas en el enunciado:
      - conv1
      - conv2_x  -> layer1 en torchvision
      - conv3_x  -> layer2 en torchvision

    A partir de ahí, se agrega:
      - un Global Average Pooling
      - una cabeza de embedding configurable
      - una capa Fully Connected final para clasificación

    Esta clase NO es un LightningModule. Es un nn.Module puro que se puede
    reutilizar en:
      - Modelo A (scratch, entrenado desde cero con LightningModule)
      - Modelo B (distillation, como student en un esquema teacher–student)
    """

    def __init__(
        self,
        num_classes: int = 2,
        embedding_dim: int = 128,
        pretrained: bool = False,
        use_bn_in_head: bool = False,
        dropout_p: float = 0.0,
    ) -> None:
        """
        Args:
            num_classes: número de clases de salida (para logits).
            embedding_dim: tamaño del vector de embedding intermedio.
            pretrained: si True, carga pesos pre-entrenados en ImageNet
                        para el backbone ResNet-18.
            use_bn_in_head: si True, añade BatchNorm1d en la cabeza de embedding.
            dropout_p: probabilidad de dropout en la cabeza de embedding
                       (0.0 significa sin dropout).
        """
        super().__init__()

        # ------------------------------------------------------------------
        # 1) Cargamos una ResNet-18 de torchvision
        # ------------------------------------------------------------------
        base_resnet = models.resnet18(pretrained=pretrained)

        # En torchvision, la estructura relevante es:
        #   conv1 -> bn1 -> relu -> maxpool -> layer1 -> layer2 -> layer3 -> layer4 -> fc
        #
        # En el paper:
        #   conv1, conv2_x, conv3_x, conv4_x, conv5_x
        #
        # Aquí usamos hasta:
        #   conv1, layer1 (conv2_x), layer2 (conv3_x)
        # tal como pide el enunciado.

        # "Stem" inicial: conv1 + bn1 + relu + maxpool
        self.stem = nn.Sequential(
            base_resnet.conv1,
            base_resnet.bn1,
            base_resnet.relu,
            base_resnet.maxpool,
        )

        # Primeros 2 bloques residuales: conv2_x y conv3_x
        self.layer1 = base_resnet.layer1  # conv2_x
        self.layer2 = base_resnet.layer2  # conv3_x

        # Canal de salida después de layer2 en ResNet-18 es 128
        conv_out_channels = 128

        # ------------------------------------------------------------------
        # 2) Cabeza de embedding + clasificador "a gusto"
        # ------------------------------------------------------------------
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        head_layers = []
        head_layers.append(nn.Linear(conv_out_channels, embedding_dim))

        if use_bn_in_head:
            head_layers.append(nn.BatchNorm1d(embedding_dim))

        if dropout_p > 0.0:
            head_layers.append(nn.Dropout(p=dropout_p))

        head_layers.append(nn.ReLU(inplace=True))

        self.embedding_head = nn.Sequential(*head_layers)

        # Capa final de clasificación
        self.classifier = nn.Linear(embedding_dim, num_classes)

        # Guardamos algunos atributos útiles
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.conv_out_channels = conv_out_channels

    # ----------------------------------------------------------------------
    # Métodos de forward
    # ----------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward completo: imagen -> logits de clasificación.
        """
        emb = self.extract_embeddings(x)
        logits = self.classifier(emb)
        return logits

    def forward_conv_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Pasa la imagen solo por:
          stem -> layer1 -> layer2

        Devuelve un mapa de activaciones de tamaño (B, C, H, W) que corresponde
        a la salida de conv3_x (layer2).
        """
        x = self.stem(x)     # conv1 + bn1 + relu + maxpool
        x = self.layer1(x)   # conv2_x
        x = self.layer2(x)   # conv3_x
        return x

    def extract_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Devuelve el embedding compacto (B, embedding_dim), a partir de las
        features convolucionales de las primeras 3 "convoluciones".
        """
        x = self.forward_conv_features(x)
        x = self.avgpool(x)           # (B, C, 1, 1)
        x = torch.flatten(x, 1)       # (B, C)
        emb = self.embedding_head(x)  # (B, embedding_dim)
        
         # Normalización L2 (mejora Mahalanobis, PCA, t-SNE, DBSCAN)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        
        return emb


__all__ = ["ResNet18Base"]
