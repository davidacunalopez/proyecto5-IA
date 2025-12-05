# resnet_distillation.py
from __future__ import annotations

from typing import Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import Tensor

from .resnet_base import ResNet18Base
from .resnet_scratch import ResNetScratchModule  # solo para type-hint / contexto


class ResNetDistillationModule(pl.LightningModule):
    """
    Modelo B (student) del enunciado.

    - Usa la misma estructura base que el modelo A:
        ResNet-18 recortada a conv1, conv2_x (layer1), conv3_x (layer2)
      + cabeza de embedding + clasificador FC (definida en ResNet18Base).

    - Se entrena siguiendo un esquema de distilación teacher–student:
        * El modelo A (ResNetScratchModule) actúa como teacher.
        * Este modelo B actúa como student.
        * El student aprende tanto de las etiquetas verdaderas (y)
          como de las salidas del teacher (logits del modelo A).

    - Expone un vector de embeddings a partir de las capas
      convolucionales (vía ResNet18Base.extract_embeddings),
      que luego se usa para diseñar el detector de anomalías.
    """

    def __init__(
        self,
        num_classes: int = 2,
        embedding_dim: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        use_bn_in_head: bool = False,
        dropout_p: float = 0.0,
        alpha: float = 0.5,
        temperature: float = 4.0,
    ) -> None:
        """
        Args:
            num_classes: número de clases de salida.
            embedding_dim: tamaño del embedding intermedio.
            lr: learning rate del optimizador.
            weight_decay: factor de regularización L2.
            use_bn_in_head: si True, usa BatchNorm1d en la cabeza de embedding.
            dropout_p: probabilidad de dropout en la cabeza de embedding.
            alpha: peso de la parte de distillation (KL) frente a la CE normal.
            temperature: temperatura usada para suavizar logits del teacher.
        """
        super().__init__()

        # Registramos hiperparámetros (excepto el teacher, que se setea aparte)
        self.save_hyperparameters(ignore=["teacher"])

        # ------------------------------------------------------------------
        # Student: ResNet-18 base recortada + cabeza propia
        # Entrenado DESDE CERO (pretrained=False).
        # ------------------------------------------------------------------
        self.student = ResNet18Base(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            pretrained=False,          # student parte con pesos aleatorios
            use_bn_in_head=use_bn_in_head,
            dropout_p=dropout_p,
        )

        # Teacher: se asigna luego con set_teacher() desde el notebook,
        # usando un modelo A ya entrenado (ResNetScratchModule).
        self.teacher: Optional[pl.LightningModule] = None

    # ----------------------------------------------------------------------
    # Método para registrar el teacher (modelo A) desde fuera
    # ----------------------------------------------------------------------
    def set_teacher(self, teacher: pl.LightningModule) -> None:
        """
        Registra el teacher (modelo A) y congela sus pesos.

        Debes llamar a este método DESPUÉS de entrenar el modelo A, por ejemplo:
            teacher_model = ResNetScratchModule(...)
            ... entrenar teacher ...
            student_model = ResNetDistillationModule(...)
            student_model.set_teacher(teacher_model)
        """
        self.teacher = teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    # ----------------------------------------------------------------------
    # Forward: logits del STUDENT
    # ----------------------------------------------------------------------
    def forward(self, x: Tensor) -> Tensor:
        """
        Forward estándar del student: imagen -> logits de clasificación.
        """
        return self.student(x)

    # ----------------------------------------------------------------------
    # Pérdida de distillation (teacher–student) + CE
    # ----------------------------------------------------------------------
    def _distillation_loss(
        self,
        student_logits: Tensor,
        teacher_logits: Tensor,
        targets: Tensor,
    ) -> Tensor:
        """
        Combina:
          - distillation loss (KL) entre teacher y student,
          - cross-entropy con las etiquetas verdaderas.

        El teacher aporta "conocimiento suave" sobre la distribución de clases,
        mientras que CE asegura que el student respete las etiquetas correctas.
        """
        T = self.hparams.temperature
        alpha = self.hparams.alpha

        # Distribuciones suavizadas del teacher
        with torch.no_grad():
            teacher_probs = F.softmax(teacher_logits / T, dim=1)

        # Student en log-probs suavizados
        student_log_probs = F.log_softmax(student_logits / T, dim=1)

        # KL(teacher || student)
        kl = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="batchmean",
            log_target=False,
        ) * (T ** 2)

        # Cross-entropy estándar con las etiquetas verdaderas
        ce = F.cross_entropy(student_logits, targets)

        # Combinación lineal
        return alpha * kl + (1.0 - alpha) * ce

    # ----------------------------------------------------------------------
    # Paso compartido train/val/test
    # ----------------------------------------------------------------------
    def _shared_step(
        self,
        batch: Tuple[Tensor, Tensor],
        stage: str,
    ) -> Tensor:
        x, y = batch

        if self.teacher is None and stage == "train":
            raise RuntimeError(
                "Teacher no asignado. Llama a `set_teacher(teacher_model)` "
                "antes de entrenar el modelo de distillation."
            )

        # Logits del student
        student_logits = self(x)

        if stage == "train" and self.teacher is not None:
            # Logits del teacher (modelo A) – no se gradúa
            with torch.no_grad():
                teacher_logits = self.teacher(x)

            loss = self._distillation_loss(student_logits, teacher_logits, y)
        else:
            # En valid/test usamos solo CE estándar
            loss = F.cross_entropy(student_logits, y)

        preds = torch.argmax(student_logits, dim=1)
        acc = (preds == y).float().mean()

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
        Solo optimizamos los parámetros del STUDENT.
        """
        optimizer = torch.optim.Adam(
            self.student.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        return optimizer

    # ----------------------------------------------------------------------
    # Embeddings y features convolucionales (para anomalías y análisis)
    # ----------------------------------------------------------------------
    def extract_embeddings(self, x: Tensor) -> Tensor:
        """
        Devuelve el embedding compacto del STUDENT, a partir de:
          conv1 + conv2_x + conv3_x + cabeza de embedding.

        Este vector se usa para:
          - Mahalanobis
          - PCA / t-SNE
          - DBSCAN
          - Comparar qué tan buenos son los embeddings del modelo B vs modelo A.
        """
        return self.student.extract_embeddings(x)
        
    def get_embeddings(self, x: Tensor) -> Tensor:
        """
        Alias estándar usado por callbacks y análisis.
        Devuelve los embeddings latentes del modelo.
        """
        return self.extract_embeddings(x)


    def extract_conv_features(self, x: Tensor) -> Tensor:
        """
        Devuelve SOLO las features convolucionales del STUDENT hasta conv3_x.
        Útil si en el futuro quieres hacer distillation también a nivel
        de mapas de activación (features).
        """
        return self.student.forward_conv_features(x)


__all__ = ["ResNetDistillationModule"]
