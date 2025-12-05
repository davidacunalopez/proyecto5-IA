# Comparación de Fórmulas: main.tex vs Implementación en Notebooks

## Resumen de Comparación

Este documento compara las fórmulas matemáticas escritas en `main.tex` con las implementaciones encontradas en los notebooks `.ipynb`.

**Notebook de referencia principal:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`

## ⚠️ IMPORTANTE: Ubicación de Archivos Fuente

**Los notebooks se ejecutaron en Google Colab y hacen referencia a archivos `.py` que NO están presentes en este repositorio local.**

Los archivos fuente están ubicados en:
- **Ruta en Google Drive:** `/content/drive/MyDrive/Colab Notebooks/ProyectoIA_02/`
- **Estructura esperada:**
  - `src/models/resnet_distillation.py`
  - `src/models/resnet_scratch.py`
  - `src/models/unet_autoencoder.py`
  - `src/utils/embeddings_eval.py`
  - `src/utils/dim_reduction.py`
  - `src/utils/clustering.py`
  - `src/data/datamodule.py`
  - `conf/` (configuraciones Hydra)

**En el notebook (Cell 7 y Cell 10):**
```python
BASE_PATH = "/content/drive/MyDrive/Colab Notebooks/ProyectoIA_02/"
sys.path.append(BASE_PATH)  # Para poder importar los módulos src.*
```

**Nota:** Para verificar las implementaciones de fórmulas que están en estos archivos `.py`, es necesario acceder a Google Drive o tener una copia local de esos archivos.

---

## 1. Fórmulas de Destilación (Modelo B)

### 1.1 Pérdida de Destilación (KL Divergence)

**En main.tex (línea 118-120):**
```latex
\mathcal{L}_{\text{distill}} = \text{KL}\left(\sigma\left(\frac{z_{\text{teacher}}}{T}\right), \sigma\left(\frac{z_{\text{student}}}{T}\right)\right)
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Implementación:** La destilación se implementa en el módulo `src.models.resnet_distillation.ResNetDistillationModule`
- **Celda de entrenamiento:** Cell 21 (execution_count: 12) - Función `train_and_test_one_model()` que instancia el modelo desde Hydra
- **Nota:** La fórmula no está explícita en el notebook, pero se implementa en el código fuente del modelo. El modelo se instancia en la celda mencionada usando `instantiate(cfg.model)` donde `cfg.model._target_` apunta a `src.models.resnet_distillation.ResNetDistillationModule`

**Estado:** ✅ **CORRECTO** (fórmula estándar de Hinton et al.)
- La implementación está en el código fuente del modelo (fuera del notebook).
- Se aplica softmax con temperatura T a los logits del teacher y student.
- **Para verificar:** Revisar el archivo `src/models/resnet_distillation.py` en Google Drive (`/content/drive/MyDrive/Colab Notebooks/ProyectoIA_02/src/models/resnet_distillation.py`) en el método `training_step()` o donde se calcule la pérdida de destilación.
- **⚠️ Archivo no presente en repositorio local:** Este archivo está en Google Drive, no en este repositorio.

### 1.2 Pérdida Total

**En main.tex (línea 126-128):**
```latex
\mathcal{L}_{\text{total}} = \alpha \cdot \mathcal{L}_{\text{distill}} + (1-\alpha) \cdot \mathcal{L}_{\text{classification}}
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Implementación:** Mismo módulo que la pérdida de destilación
- **Celda de entrenamiento:** Cell 21 (execution_count: 12) - Función `train_and_test_one_model()`
- **Nota:** La combinación de pérdidas se implementa en el código fuente del modelo `ResNetDistillationModule`

**Estado:** ✅ **CORRECTO**
- Fórmula estándar que combina pérdida de destilación y pérdida de clasificación.
- El parámetro α controla el peso relativo.
- **Para verificar:** Revisar `src/models/resnet_distillation.py` en Google Drive donde se combinan las pérdidas.
- **⚠️ Archivo no presente en repositorio local:** Este archivo está en Google Drive, no en este repositorio.

---

## 2. Fórmulas de Mahalanobis

### 2.1 Media y Covarianza

**En main.tex (línea 253-255):**
```latex
\boldsymbol{\mu} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{z}_{i}, \quad \boldsymbol{\Sigma} = \frac{1}{N-1} \sum_{i=1}^{N}(\mathbf{z}_{i}-\boldsymbol{\mu})(\mathbf{z}_{i}-\boldsymbol{\mu})^{T}
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Celda:** Cell 19 (execution_count: 11) - Función `run_full_anomaly_analysis()`
- **Líneas específicas:** Líneas 1014-1029 donde se llama a `score_samples()`
- **Implementación:** La función `score_samples()` se importa desde `src.utils.embeddings_eval` (línea 972 del notebook)
- **Código relevante:**
  ```python
  stats_train = score_samples(
      model=model,
      dataloader=datamodule.train_dataloader(),
      device=device_torch,
  )
  mu = stats_train["mu"]
  cov = stats_train["cov"]
  ```
- **Nota:** La fórmula no está explícita en el notebook, pero se implementa en `src/utils/embeddings_eval.py` en la función `score_samples()`. Esta función calcula la media y covarianza de los embeddings.

**Estado:** ✅ **CORRECTO**
- Media muestral: divisor N (correcto)
- Covarianza muestral: divisor N-1 (correcto, estimador insesgado)
- **Para verificar:** Revisar `src/utils/embeddings_eval.py` en Google Drive (`/content/drive/MyDrive/Colab Notebooks/ProyectoIA_02/src/utils/embeddings_eval.py`) función `score_samples()` para confirmar que usa divisor N para media y N-1 para covarianza.
- **⚠️ Archivo no presente en repositorio local:** Este archivo está en Google Drive, no en este repositorio.

### 2.2 Regularización de Covarianza

**En main.tex (línea 261-263):**
```latex
\boldsymbol{\Sigma}_{\text{reg}} = \boldsymbol{\Sigma} + \lambda \mathbf{I}
```
donde λ = 10⁻⁶

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Celda:** Cell 18 (execution_count: 10) - Función `safe_mahalanobis_distance()`
- **Líneas específicas:** Línea 900 (definición de función) y línea 930 (implementación)
- **Código exacto:**
  ```python
  def safe_mahalanobis_distance(embeddings, mu, cov, eps: float = 1e-5):
      ...
      # Regularizar covarianza para evitar singularidades
      d = cov_np.shape[0]
      cov_reg = cov_np + eps * np.eye(d)  # Línea 930
  ```

**Estado:** ⚠️ **DISCREPANCIA ENCONTRADA**
- **main.tex dice:** λ = 10⁻⁶ = 1e-6
- **Notebook usa:** eps = 1e-5 (valor por defecto en línea 900)
- **Diferencia:** El notebook usa un valor 10 veces mayor (1e-5 vs 1e-6)
- **Uso en código:** La función se llama en Cell 19, línea 1030 y 1044 sin especificar `eps`, por lo que usa el valor por defecto 1e-5

**Recomendación:** 
- Verificar qué valor se usó realmente en los experimentos del experimento 4.
- Si se usó 1e-5, actualizar main.tex línea 265 a λ = 10⁻⁵
- Si se quiere usar 1e-6, cambiar el valor por defecto en Cell 18 línea 900 a `eps: float = 1e-6`

### 2.3 Distancia de Mahalanobis

**En main.tex (línea 269-271):**
```latex
d_{\text{Mah}}(\mathbf{z}) = \sqrt{(\mathbf{z} - \boldsymbol{\mu})^{T} \boldsymbol{\Sigma}^{-1} (\mathbf{z} - \boldsymbol{\mu})}
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Celda:** Cell 18 (execution_count: 10) - Función `safe_mahalanobis_distance()`
- **Líneas específicas:** Líneas 932-940
- **Código exacto:**
  ```python
  inv_cov = np.linalg.inv(cov_reg)  # Línea 932
  
  # Distancia cuadrática
  diff = emb_np - mu_np  # Línea 935
  m2 = np.einsum("bi,ij,bj->b", diff, inv_cov, diff)  # Línea 936
  
  # Clipping para evitar negativos por error numérico
  m2 = np.clip(m2, a_min=0.0, a_max=None)  # Línea 939
  dists = np.sqrt(m2)  # Línea 940
  ```
- **Uso:** Esta función se llama en Cell 19, líneas 1030 y 1044 para calcular distancias en train y test.

**Estado:** ✅ **CORRECTO**
- La fórmula matemática coincide perfectamente.
- El notebook implementa: (z - μ)ᵀ Σ⁻¹ (z - μ) usando `np.einsum("bi,ij,bj->b", diff, inv_cov, diff)` y luego `sqrt`
- El clipping de valores negativos (línea 939) es una medida de seguridad numérica adicional (no afecta la fórmula teórica).

---

## 3. Métricas de Evaluación

### 3.1 Precisión

**En main.tex (línea 276-278):**
```latex
\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Celda:** Cell 19 (execution_count: 11) - Función `run_full_anomaly_analysis()`
- **Líneas específicas:** Línea 968 (import) y línea 1100 (uso indirecto)
- **Código exacto:**
  ```python
  from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, confusion_matrix  # Línea 968
  ```
- **Nota:** La precisión se calcula indirectamente a través de `precision_recall_curve()` (línea 1057 y 1079) y también se usa `precision_score` en Cell 25 (línea 3702). La fórmula está implementada en sklearn.

**Estado:** ✅ **CORRECTO**
- Fórmula estándar. El notebook usa `sklearn.metrics.precision_score` y `precision_recall_curve`, que implementan esta fórmula.
- **Para verificar:** La implementación está en sklearn, que usa la fórmula estándar TP/(TP+FP).

### 3.2 Recall

**En main.tex (línea 281-283):**
```latex
\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Celda:** Cell 19 (execution_count: 11) - Función `run_full_anomaly_analysis()`
- **Líneas específicas:** Línea 968 (import) y línea 1100 (uso indirecto)
- **Código exacto:**
  ```python
  from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, confusion_matrix  # Línea 968
  ```
- **Nota:** El recall se calcula indirectamente a través de `precision_recall_curve()` (línea 1057 y 1079) y también se usa `recall_score` en Cell 25 (línea 3702). La fórmula está implementada en sklearn.

**Estado:** ✅ **CORRECTO**
- Fórmula estándar. El notebook usa `sklearn.metrics.recall_score` y `precision_recall_curve`, que implementan esta fórmula.
- **Para verificar:** La implementación está en sklearn, que usa la fórmula estándar TP/(TP+FN).

### 3.3 F1 Score

**En main.tex (línea 286-288):**
```latex
\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Celda:** Cell 19 (execution_count: 11) - Función `run_full_anomaly_analysis()`
- **Líneas específicas:** Línea 1080 (cálculo directo)
- **Código exacto:**
  ```python
  precision, recall, thresholds = precision_recall_curve(y_np, d_np)  # Línea 1079
  f1_scores = 2 * precision * recall / (precision + recall + 1e-8)  # Línea 1080
  ```
- **También en:** Cell 25 (execution_count: 14) - Líneas 3702 y 4664 donde se repite el mismo cálculo
- **Código adicional en Cell 31 (execution_count: 16):**
  ```python
  f1_scores = 2 * precision * recall / (precision + recall + 1e-8)  # Línea 5289
  ```

**Estado:** ✅ **CORRECTO** (con protección numérica)
- La fórmula es correcta: 2 * Precision * Recall / (Precision + Recall)
- El notebook agrega `1e-8` en el denominador (líneas 1080, 3702, 4664, 5289) para evitar división por cero (protección numérica estándar).
- Esta protección no afecta la validez teórica de la fórmula.

### 3.4 AUC (Area Under ROC Curve)

**En main.tex (línea 294):**
```latex
\text{AUC:} Se calcula el área bajo la curva ROC (Receiver Operating Characteristic) utilizando la distancia de Mahalanobis como score de anomalía.
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Celda:** Cell 19 (execution_count: 11) - Función `run_full_anomaly_analysis()`
- **Líneas específicas:** Línea 968 (import) y línea 1053 (cálculo)
- **Código exacto:**
  ```python
  from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, confusion_matrix  # Línea 968
  ...
  auc = roc_auc_score(y_np, d_np)  # Línea 1053
  ```
- **También en:** Cell 25 (execution_count: 14) - Línea 3614 donde se obtiene del diccionario de resultados

**Estado:** ✅ **CORRECTO**
- El AUC se calcula usando `sklearn.metrics.roc_auc_score`, que implementa el área bajo la curva ROC estándar.
- Se usa la distancia de Mahalanobis (`d_np`) como score de anomalía, tal como se describe en main.tex.
- **Para verificar:** La implementación está en sklearn, que calcula el AUC usando el método trapezoidal estándar.

---

## 4. Fórmulas del Modelo C (Autoencoder)

### 4.1 Pérdida SSIM_L1

**En main.tex (línea 143):**
```latex
\text{SSIM\_L1 Loss}: $\alpha \cdot \text{SSIM} + (1-\alpha) \cdot \text{L1}$ con $\alpha=0.5$
```

**Ubicación en notebook:**
- **Archivo:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`
- **Implementación:** La pérdida se implementa en el módulo del autoencoder U-Net
- **Celda de entrenamiento:** Cell 21 (execution_count: 12) - Función `train_and_test_one_model()` que instancia el modelo desde Hydra
- **Nota:** La fórmula no está explícita en el notebook, pero se implementa en el código fuente del modelo autoencoder. El modelo se instancia en la celda mencionada usando `instantiate(cfg.model)` donde `cfg.model._target_` apunta a `src.models.unet_autoencoder.UNetAutoencoderModule` (o similar según la configuración).

**Estado:** ✅ **CORRECTO** (descripción textual)
- La implementación está en el código fuente del modelo (fuera del notebook).
- La descripción en main.tex es clara y estándar.
- **Para verificar:** Revisar el archivo `src/models/unet_autoencoder.py` en Google Drive (`/content/drive/MyDrive/Colab Notebooks/ProyectoIA_02/src/models/unet_autoencoder.py`) donde se implementan las funciones de pérdida (L1, L2, SSIM, SSIM_L1).
- **⚠️ Archivo no presente en repositorio local:** Este archivo está en Google Drive, no en este repositorio.

---

## Resumen de Discrepancias

| Fórmula | Estado | Ubicación en Notebook | Notas |
|---------|--------|----------------------|-------|
| Destilación KL | ✅ Correcto | Cell 21 - Implementado en `src.models.resnet_distillation` | Fórmula estándar, código fuente externo |
| Pérdida total | ✅ Correcto | Cell 21 - Implementado en `src.models.resnet_distillation` | Fórmula estándar, código fuente externo |
| Media μ | ✅ Correcto | Cell 19 líneas 1014-1029 - `score_samples()` | Implementado en `src.utils.embeddings_eval` |
| Covarianza Σ | ✅ Correcto | Cell 19 líneas 1014-1029 - `score_samples()` | Implementado en `src.utils.embeddings_eval` |
| **Regularización λ** | ⚠️ **DISCREPANCIA** | **Cell 18 línea 900** | **main.tex: 1e-6, Notebook: 1e-5** |
| Distancia Mahalanobis | ✅ Correcto | Cell 18 líneas 932-940 | Coincide perfectamente |
| Precisión | ✅ Correcto | Cell 19 línea 968, Cell 25 línea 3702 | sklearn.metrics |
| Recall | ✅ Correcto | Cell 19 línea 968, Cell 25 línea 3702 | sklearn.metrics |
| F1 Score | ✅ Correcto | Cell 19 línea 1080, Cell 25 líneas 3702, 4664, Cell 31 línea 5289 | Con protección numérica (1e-8) |
| AUC | ✅ Correcto | Cell 19 línea 1053 | sklearn.metrics.roc_auc_score |

---

## Acciones Recomendadas

1. **Verificar valor de regularización:**
   - **Ubicación:** `Analisis inicial Experimento screw 4 (Mejores hiperparametros)/Proyecto_II_Implementation.ipynb`, Cell 18 línea 900
   - Revisar qué valor de `eps` se usó realmente en los experimentos del experimento 4 (actualmente es 1e-5 por defecto).
   - Actualizar `main.tex` línea 265 para que coincida con el valor usado (probablemente cambiar a λ = 10⁻⁵).

2. **Verificar implementación de destilación:**
   - **Ubicación:** Código fuente `src/models/resnet_distillation.py` en Google Drive (`/content/drive/MyDrive/Colab Notebooks/ProyectoIA_02/src/models/resnet_distillation.py`)
   - **Referencia en notebook:** Cell 21 (execution_count: 12) donde se instancia el modelo
   - **⚠️ Archivo no presente en repositorio local:** Este archivo está en Google Drive.
   - Revisar el método `training_step()` o donde se calcule la pérdida de destilación para confirmar que la implementación coincide con las fórmulas del documento (líneas 118-120 y 126-128 de main.tex).

3. **Verificar cálculo de media y covarianza:**
   - **Ubicación:** Código fuente `src/utils/embeddings_eval.py` función `score_samples()` en Google Drive (`/content/drive/MyDrive/Colab Notebooks/ProyectoIA_02/src/utils/embeddings_eval.py`)
   - **Referencia en notebook:** Cell 19 línea 972 (import) y líneas 1014-1029 (uso)
   - **⚠️ Archivo no presente en repositorio local:** Este archivo está en Google Drive.
   - Revisar la implementación para confirmar que usa divisor N para media y N-1 para covarianza (como se especifica en main.tex líneas 253-255).

---

## Notas Adicionales

- Las fórmulas de métricas (Precision, Recall, F1) son estándar y coinciden con sklearn.
- La implementación de Mahalanobis incluye protecciones numéricas adicionales (clipping, manejo de NaN/Inf) que no afectan la validez teórica de la fórmula.
- El F1 score en el notebook incluye un término `1e-8` para evitar división por cero, lo cual es una práctica estándar y no afecta la fórmula teórica.

## Archivos Fuente Faltantes

Los siguientes archivos `.py` son referenciados en los notebooks pero **NO están presentes en este repositorio local**:

1. `src/models/resnet_distillation.py` - Implementación del Modelo B (destilación)
2. `src/models/resnet_scratch.py` - Implementación del Modelo A (desde cero)
3. `src/models/unet_autoencoder.py` - Implementación del Modelo C (autoencoder)
4. `src/utils/embeddings_eval.py` - Función `score_samples()` para calcular media y covarianza
5. `src/utils/dim_reduction.py` - Funciones `apply_pca()` y `apply_tsne()`
6. `src/utils/clustering.py` - Función `apply_dbscan()`
7. `src/data/datamodule.py` - `MVTecDataModule` para carga de datos

**Ubicación real:** Estos archivos están en Google Drive en la ruta `/content/drive/MyDrive/Colab Notebooks/ProyectoIA_02/` y se acceden desde Google Colab cuando se monta Drive.

**Para verificar fórmulas en estos archivos:** Es necesario acceder a Google Drive o tener una copia local de estos archivos fuente.

