# Classificação Inteligente de Sementes de Soja

Sistema completo de classificação de imagens utilizando **features handcrafted** e **deep learning**, com avaliação por **10-Fold Cross-Validation** e **ensemble de votação majoritária**.

---

## Visão Geral

O projeto realiza a classificação automática de imagens de sementes de soja a partir do dataset [Soyabean Seeds (Kaggle)](https://www.kaggle.com/datasets/warcoder/soyabean-seeds). Combina descritores clássicos de visão computacional com embeddings de redes neurais profundas pré-treinadas, avalia múltiplos classificadores e consolida os resultados em um ensemble.

---

## Estrutura do Notebook

| Seção | Descrição |
|---|---|
| 1. Instalação e Imports | Instalação de dependências e importação das bibliotecas |
| 2. Configuração de Execução | Parâmetros globais do experimento (ver abaixo) |
| 3. Carregamento do Dataset | Download via `kagglehub` e exploração inicial |
| 4. Features Handcrafted | Extração de HSV histogram, LBP, HOG e momentos de cor |
| 5. Features Deep Learning | Extração de embeddings com modelos pré-treinados via `timm` / HuggingFace |
| 6. Definição dos Classificadores | 10 classificadores com grades de hiperparâmetros |
| 7. Avaliação 10-Fold CV | GridSearchCV dentro de cada fold |
| 8. Ensemble Estático | Votação majoritária sobre todos os classificadores e feature sets |
| 9. Resultados e Visualizações | Tabela comparativa, matrizes de confusão e gráfico de barras |
| 10. Relatório Final | Resumo consolidado do experimento |

---

## Configuração de Execução Parcial

As variáveis abaixo (seção 2 do notebook) controlam o comportamento do experimento:

| Variável | Padrão | Descrição |
|---|---|---|
| `MAX_SAMPLES_PER_CLASS` | `None` | Limite de imagens por classe. `None` usa o dataset completo; um inteiro (ex.: `100`) restringe a amostragem por classe - útil para testes rápidos. |
| `SKIP_FEATURE_EXTRACTION` | `False` | Se `True`, carrega features já extraídas do diretório de cache em vez de reprocessar as imagens. |
| `FEATURES_SAVE_DIR` | `./features_cache` | Diretório onde os CSVs de features são salvos/lidos. |
| `USE_DEEP_FEATURES` | `True` | Se `False`, executa apenas com features handcrafted (mais rápido). |
| `DEEP_MODEL_NAME` | `"resnet50"` | Modelo de extração de features deep. Opções: `"resnet50"`, `"efficientnet_b0"`, `"ViT_base"`. |
| `N_JOBS` | `-1` | Paralelismo dos classificadores scikit-learn (`-1` = todos os núcleos). |

> **Dica de uso rápido:** defina `MAX_SAMPLES_PER_CLASS = 50` e `USE_DEEP_FEATURES = False` para validar o pipeline inteiro em poucos minutos. Para rodar com cache, execute uma vez completo e, nas seguintes, ative `SKIP_FEATURE_EXTRACTION = True`.

---

## Features Extraídas

### Handcrafted
- **Histograma HSV** - 96 features (32 bins × 3 canais)
- **LBP** (Local Binary Pattern, uniform, P=24, R=3) - 26 features
- **HOG** (Histogram of Oriented Gradients, 128×128, 16×16 px/cell) - dimensão variável
- **Momentos de cor RGB** (média, desvio-padrão, skewness por canal) - 9 features

### Deep Learning
Embeddings extraídos da penúltima camada de modelos pré-treinados no ImageNet:
- `resnet50` - 2048 dims
- `efficientnet_b0` - 1280 dims
- `ViT_base` (google/vit-base-patch16-224-in21k) - 768 dims

---

## Classificadores

| Nome | Tipo | Escalonamento |
|---|---|---|
| `KNN` | K-Nearest Neighbors | Sim |
| `DT` | Decision Tree | Não |
| `SVM_RBF` | SVM com kernel RBF | Sim |
| `SVM_Linear` | SVM com kernel Linear | Sim |
| `MLP` | Rede Neural (MLP) | Sim |
| `RF` | Random Forest | Não |
| `ExtraTrees` | Extra Trees | Não |
| `GradientBoosting` | Gradient Boosting | Não |
| `Bagging_DT` | Bagging com Decision Tree | Não |
| `Bagging_KNN` | Bagging com KNN | Sim |

Classificadores que requerem escalonamento (`KNN`, `SVM_RBF`, `SVM_Linear`, `MLP`, `Bagging_KNN`) passam por `StandardScaler` dentro de cada fold.

Hiperparâmetros são selecionados via **GridSearchCV (5-fold interno)** otimizando `f1_weighted`.

---

## Avaliação

- **10-Fold Stratified Cross-Validation** - garante proporção de classes igual em cada fold.
- Métricas reportadas por classificador: **Acurácia média ± desvio** e **F1-score weighted médio ± desvio**.
- **Ensemble de votação majoritária** agrega as predições de todos os classificadores e feature sets.

---

## Dependências

```bash
pip install kagglehub scikit-learn scikit-image opencv-python timm torch torchvision pillow tqdm pandas matplotlib seaborn transformers
```

Requer Python 3.8+ e, opcionalmente, GPU com CUDA para acelerar a extração de features deep.

---

## Dataset

- **Nome:** Soyabean Seeds
- **Fonte:** [Kaggle - warcoder/soyabean-seeds](https://www.kaggle.com/datasets/warcoder/soyabean-seeds)
- **Download:** automático via `kagglehub.dataset_download("warcoder/soyabean-seeds")`
