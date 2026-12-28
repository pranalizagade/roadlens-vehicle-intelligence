# RoadLens
## AI-Powered Vehicle Intelligence & Dataset Auditing

RoadLens is an end-to-end AI/ML project that brings together automated image collection, zero-shot object detection, custom deep-learning model development, experiment tracking, and LLM-powered dataset analysis.

The pipeline uses computer vision to build and annotate a vehicle image dataset, PyTorch to train a custom vehicle classification model, and Retrieval-Augmented Generation (RAG) to make dataset and training information accessible through natural-language queries.

## Project Overview

RoadLens explores how multiple AI/ML components can work together in a practical computer vision workflow.

The system includes:

- Automated vehicle image collection using Playwright.
- Zero-shot object detection and annotation using Grounding DINO.
- COCO-format annotation generation and bounding-box visualization.
- Custom PyTorch dataset and image preprocessing pipeline.
- VehicleResNet, a residual CNN trained from random initialization.
- Model evaluation and TensorBoard experiment tracking.
- ChromaDB-based vector storage and semantic retrieval.
- Groq-powered LLM dataset auditing.
- A Streamlit dashboard for exploring the pipeline.

The project focuses on five vehicle categories:

- Car
- Motorcycle
- Bus
- Truck
- Bicycle

## System Architecture

```text
       AUTOMATED IMAGE COLLECTION
                Playwright
                    |
                    v
             VEHICLE IMAGES
                    |
                    v
             GROUNDING DINO
            Zero-Shot Detection
                    |
                    v
            COCO ANNOTATIONS
                    |
             DATASET PROCESSING
                    |
                    v
              CUSTOM DATASET
                    |
                    v
             VehicleResNet
           PyTorch CNN Classifier
                    |
                    v
             MODEL EVALUATION
                    |
                    v
              TENSORBOARD
           Experiment Tracking

                    |
                    v
             DATASET AUDITOR
                    |
             +------+------+
             |             |
          ChromaDB       Groq LLM
        Vector Search   LLM Inference
             |             |
             +------+------+
                    |
                    v
            STREAMLIT DASHBOARD
```

## Dataset

The custom vehicle dataset contains:

| Metric | Value |
|---|---:|
| Images collected | 150 |
| Annotations | 253 |
| Vehicle categories | 5 |
| Annotation format | COCO JSON |

### Annotation distribution

| Vehicle category | Annotations |
|---|---:|
| Car | 64 |
| Motorcycle | 58 |
| Bus | 31 |
| Truck | 42 |
| Bicycle | 58 |
| **Total** | **253** |

The annotation data stores image metadata, category information, and bounding-box coordinates in COCO format.

## Computer Vision: Grounding DINO

Grounding DINO is used for text-prompt-based, zero-shot object detection.

The annotation workflow:

1. Loads collected vehicle images.
2. Applies text prompts for the target vehicle categories.
3. Runs zero-shot object detection.
4. Extracts bounding-box predictions.
5. Generates COCO-format annotations.
6. Produces visualizations for annotation inspection.

Grounding DINO handles object detection and annotation. The custom CNN described below performs classification on annotated vehicle image crops. These are separate tasks.

## Deep Learning: VehicleResNet

A custom residual convolutional neural network was implemented using PyTorch and trained from random initialization, without a pretrained backbone.

The model classifies vehicle image crops into five categories.

### Architecture

| Component | Configuration |
|---|---|
| Input | 3-channel RGB |
| Input resolution | 128 × 128 |
| Stem | 3 → 32 channels |
| Residual layer 1 | 32 channels |
| Residual layer 2 | 64 channels |
| Residual layer 3 | 128 channels |
| Pooling | Adaptive Average Pooling |
| Classifier | 128 → 64 → 5 |
| Dropout | 0.35 and 0.20 |
| Trainable parameters | 703,909 |
| Output classes | 5 |

### Training configuration

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Weight decay | 0.0001 |
| Batch size | 4 |
| Maximum epochs | 20 |
| Loss | Cross Entropy with label smoothing |
| Scheduler | ReduceLROnPlateau |
| Early stopping patience | 6 |
| Random seed | 42 |

The training pipeline includes image-level train/validation splitting, image augmentation, checkpoint selection, and validation evaluation.

### Model artifacts

- `model.pt` — best validation-loss checkpoint.
- `checkpoints/best_model.pt` — best validation-loss checkpoint.
- `checkpoints/best_accuracy_model.pt` — best validation-accuracy checkpoint.
- `checkpoints/class_mapping.json` — class mapping.
- `metrics.json` — epoch-wise training history.
- `evaluation_results.json` — validation evaluation results.

Evaluation results are based on the best validation-loss checkpoint. They are validation metrics, not independent test-set results.

## Experiment Tracking: TensorBoard

TensorBoard is integrated into the training workflow to monitor:

- Training loss
- Validation loss
- Training accuracy
- Validation accuracy
- Learning rate

Launch TensorBoard with:

```bash
tensorboard --logdir runs/vehicle_cnn
```

## RAG-Powered Dataset Auditor

RoadLens includes an LLM-powered dataset auditor that combines structured Python tools, semantic retrieval, vector storage, and language-model inference.

### Technology

- **Groq API:** LLM inference.
- **ChromaDB:** Persistent vector database.
- **Sentence Transformers:** Text embeddings.
- **Python:** Dataset analysis and custom tools.

### Capabilities

The auditor can answer questions about available dataset and training artifacts, including:

- How many images are present in the dataset?
- Which vehicle category has the highest annotation count?
- What is the distribution of vehicle annotations?
- Are there images with missing annotations?
- What evaluation results are available?
- Which training metrics were recorded?

The system combines retrieval with custom Python tools to ground responses in available project data.

## Streamlit Dashboard

The Streamlit dashboard provides an interactive interface for exploring the RoadLens workflow.

Its project sections cover:

- **Overview:** Project and dataset summary.
- **Dataset Explorer:** Vehicle images and annotation exploration.
- **Training:** Training and validation metrics.
- **Evaluation:** Classification metrics and confusion matrix.
- **Try the Model:** Vehicle crop classification.
- **AI Auditor:** Natural-language questions about dataset and training information.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Image collection | Playwright |
| Object detection | Grounding DINO |
| Image processing | OpenCV |
| Deep learning | PyTorch |
| Model architecture | Custom Residual CNN |
| Annotation | COCO JSON |
| Experiment tracking | TensorBoard |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| LLM inference | Groq API |
| Dashboard | Streamlit |
| Version control | Git, GitHub |

## Project Structure

```text
roadlens-vehicle-intelligence/
│
├── checkpoints/
├── data/
├── data_pcb_backup/
│
├── app.py
├── collect_and_annotate.py
├── grounding_dino_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
│
├── evaluation_results.json
├── metrics.json
├── model.pt
├── requirements.txt
├── .gitignore
└── README.md
```

Generated artifacts and additional data files may be excluded from version control through `.gitignore`.

## Installation and Setup

### Prerequisites

- Python 3.10+
- Git
- pip
- Groq API key
- Required Grounding DINO configuration and model checkpoint

### Clone the repository

```bash
git clone https://github.com/pranalizagade/roadlens-vehicle-intelligence.git

cd roadlens-vehicle-intelligence
```

### Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Keep API keys and other secrets out of version control.

## Running the Project

Run the relevant pipeline stages using the project's available scripts and configuration.

### Image collection and annotation

```bash
python collect_and_annotate.py
```

### Grounding DINO annotation

```bash
python grounding_dino_annotate.py
```

### Model training

```bash
python train.py
```

### TensorBoard

```bash
tensorboard --logdir runs/vehicle_cnn
```

### Dashboard

```bash
streamlit run app.py
```

The relevant data, model checkpoints, dependencies, and API configuration must be available for each component.

## Evaluation

VehicleResNet is evaluated using:

- Accuracy
- Macro F1-score
- Per-class precision
- Per-class recall
- Per-class F1-score
- Confusion matrix

Evaluation output is stored in `evaluation_results.json`.

Object detection and image classification are different evaluation tasks. Classification metrics from VehicleResNet should not be interpreted as Grounding DINO detection mAP.

## Future Improvements

- Expand the vehicle image dataset.
- Improve annotation quality and class balance.
- Introduce an independent held-out test set.
- Evaluate object detection using independently verified ground truth.
- Experiment with alternative CNN architectures and hyperparameters.
- Evaluate RAG retrieval quality and response grounding.
- Add automated unit and integration tests.
- Extend dashboard reporting and model comparison.

## Author

**Pranali Zagade**

GitHub: [github.com/pranalizagade](https://github.com/pranalizagade)

Project repository: [roadlens-vehicle-intelligence](https://github.com/pranalizagade/roadlens-vehicle-intelligence)
