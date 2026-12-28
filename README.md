# Augle AI Internship Assignment
## Automated Vehicle Dataset Curation, Computer Vision Training & RAG-Powered Dataset Auditing

An end-to-end AI/ML pipeline that automates vehicle image collection, zero-shot object annotation, custom deep-learning model training, experiment tracking, and intelligent dataset auditing using Retrieval-Augmented Generation (RAG).

The project combines browser automation, computer vision, PyTorch, experiment monitoring, vector databases, and LLM-powered analysis into a unified workflow.

---

## 1. Project Overview

This project was developed as part of the Augle AI Internship Assignment (AI/ML Engineering Track).

The system automates the process of building and analyzing a vehicle image dataset. It collects vehicle images, generates object annotations using Grounding DINO, trains a custom convolutional neural network from scratch, tracks experiments using TensorBoard, and provides natural-language insights through an LLM-powered dataset auditor.

The project focuses on five vehicle categories:

- Car
- Motorcycle
- Bus
- Truck
- Bicycle

### Key Features

- Automated image collection using Playwright.
- Vehicle image dataset creation across five categories.
- Zero-shot object detection and annotation using Grounding DINO.
- COCO-format annotation generation.
- Bounding-box visualization and annotation inspection.
- Custom PyTorch dataset and data preprocessing pipeline.
- Residual CNN architecture trained from scratch.
- Training optimization with AdamW, learning-rate scheduling, and early stopping.
- TensorBoard experiment tracking.
- Model evaluation with accuracy, macro F1-score, per-class metrics, and confusion matrix.
- ChromaDB-based vector storage.
- Groq-powered LLM dataset auditor using Retrieval-Augmented Generation.
- Streamlit dashboard for dataset exploration, model evaluation, and AI-powered analysis.

---

## 2. System Architecture

The project follows a modular end-to-end pipeline.

```text
                  IMAGE COLLECTION
                         |
                    Playwright
                         |
                         v
                  VEHICLE DATASET
                         |
                         v
               GROUNDING DINO
              Zero-Shot Detection
                         |
                         v
                COCO ANNOTATIONS
                         |
              +----------+----------+
              |                     |
              v                     v
       BOUNDING BOXES         DATASET ANALYSIS
       VISUALIZATION          AND VALIDATION
              |                     |
              +----------+----------+
                         |
                         v
                CUSTOM PYTORCH
                   DATASET
                         |
                         v
                RESIDUAL CNN
                TRAINED FROM
                  SCRATCH
                         |
                         v
                MODEL EVALUATION
                         |
                         v
                 TENSORBOARD
               EXPERIMENT TRACKING

                         |
                         v
                 DATASET AUDITOR
                         |
              +----------+----------+
              |                     |
              v                     v
           ChromaDB              Groq LLM
          Vector Store        Tool Execution
              |                     |
              +----------+----------+
                         |
                         v
                 STREAMLIT DASHBOARD
```

---

## 3. Dataset Information

The project uses a custom vehicle image dataset collected through automated image collection.

### Dataset Statistics

| Metric | Value |
|---|---:|
| Total images collected | 150 |
| Total annotations | 253 |
| Number of categories | 5 |
| Annotation format | COCO JSON |

### Class Distribution

| Vehicle Category | Annotations |
|---|---:|
| Car | 64 |
| Motorcycle | 58 |
| Bus | 31 |
| Truck | 42 |
| Bicycle | 58 |
| **Total** | **253** |

### Dataset Structure

```text
data/
└── vehicle_dataset/
    ├── images/
    ├── annotations/
    │   ├── vehicles_coco.json
    │   └── visualizations/
    └── metadata/
        └── manifest.json
```

The annotation dataset stores image metadata, category information, and bounding-box coordinates in COCO format.

---

## 4. Image Collection and Object Annotation

### Image Collection — Playwright

Playwright is used to automate browser-based image collection.

The collection pipeline gathers vehicle images across the five target categories and organizes the downloaded images for annotation.

### Zero-Shot Object Detection — Grounding DINO

Grounding DINO is used to identify vehicle objects through text-based prompts without training a custom detector for these categories.

The annotation pipeline:

1. Loads collected vehicle images.
2. Applies text prompts for vehicle categories.
3. Performs zero-shot object detection.
4. Generates bounding-box annotations.
5. Stores annotations in COCO JSON format.
6. Generates visualizations for annotation inspection.

**Important:** Grounding DINO performs the object detection and annotation stage. The custom CNN described below performs vehicle classification on annotated image crops.

---

## 5. Custom Deep Learning Model

### VehicleResNet — Custom Residual CNN

A custom residual convolutional neural network was implemented using PyTorch and trained from random initialization, without a pretrained backbone.

The model classifies vehicle image crops into five categories.

### Model Architecture

| Component | Configuration |
|---|---|
| Input | 3-channel RGB image |
| Input resolution | 128 × 128 |
| Stem | 3 → 32 channels |
| Residual Layer 1 | 32 channels |
| Residual Layer 2 | 64 channels |
| Residual Layer 3 | 128 channels |
| Pooling | Adaptive Average Pooling |
| Classifier | 128 → 64 → 5 |
| Dropout | 0.35 and 0.20 |
| Trainable parameters | 703,909 |
| Output classes | 5 |

### Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Model | Custom VehicleResNet |
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Weight decay | 0.0001 |
| Batch size | 4 |
| Maximum epochs | 20 |
| Loss function | Cross Entropy with label smoothing |
| Scheduler | ReduceLROnPlateau |
| Early stopping patience | 6 |
| Random seed | 42 |

The training pipeline includes image-level train/validation splitting, image augmentation, checkpoint selection, and evaluation.

### Model Artifacts

The training process generates:

- `model.pt` — best validation-loss checkpoint.
- `checkpoints/best_model.pt` — best validation-loss checkpoint.
- `checkpoints/best_accuracy_model.pt` — best validation-accuracy checkpoint.
- `checkpoints/class_mapping.json` — category-to-class mapping.
- `metrics.json` — epoch-wise training history.
- `evaluation_results.json` — validation evaluation results.

The reported evaluation results are based on the best validation-loss checkpoint. Validation metrics should not be interpreted as independent test-set results.

---

## 6. Experiment Tracking — TensorBoard

TensorBoard is integrated into the training pipeline to monitor model performance and training behavior.

Tracked metrics include:

- Training loss
- Validation loss
- Training accuracy
- Validation accuracy
- Learning rate

Training logs are stored in:

```text
runs/
└── vehicle_cnn/
```

Launch TensorBoard:

```bash
tensorboard --logdir runs/vehicle_cnn
```

Open the displayed local URL in a browser to inspect training curves and experiment progress.

---

## 7. AI-Powered Dataset Auditor

### Retrieval-Augmented Generation (RAG)

The project includes an LLM-powered dataset auditor that combines structured dataset analysis, vector retrieval, and tool-based reasoning.

### Technology Stack

- Groq API — LLM inference.
- ChromaDB — persistent vector database.
- Sentence Transformers — text embeddings.
- Python — dataset analysis and custom tools.

### Core Capabilities

The auditor can retrieve project information and analyze available dataset and training artifacts.

Examples of supported questions:

- How many images are present in the dataset?
- Which vehicle category has the highest annotation count?
- What is the distribution of vehicle annotations?
- Are there images with missing annotations?
- What are the available model evaluation results?
- What training metrics were recorded?

The auditor uses retrieval and custom Python tools to ground its responses in project data instead of relying only on general LLM knowledge.

---

## 8. Streamlit Dashboard

A Streamlit-based interface brings the major project components together.

Planned dashboard sections:

| Section | Functionality |
|---|---|
| Overview | Dataset and project summary |
| Dataset Explorer | Browse vehicle images and annotations |
| Training | Visualize training and validation curves |
| Evaluation | Inspect classification metrics and confusion matrix |
| Try the Model | Upload a vehicle crop and obtain a prediction |
| AI Auditor | Ask natural-language questions about the dataset |

The dashboard is designed to make the complete pipeline easier to inspect and demonstrate.

---

## 9. Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Image Collection | Playwright |
| Object Detection | Grounding DINO |
| Image Processing | OpenCV |
| Deep Learning | PyTorch |
| Model Architecture | Custom Residual CNN |
| Data Annotation | COCO JSON |
| Experiment Tracking | TensorBoard |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| LLM Inference | Groq API |
| Application Interface | Streamlit |
| Version Control | Git and GitHub |

---

## 10. Project Structure

```text
augle_ai_assignment/
│
├── data/
│   └── vehicle_dataset/
│       ├── images/
│       ├── annotations/
│       │   ├── vehicles_coco.json
│       │   └── visualizations/
│       └── metadata/
│
├── checkpoints/
│   ├── best_model.pt
│   ├── best_accuracy_model.pt
│   └── class_mapping.json
│
├── runs/
│   └── vehicle_cnn/
│
├── chroma_db/
│
├── app.py
├── scrape_images.py
├── grounding_dino_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── metrics.json
├── evaluation_results.json
├── model.pt
├── requirements.txt
├── .gitignore
└── README.md
```

Some generated files and large artifacts may be excluded from version control through `.gitignore`.

---

## 11. Installation and Setup

### Prerequisites

- Python 3.10+
- Git
- pip
- Groq API key
- Grounding DINO configuration and model checkpoint

### Clone the Repository

```bash
git clone https://github.com/pranalizagade/Agentic-RAG-Dataset-Auditor.git

cd augle_ai_assignment
```

Use the actual cloned folder name when changing directories.

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Do not commit API keys or other secrets to GitHub.

---

## 12. Running the Project

Execute the stages in the appropriate order.

### Step 1: Collect Vehicle Images

```bash
python scrape_images.py
```

### Step 2: Generate Object Annotations

```bash
python grounding_dino_annotate.py
```

Ensure the required Grounding DINO configuration and checkpoint are available.

### Step 3: Train the Vehicle Classification Model

```bash
python train.py
```

### Step 4: Monitor Training

```bash
tensorboard --logdir runs/vehicle_cnn
```

### Step 5: Launch the Dashboard

```bash
streamlit run app.py
```

The dashboard and auditor require their respective generated artifacts, dependencies, and API configuration to be available.

---

## 13. Evaluation

The classification model is evaluated using:

- Accuracy
- Macro F1-score
- Per-class precision
- Per-class recall
- Per-class F1-score
- Confusion matrix

The evaluation artifact is saved as:

```text
evaluation_results.json
```

Object detection and classification are separate evaluation tasks. Classification metrics from VehicleResNet should not be presented as Grounding DINO detection mAP.

Final performance results should be reported only after verifying the latest training run.

---

## 14. Future Improvements

- Expand the dataset with additional vehicle images.
- Improve class balance and annotation quality.
- Introduce a separate held-out test set.
- Evaluate object detection using independently verified ground-truth annotations and detection metrics.
- Experiment with different CNN architectures and hyperparameters.
- Improve RAG retrieval quality and auditor evaluation.
- Add automated unit and integration tests.
- Improve dashboard reporting and model comparison.

---

## 15. Acknowledgements

Developed as part of the **Augle AI Internship Assignment — AI/ML Engineering Track**.

This project demonstrates an end-to-end workflow involving automated data collection, computer vision, custom deep learning, experiment tracking, and LLM-powered dataset auditing.

---

**Author:** Pranali Zagade

**GitHub:** https://github.com/pranalizagade

**Repository:** https://github.com/pranalizagade/Agentic-RAG-Dataset-Auditor
