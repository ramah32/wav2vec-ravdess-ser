# Speech Emotion Recognition (SER) using wav2vec2

This repository contains a professional-grade implementation of Speech Emotion Recognition (SER) on the RAVDESS dataset. It compares a traditional machine learning baseline (MFCC + SVM) with a fine-tuned deep learning model using the **wav2vec2** transformer architecture.

## Project Structure

```
project_root/
├── data/
│   ├── raw/           # Original RAVDESS .wav files (Actor_01-24)
│   └── processed/     # Placeholder for cached or augmented data
├── src/
│   ├── data/          # Dataset class and preprocessing logic
│   ├── models/        # Model architectures (Wav2Vec2, SVM)
│   ├── training/      # Training loops and utilities
│   └── evaluation/    # Metrics and plotting tools
├── configs/           # Configuration files (YAML)
├── outputs/           # Trained models and evaluation plots
├── notebooks/         # Experimental scratchpads
├── main.py            # Entry point for training/evaluation
└── requirements.txt   # Project dependencies
```

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Dataset**:
   Place the RAVDESS `Actor_*` folders inside `data/raw/`.

## Usage

### 1. Run Baseline (MFCC + SVM)
To train and evaluate the traditional machine learning baseline:
```bash
python main.py --mode baseline
```

### 2. Run Deep Learning (wav2vec2)
To train the deep learning model using hyperparameters defined in the config:
```bash
python main.py --mode dl
```

## Data Flow
1. **Dataset (`src/data/dataset.py`)**: Walks through `data/raw/`, parses filename codes, and loads audio.
2. **Preprocessing (`src/data/preprocessing.py`)**: Normalizes, resamples (16kHz), and pads the audio.
3. **Model (`src/models/wav2vec_model.py`)**: Audio is passed through the wav2vec2 backbone to extract latent features, which are then pooled and classified.
4. **Training (`src/training/train.py`)**: Uses a stratified split for balanced training, applies gradient clipping for stability, and saves the best model.
5. **Evaluation (`src/evaluation/`)**: Generates accuracy scores, F1-metrics, and confusion matrices saved in `outputs/plots/`.

## Key Features
- **Modular Design**: Separate modules for data, models, training, and evaluation.
- **Reproducibility**: Global seed management and configuration-driven experiments.
- **Stability**: Gradient clipping and standardization to prevent NaN losses.
- **Scalability**: Designed to easily swap backbones or datasets.
