# CVSM – Contrastive Vocal Similarity Modeling

## Overview

CVSM (Contrastive Vocal Similarity Modeling) is a singing-voice similarity system designed to compare the vocal characteristics of two songs.

This repository contains a **PyTorch-based inference implementation** of the CVSM encoder, converted from the original TensorFlow implementation. The system extracts vocal components from audio files, generates vocal embeddings, and calculates cosine similarity between the resulting representations.

## Project Structure

```text
CVSM/
│
├── cvsm_app/
│   ├── app.py
│   └── cvsm_backend.py
│
├── pytorch_backend/
│   ├── efficientnet_cvsm.py
│   ├── cvsm_pytorch_encoder_40.pth
│   └── cvsm_mel_weights.npy
│
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- PyTorch
- Librosa
- NumPy
- Open-Unmix
- Streamlit

## System Workflow

1. **Audio Input:** The user uploads two audio files.
2. **Vocal Separation:** Open-Unmix extracts the vocal components from both songs.
3. **Audio Preprocessing:** Audio is converted to mono and resampled to 16 kHz. Each song is padded or truncated to 30 seconds.
4. **Mel-Spectrogram Extraction:** The vocal audio is divided into segments and one-second windows. Log-Mel spectrogram features are generated using the CVSM preprocessing configuration.
5. **Embedding Extraction:** The PyTorch CVSM encoder processes the spectrograms and generates 1280-dimensional vocal embeddings.
6. **Embedding Aggregation:** Window-level and segment-level embeddings are aggregated and normalized.
7. **Similarity Calculation:** Cosine similarity is calculated between the two final song embeddings.
8. **Result Display:** The similarity score is displayed through the Streamlit interface.

## PyTorch Model

The PyTorch backend implements the CVSM encoder architecture using `efficientnet_cvsm.py`.

The encoder checkpoint is:

```text
pytorch_backend/cvsm_pytorch_encoder_40.pth
```

The Mel-filter weights are stored in:

```text
pytorch_backend/cvsm_mel_weights.npy
```

The PyTorch checkpoint was converted from the original TensorFlow model checkpoint. A synthetic-input comparison between the TensorFlow and PyTorch encoder implementations produced closely matching outputs.

**Note:** This comparison validates the encoder conversion on the tested input. It does not, by itself, establish equivalence of the complete audio-processing pipeline.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/k3-krr/CVSM.git
cd CVSM
```

### 2. Create a Python environment

```bash
conda create -n cvsm python=3.10
conda activate cvsm
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Pretrained Vocal Separation Model

The application uses Open-Unmix for vocal separation.

The pretrained Open-Unmix model must be available locally. If it is not already cached, allow Open-Unmix to download the required model or configure its model cache before running inference.

Do not include the Music4All dataset or large audio collections in this repository.

## Running the Application

From the project root, run:

```bash
streamlit run cvsm_app/app.py
```

Open the local URL displayed in the terminal.

Upload two supported audio files and run the comparison to obtain their vocal similarity score.

## Hardware and Execution

The current implementation supports CPU inference. The PyTorch backend limits CPU thread usage to control resource consumption.

The application can be deployed on a Linux-based machine or a college computing cluster, provided the required Python dependencies and pretrained vocal separation model are available.

## Repository Contents

This repository contains the application source code, PyTorch encoder implementation, model checkpoint, Mel-filter weights, and dependency configuration.

The Music4All dataset and other copyrighted audio datasets are not included. Users must obtain the required datasets separately and follow their respective usage and licensing conditions.

## Acknowledgements

This work builds upon the original CVSM research implementation and uses Open-Unmix for vocal source separation.

The PyTorch implementation was developed to support inference and deployment in environments where a CPU-based execution pipeline is required.
