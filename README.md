# RU-ArcPort Drift-CPS

<p align="center">
  <strong>Drift-Aware Open-Set Recognition Framework</strong><br>
  Conformal Prediction Sets + Mahalanobis Distance for UAV Detection
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue.svg">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg">
  <img src="https://img.shields.io/badge/FastAPI-REST%20API-green.svg">
  <img src="https://img.shields.io/badge/Docker-Containerized-blue.svg">
  <img src="https://img.shields.io/badge/Status-Research%20Project-orange.svg">
</p>

---

## Overview

**RU-ArcPort Drift-CPS** is a research framework for robust UAV recognition under distribution shift and uncertainty.

The project combines:

* Open-Set Recognition (OSR)
* Out-of-Distribution Detection (OOD)
* Conformal Prediction Sets (CPS)
* Mahalanobis Distance Scoring
* Drift-Aware Threshold Adaptation
* Real-Time Decision Policies

The framework is designed for scenarios where new object classes may appear during operation and model confidence must remain calibrated despite changing environmental conditions.

---

## Key Features

### Open-Set Recognition

Detection of unknown classes not observed during training.

### Conformal Prediction

Generation of calibrated prediction sets with statistical coverage guarantees.

### Mahalanobis-Based OOD Detection

Identification of samples located outside the training distribution.

### Drift Awareness

Dynamic adaptation to concept drift and changing data distributions.

### Real-Time Decision Logic

Three-level decision policy:

* ACCEPT
* OBSERVE
* UNKNOWN

### API Integration

FastAPI-based REST service for deployment and experimentation.

---

## System Architecture

```text
                    ┌────────────────┐
                    │ Input Image    │
                    └───────┬────────┘
                            │
                            ▼
                  ┌──────────────────┐
                  │ Feature Extractor│
                  └───────┬──────────┘
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
    ┌─────────────────┐   ┌─────────────────┐
    │ CPS Confidence  │   │ Mahalanobis OOD │
    └────────┬────────┘   └────────┬────────┘
             │                     │
             └─────────┬───────────┘
                       ▼
            ┌───────────────────────┐
            │ Decision Policy Layer │
            └───────────┬───────────┘
                        ▼
      ACCEPT / OBSERVE / UNKNOWN
```

---

## Repository Structure

```text
RU-ArcPort_Drift-CPS
│
├── app/                  # FastAPI application
├── configs/              # Configuration files
├── docker/               # Docker assets
├── docs/                 # Documentation
├── scripts/              # Utility scripts
├── src/
│   └── ru_arcport/       # Core framework
│
├── tests/
├── requirements.txt
├── pyproject.toml
├── docker-compose.yml
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/RU-ArcPort_Drift-CPS.git
cd RU-ArcPort_Drift-CPS
```

### Create Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset Layout

Example structure:

```text
data/
├── id/
│   ├── day/
│   ├── night/
│   └── mixed/
│
└── ood/
    ├── day/
    ├── night/
    └── mixed/
```

Where:

* `id` — in-distribution samples
* `ood` — out-of-distribution samples

---

## Training

Train the base classifier:

```bash
python scripts/train_classifier.py \
    --config configs/default.yaml
```

---

## Conformal Calibration

Build conformal prediction sets:

```bash
python scripts/calibrate_cps.py \
    --config configs/default.yaml
```

---

## OOD Evaluation

Run Mahalanobis evaluation:

```bash
python scripts/eval_ood.py \
    --config configs/default.yaml
```

Metrics include:

* AUROC
* AUPR
* FPR@95TPR
* ECE
* Coverage

---

## Stream Simulation

Launch drift simulation:

```bash
python scripts/run_stream_sim.py \
    --config configs/default.yaml
```

The simulator evaluates framework behavior under changing distributions.

---

## Running API

Start FastAPI service:

```bash
uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8000
```

Swagger UI:

```text
http://localhost:8000/docs
```

OpenAPI schema:

```text
http://localhost:8000/openapi.json
```

---

## Docker

Build image:

```bash
docker build -t ru-arcport .
```

Run container:

```bash
docker run -p 8000:8000 ru-arcport
```

Or use Docker Compose:

```bash
docker-compose up --build
```

---

## Research Objectives

This project investigates:

* reliable uncertainty estimation;
* open-set recognition;
* distribution shift robustness;
* adaptive thresholding;
* conformal prediction methods;
* real-time UAV monitoring systems.

---

## Technologies

* Python 3.11+
* PyTorch
* FastAPI
* NumPy
* Pandas
* Scikit-Learn
* Docker
* Uvicorn

---

## Future Work

Planned extensions:

* Vision Transformer backbones
* Online conformal adaptation
* Ensemble uncertainty estimation
* Multi-modal sensor fusion
* Edge deployment optimization

---

## Citation

If you use this project in academic work, please cite the corresponding thesis or publication.

```bibtex
@misc{ruarcport2026,
  title={RU-ArcPort Drift-CPS},
  year={2026},
  note={Research framework for drift-aware open-set recognition}
}
```

---

## License

This repository is intended for educational and research purposes.

All rights reserved by the author unless otherwise specified.
