# **PyGALAX**: An Open-Source Python Toolkit for Advanced Explainable Geospatial Machine Learning

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-green.svg)](LICENSE)
![Version](https://img.shields.io/badge/version-0.9.0-brightgreen.svg)

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Repository Structure](#repository-structure)
- [Required Python Packages](#required-python-packages)
- [Basic Example](#basic-example)
- [Visualization Examples](#visualization-examples)
- [Contact](#contact)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

## Overview

**PyGALAX** is an enhanced Python package implementation of the GALAX framework (**G**eospatial **A**nalysis **L**everaging **A**utoML and e**X**plainable AI) that integrates Geographically Weighted Regression (GWR), Automated Machine Learning (AutoML), and eXplainable AI (XAI) for spatial analysis. It provides a powerful toolkit for understanding spatial heterogeneity in complex geospatial datasets.

PyGALAX overcomes key limitations of other machine-learning-enhanced GWR variants that rely on a single algorithm. PyGALAX introduces four major advances:

1. **Spatially Adaptive AutoML**: Automatically selects and optimizes the best machine learning model for each geographic location based on local data characteristics.
2. **Geographically Weighted XAI**: Provides transparent interpretations through SHAP (SHapley Additive exPlanations) at both global and local scales, revealing spatial variations in feature importance and non-linear relationships.
3. **Unified Framework**: Supports both regression and classification tasks within a single, intuitive interface.
4. **Two Evaluation Modes**: Supports `gwr_automl` (default; each local model is fitted on its whole neighborhood) and `local_holdout` (leave-one-out; each local model is fitted without its own location and predicts it).

PyGALAX builds upon and improves the GALAX framework. Critical enhancements in PyGALAX include automatic bandwidth selection, flexible kernel function selection, and great-circle distance support for geographic coordinates, providing greater flexibility and robustness for spatial modeling across diverse datasets and research questions.

## Installation

### Development installation

```bash
git clone https://github.com/Pingping9/PyGALAX.git
cd PyGALAX
pip install -e .
```

## Repository Structure

```
PyGALAX/
│
├── PyGALAX/                     # Main package directory
│   ├── __init__.py
│   ├── bandwidth.py                # Bandwidth selection methods
│   ├── kernel.py                   # Spatial kernel functions
│   ├── model.py                    # Core GALAX model implementation
│   └── results.py                  # Results processing, summary, and visualization
│
├── figures/                    # Example output figures
│   ├── classification.png
│   └── regression.png
│
├── tests/                       # Unit tests for PyGALAX
│   ├── conftest.py
│   ├── test_kernel.py         
│   ├── test_bandwidth.py       
│   ├── test_model.py           
│   └── test_results.py  
│
├── MANIFEST.in
├── pyproject.toml
├── README.md
└── LICENSE
```

### Folder and File Descriptions

- **`PyGALAX/`**: Contains the main PyGALAX module with all classes and functions for model fitting, bandwidth selection, and result processing.

- **`figures/`**: Example figures made from PyGALAX results.

- **`tests/`**: Comprehensive unit test suite covering all modules.

## Required Python Packages

Install PyGALAX with all its dependencies:

```bash
pip install -e .
```

## Basic Example

```python
import numpy as np
from PyGALAX import GALAX

model = GALAX(coords, y, X, x_vars=names, task='regression',      # or task='classification'
              bw='isa', bw_min=50, bw_max=300, step=10,          # ISA bandwidth search over a range
              automl_settings={'time_budget': 30},              # FLAML seconds per local model (default 180)
              n_jobs=8)                                          # locations fitted in parallel
results = model.fit()
results.summary()                    # global and local metrics, global SHAP importance
table = results.shap_table()         # mean |SHAP|, share and direction of every variable
importance = results.local_shap_importance   # local mean |SHAP|, one row per successful location
scatter = results.shap_scatter_data(location=0)   # one location's SHAP dependence data
results.save_results('results.joblib', include=['metrics', 'predictions', 'shap_summary'])
```

## Visualization Examples

PyGALAX provides rich visualization capabilities to understand spatial patterns and model behavior:

### Classification
<img src="figures/classification.png" alt="PyGALAX classification maps" width="900" />

*2004 U.S. presidential election by county, with two classes (a–d) and three classes (e–h): leave-one-out predicted class, selected model, and SHAP values of the two most important variables.*

### Regression
<img src="figures/regression.png" alt="PyGALAX regression maps" width="900" />

*2019 mobility index of Los Angeles MSA block groups: (a) leave-one-out prediction, (b) selected model, (e) local R², (f) local RMSE, and (c, d, g, h) SHAP values of the four most important variables.*

## Contact

For questions, suggestions, or collaborations, please contact:

- **Pingping Wang** [pingpingwang@txstate.edu]
- **Yihong Yuan** [yuan@txstate.edu]

## Citation

If you use PyGALAX, the code from this repository, or from GALAX, please cite the following papers:

```bibtex
Wang, P., Yuan, Y., Li, L., & Lu, Y. (2026). GALAX: A framework for geospatial analysis leveraging AutoML and eXplainable AI. Annals of the American Association of Geographers, 116(4), 759-785. https://doi.org/10.1080/24694452.2025.2591684
```

## Acknowledgments

The first and second authors received funding support from the Texas State University College of Liberal Arts 2024-2025 Research Seed Grant.

---

For the original research framework and methodology, please visit the [GALAX repository](https://github.com/Pingping9/GALAX-aaag).
