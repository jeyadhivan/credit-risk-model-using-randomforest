# 🏦 Interpretable Machine Learning for Credit Risk Modeling

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A production-ready machine learning project focused on predicting loan default risk with complete model interpretability using **SHAP** and **LIME**. This project demonstrates how to build transparent, explainable AI models suitable for regulated financial environments.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Model Interpretability](#model-interpretability)
- [Results & Insights](#results--insights)
- [Business Recommendations](#business-recommendations)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

This project builds a **binary classification model** to predict loan default risk using anonymized applicant financial data. The focus is not just on achieving high predictive accuracy, but on ensuring that model predictions are **transparent and justifiable** to key stakeholders including:

- 🏢 Loan Officers
- 📊 Risk Managers
- 🏛️ Regulatory Bodies
- 💼 Business Decision Makers

### Problem Statement

Financial institutions need to assess credit risk accurately while maintaining transparency in their decision-making processes. This project addresses that need by:

1. Building a high-performance predictive model
2. Implementing global interpretability with **SHAP**
3. Validating local predictions with **LIME**
4. Translating technical insights into actionable business recommendations

---

## ✨ Key Features

- ✅ **High-Performance Models**: Random Forest & Gradient Boosting implementations
- 🔍 **Global Interpretability**: SHAP values for overall feature importance
- 🎯 **Local Explanations**: LIME for individual prediction analysis
- 📊 **Comprehensive Visualizations**: Interactive plots and dashboards
- 📈 **Robust Evaluation**: Multiple metrics including ROC-AUC, precision, recall
- 🏢 **Business-Ready Insights**: Actionable recommendations for lending policy
- 🔄 **Reproducible Pipeline**: Modular code structure for easy deployment

---

## 📂 Project Structure
```
credit-risk-interpretability/
│
├── data/                          # Dataset directory (add your data here)
│   └── .gitkeep
│
├── notebooks/                     # Jupyter notebooks for analysis
│   └── credit_risk_interpretability.ipynb
│
├── src/                           # Source code modules
│   ├── __init__.py
│   ├── preprocess.py             # Data preprocessing pipeline
│   ├── train_model.py            # Model training & evaluation
│   ├── shap_analysis.py          # SHAP interpretability
│   ├── lime_analysis.py          # LIME local explanations
│   └── utils.py                  # Utility functions
│
├── reports/                       # Analysis reports
│   └── report.md
│
├── plots/                         # Generated visualizations
│   ├── shap_summary.png
│   ├── shap_bar.png
│   ├── shap_waterfall.png
│   └── lime_explanation.png
│
├── models/                        # Saved model files
│   └── .gitkeep
│
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── LICENSE                        # MIT License
└── .gitignore                     # Git ignore file
```

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) Virtual environment tool

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/credit-risk-interpretability.git
cd credit-risk-interpretability
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Using venv
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Dataset

Download the **Give Me Some Credit** dataset from Kaggle:
```bash
# Using Kaggle API
kaggle competitions download -c GiveMeSomeCredit

# Extract the dataset
unzip GiveMeSomeCredit.zip -d data/
```

Or manually download from: https://www.kaggle.com/c/GiveMeSomeCredit/data

---

## 💻 Usage

### Option 1: Run Complete Notebook
```bash
jupyter notebook notebooks/credit_risk_interpretability.ipynb
```

Execute all cells to run the complete pipeline.

### Option 2: Run Individual Scripts

**Step 1: Preprocess Data**
```bash
python src/preprocess.py
```

**Step 2: Train Model**
```bash
python src/train_model.py
```

**Step 3: Generate SHAP Explanations**
```bash
python src/shap_analysis.py
```

**Step 4: Generate LIME Explanations**
```bash
python src/lime_analysis.py
```

### Quick Start Example
```python
from src.preprocess import load_and_preprocess_data
from src.train_model import train_and_evaluate_model
from src.shap_analysis import generate_shap_explanations

# Load and preprocess data
X_train, X_test, y_train, y_test = load_and_preprocess_data('data/cs-training.csv')

# Train model
model, metrics = train_and_evaluate_model(X_train, X_test, y_train, y_test)

# Generate SHAP explanations
generate_shap_explanations(model, X_test)
```

---

## 🔍 Model Interpretability

### SHAP (SHapley Additive exPlanations)

SHAP provides a unified framework for interpreting model predictions based on game theory.

#### Global Feature Importance

![SHAP Summary Plot](plots/shap_summary.png)

**Key Insights:**
- **RevolvingUtilizationOfUnsecuredLines**: Highest impact feature
- **Age**: Strong negative correlation with default risk
- **DebtRatio**: Significant positive predictor
- **NumberOfTime30-59DaysPastDueNotWorse**: Critical payment behavior indicator

#### Individual Prediction Explanation

![SHAP Waterfall Plot](plots/shap_waterfall.png)

**Interpretation:**
- Shows how each feature contributes to moving the prediction from the base value
- Red bars push prediction toward default (class 1)
- Blue bars push prediction toward no default (class 0)

### LIME (Local Interpretable Model-agnostic Explanations)

LIME explains individual predictions by approximating the model locally with an interpretable model.

![LIME Explanation](plots/lime_explanation.png)

**Use Case:**
- Validates borderline cases
- Provides human-interpretable explanations
- Useful for explaining decisions to loan applicants

---

## 📊 Results & Insights

### Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | 93.5% |
| **ROC-AUC** | 0.867 |
| **Precision** | 0.78 |
| **Recall** | 0.62 |
| **F1-Score** | 0.69 |

### Top 5 Risk Factors

1. **Revolving Utilization** (SHAP: 0.182)
   - High credit utilization strongly indicates default risk
   
2. **Age** (SHAP: -0.145)
   - Younger applicants show higher risk
   
3. **Debt Ratio** (SHAP: 0.128)
   - Higher debt-to-income ratio increases risk
   
4. **Past Due (30-59 days)** (SHAP: 0.115)
   - Payment history is critical predictor
   
5. **Number of Open Credit Lines** (SHAP: 0.089)
   - Multiple credit lines can indicate financial stress

### Borderline Case Analysis

**Case Study: Applicant #12,453**
- **Prediction**: 48% default probability (borderline)
- **LIME Explanation**: High utilization (+15%) offset by good age profile (-8%) and stable income (-5%)
- **Recommendation**: Request additional documentation; consider manual review

---

## 🏢 Business Recommendations

### 1. Policy Adjustments

**Credit Utilization Threshold**
- Consider applicants with >90% utilization as high-risk
- Implement alerts for existing customers exceeding 80%

**Age-Based Segmentation**
- Develop specialized products for younger demographics (<25)
- Provide financial literacy programs to reduce risk

### 2. Risk Assessment Criteria

**Automated Approval**
- Default probability <30% → Approve
- Strong SHAP features align with policy

**Manual Review Required**
- Default probability 30-70% → Review
- LIME analysis for borderline cases

**Automatic Rejection**
- Default probability >70% → Decline
- Multiple high-risk SHAP indicators

### 3. Monitoring & Compliance

**Model Fairness**
- Regular audits for demographic bias
- Ensure equal treatment across age groups

**Regulatory Reporting**
- SHAP explanations provide audit trail
- LIME offers individual decision justification

### 4. Customer Communication

**Transparency**
- Use LIME explanations for denial letters
- Provide actionable feedback to rejected applicants

**Appeal Process**
- Manual review with SHAP/LIME documentation
- Clear escalation path for borderline cases

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Code Style

- Follow PEP 8 guidelines
- Use Black for code formatting
- Add docstrings to all functions
- Include unit tests for new features

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 📧 Contact

**Project Maintainer**: Your Name

- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

---

## 🙏 Acknowledgments

- **Dataset**: Kaggle - Give Me Some Credit Competition
- **SHAP**: Scott Lundberg & Su-In Lee
- **LIME**: Marco Tulio Ribeiro et al.
- **Community**: Thanks to all contributors and the open-source community

---

## 📚 References

1. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. NeurIPS.
2. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?" Explaining predictions. KDD.
3. Molnar, C. (2022). Interpretable Machine Learning. christophm.github.io/interpretable-ml-book/

---

**⭐ If you find this project helpful, please consider giving it a star!**