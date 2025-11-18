"""
Credit Risk Interpretability Package

A comprehensive machine learning package for credit risk modeling
with built-in interpretability using SHAP and LIME.
"""

__version__ = "1.0.0"
__author__ = "Jeyalakshmi"
__email__ = "jeyadhivan.email@example.com"

from .preprocess import load_and_preprocess_data
from .train_model import train_and_evaluate_model
from .shap_analysis import generate_shap_explanations
from .lime_analysis import generate_lime_explanations

__all__ = [
    "load_and_preprocess_data",
    "train_and_evaluate_model",
    "generate_shap_explanations",
    "generate_lime_explanations",
]