"""
Model Training Module

Trains and evaluates machine learning models for credit risk prediction.
Includes Random Forest and Gradient Boosting implementations.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def train_random_forest(X_train, y_train, **kwargs):
    """
    Train a Random Forest classifier.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    **kwargs : dict
        Additional parameters for RandomForestClassifier
        
    Returns:
    --------
    RandomForestClassifier
        Trained model
    """
    print("Training Random Forest Classifier...")
    
    default_params = {
        'n_estimators': 200,
        'max_depth': 15,
        'min_samples_split': 20,
        'min_samples_leaf': 10,
        'max_features': 'sqrt',
        'random_state': 42,
        'n_jobs': -1,
        'class_weight': 'balanced'
    }
    
    # Update with user-provided parameters
    default_params.update(kwargs)
    
    model = RandomForestClassifier(**default_params)
    model.fit(X_train, y_train)
    
    print("Random Forest training complete.")
    return model


def train_gradient_boosting(X_train, y_train, **kwargs):
    """
    Train a Gradient Boosting classifier.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    **kwargs : dict
        Additional parameters for GradientBoostingClassifier
        
    Returns:
    --------
    GradientBoostingClassifier
        Trained model
    """
    print("Training Gradient Boosting Classifier...")
    
    default_params = {
        'n_estimators': 200,
        'learning_rate': 0.1,
        'max_depth': 5,
        'min_samples_split': 20,
        'min_samples_leaf': 10,
        'subsample': 0.8,
        'random_state': 42
    }
    
    # Update with user-provided parameters
    default_params.update(kwargs)
    
    model = GradientBoostingClassifier(**default_params)
    model.fit(X_train, y_train)
    
    print("Gradient Boosting training complete.")
    return model


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate model performance with multiple metrics.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        Test target
    model_name : str
        Name of the model for display
        
    Returns:
    --------
    dict
        Dictionary containing all metrics
    """
    print(f"\n{'='*50}")
    print(f"EVALUATING {model_name.upper()}")
    print(f"{'='*50}\n")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_pred_proba)
    }
    
    # Print metrics
    print("Performance Metrics:")
    print("-" * 30)
    for metric, value in metrics.items():
        print(f"{metric.replace('_', ' ').title():.<20} {value:.4f}")
    
    # Confusion Matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Default', 'Default']))
    
    return metrics, y_pred, y_pred_proba


def plot_confusion_matrix(y_test, y_pred, model_name="Model", save_path=None):
    """
    Plot confusion matrix.
    
    Parameters:
    -----------
    y_test : pd.Series
        True labels
    y_pred : np.array
        Predicted labels
    model_name : str
        Model name for title
    save_path : str, optional
        Path to save the plot
    """
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Default', 'Default'],
                yticklabels=['No Default', 'Default'])
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def plot_roc_curve(y_test, y_pred_proba, model_name="Model", save_path=None):
    """
    Plot ROC curve.
    
    Parameters:
    -----------
    y_test : pd.Series
        True labels
    y_pred_proba : np.array
        Predicted probabilities
    model_name : str
        Model name for title
    save_path : str, optional
        Path to save the plot
    """
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    plt.show()


def plot_feature_importance(model, feature_names, top_n=15, save_path=None):
    """
    Plot feature importance from tree-based models.
    
    Parameters:
    -----------
    model : sklearn model
        Trained tree-based model
    feature_names : list
        List of feature names
    top_n : int
        Number of top features to display
    save_path : str, optional
        Path to save the plot
    """
    # Get feature importances
    importances = model.feature_importances_
   # Ensure top_n never exceeds the number of features
    top_n = min(top_n, len(importances))

    # Sort and pick top features
    indices = np.argsort(importances)[::-1][:top_n]

    # Extract the values and names correctly
    top_importances = importances[indices]
    top_features = [feature_names[i] for i in indices]
    plt.figure(figsize=(10, 6))
    plt.title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
    plt.barh(range(top_n), importances[indices], color='steelblue')
    plt.yticks(range(top_n), [feature_names[i] for i in indices])
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")
    
    plt.show()


def save_model(model, filepath):
    """
    Save trained model to disk.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    filepath : str
        Path to save the model
    """
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath):
    """
    Load trained model from disk.
    
    Parameters:
    -----------
    filepath : str
        Path to the saved model
        
    Returns:
    --------
    sklearn model
        Loaded model
    """
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


def train_and_evaluate_model(X_train, X_test, y_train, y_test, 
                             model_type='random_forest', 
                             save_model_path=None,
                             save_plots=True):
    """
    Complete training and evaluation pipeline.
    
    Parameters:
    -----------
    X_train, X_test : pd.DataFrame
        Training and test features
    y_train, y_test : pd.Series
        Training and test targets
    model_type : str
        Type of model ('random_forest' or 'gradient_boosting')
    save_model_path : str, optional
        Path to save the trained model
    save_plots : bool
        Whether to save plots
        
    Returns:
    --------
    tuple
        (model, metrics, predictions)
    """
    print("="*60)
    print("CREDIT RISK MODEL TRAINING PIPELINE")
    print("="*60)
    
    # Train model
    if model_type.lower() == 'random_forest':
        model = train_random_forest(X_train, y_train)
        model_name = "Random Forest"
    elif model_type.lower() == 'gradient_boosting':
        model = train_gradient_boosting(X_train, y_train)
        model_name = "Gradient Boosting"
    else:
        raise ValueError("model_type must be 'random_forest' or 'gradient_boosting'")
    
    # Evaluate model
    metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test, model_name)
    
    # Generate plots
    if save_plots:
        plot_confusion_matrix(y_test, y_pred, model_name, 
                            save_path='./plots/confusion_matrix.png')
        plot_roc_curve(y_test, y_pred_proba, model_name,
                      save_path='./plots/roc_curve.png')
        plot_feature_importance(model, X_train.columns.tolist(), 
                              save_path='./plots/feature_importance.png')
    
    # Save model
    if save_model_path:
        save_model(model, save_model_path)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60 + "\n")
    
    return model, metrics, (y_pred, y_pred_proba)


if __name__ == "__main__":
    from preprocess import load_and_preprocess_data
    
    # Load and preprocess data
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data(
        './data/cs_training.csv'
    )
    
    # Train and evaluate Random Forest
    model, metrics, predictions = train_and_evaluate_model(
        X_train, X_test, y_train, y_test,
        model_type='random_forest',
        save_model_path='./models/random_forest_model.pkl'
    )