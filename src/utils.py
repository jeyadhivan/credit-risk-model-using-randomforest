"""
Utility Functions Module

Common helper functions for the credit risk modeling project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from datetime import datetime

def save_shap_values(shap_values, X_sample, filepath='./models/shap_cache.pkl'):
    """Save SHAP values to avoid recomputation."""
    import joblib
    joblib.dump({'shap_values': shap_values, 'X_sample': X_sample}, filepath)
    print(f"✓ SHAP values cached to {filepath}")


def load_shap_values(filepath='./models/shap_cache.pkl'):
    """Load pre-computed SHAP values."""
    import joblib
    if os.path.exists(filepath):
        data = joblib.load(filepath)
        print(f"✓ SHAP values loaded from cache")
        return data['shap_values'], data['X_sample']
    return None, None
def create_directory(directory_path):
    """
    Create directory if it doesn't exist.
    
    Parameters:
    -----------
    directory_path : str
        Path to directory
    """
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"Created directory: {directory_path}")


def save_metrics_to_json(metrics, filepath):
    """
    Save evaluation metrics to JSON file.
    
    Parameters:
    -----------
    metrics : dict
    Dictionary of metrics
    filepath : str
        Path to save JSON file
    """
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {filepath}")


def load_metrics_from_json(filepath):
    """
    Load evaluation metrics from JSON file.
    
    Parameters:
    -----------
    filepath : str
        Path to JSON file
        
    Returns:
    --------
    dict
        Dictionary of metrics
    """
    with open(filepath, 'r') as f:
        metrics = json.load(f)
    print(f"Metrics loaded from {filepath}")
    return metrics


def print_section_header(title, width=60):
    """
    Print formatted section header.
    
    Parameters:
    -----------
    title : str
        Section title
    width : int
        Width of the header
    """
    print("\n" + "="*width)
    print(title.center(width))
    print("="*width + "\n")


def print_subsection_header(title, width=60):
    """
    Print formatted subsection header.
    
    Parameters:
    -----------
    title : str
        Subsection title
    width : int
        Width of the header
    """
    print("\n" + "-"*width)
    print(title)
    print("-"*width)


def format_percentage(value, decimals=2):
    """
    Format value as percentage string.
    
    Parameters:
    -----------
    value : float
        Value to format (0-1)
    decimals : int
        Number of decimal places
        
    Returns:
    --------
    str
        Formatted percentage string
    """
    return f"{value*100:.{decimals}f}%"


def get_timestamp():
    """
    Get current timestamp string.
    
    Returns:
    --------
    str
        Formatted timestamp
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def plot_distribution(data, column, bins=30, figsize=(10, 6), save_path=None):
    """
    Plot distribution of a single feature.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input dataframe
    column : str
        Column name to plot
    bins : int
        Number of histogram bins
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the plot
    """
    plt.figure(figsize=figsize)
    
    plt.subplot(1, 2, 1)
    plt.hist(data[column].dropna(), bins=bins, edgecolor='black', alpha=0.7)
    plt.xlabel(column, fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'Distribution of {column}', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot(data[column].dropna(), vert=True)
    plt.ylabel(column, fontsize=12)
    plt.title(f'Box Plot of {column}', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Distribution plot saved to {save_path}")
    
    plt.show()


def plot_correlation_matrix(data, figsize=(12, 10), save_path=None):
    """
    Plot correlation matrix heatmap.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input dataframe
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the plot
    """
    plt.figure(figsize=figsize)
    
    # Calculate correlation matrix
    corr_matrix = data.corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Plot heatmap
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap='coolwarm', center=0, square=True, linewidths=1,
                cbar_kws={"shrink": 0.8})
    
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Correlation matrix saved to {save_path}")
    
    plt.show()


def plot_target_distribution(y, figsize=(10, 6), save_path=None):
    """
    Plot target variable distribution.
    
    Parameters:
    -----------
    y : pd.Series
        Target variable
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the plot
    """
    plt.figure(figsize=figsize)
    
    # Count plot
    plt.subplot(1, 2, 1)
    y.value_counts().plot(kind='bar', color=['green', 'red'], alpha=0.7, edgecolor='black')
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title('Target Distribution - Count', fontsize=14, fontweight='bold')
    plt.xticks([0, 1], ['No Default', 'Default'], rotation=0)
    plt.grid(axis='y', alpha=0.3)
    
    # Pie chart
    plt.subplot(1, 2, 2)
    colors = ['#90EE90', '#FFB6C6']
    y.value_counts().plot(kind='pie', colors=colors, autopct='%1.1f%%', 
                          startangle=90, labels=['No Default', 'Default'])
    plt.title('Target Distribution - Percentage', fontsize=14, fontweight='bold')
    plt.ylabel('')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Target distribution plot saved to {save_path}")
    
    plt.show()


def generate_summary_statistics(data, save_path=None):
    """
    Generate and display summary statistics.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input dataframe
    save_path : str, optional
        Path to save summary as CSV
        
    Returns:
    --------
    pd.DataFrame
        Summary statistics dataframe
    """
    summary = data.describe().T
    summary['missing'] = data.isnull().sum()
    summary['missing_pct'] = (data.isnull().sum() / len(data)) * 100
    summary['unique'] = data.nunique()
    summary['dtype'] = data.dtypes
    
    print("\nSummary Statistics:")
    print("="*80)
    print(summary)
    
    if save_path:
        summary.to_csv(save_path)
        print(f"\nSummary statistics saved to {save_path}")
    
    return summary


def compare_models(metrics_dict, save_path=None):
    """
    Compare multiple models' performance metrics.
    
    Parameters:
    -----------
    metrics_dict : dict
        Dictionary with model names as keys and metrics dict as values
    save_path : str, optional
        Path to save comparison plot
    """
    comparison_df = pd.DataFrame(metrics_dict).T
    
    print("\nModel Comparison:")
    print("="*80)
    print(comparison_df)
    
    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Bar plot
    comparison_df[['accuracy', 'precision', 'recall', 'f1_score']].plot(
        kind='bar', ax=axes[0], alpha=0.8, edgecolor='black'
    )
    axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Score', fontsize=12)
    axes[0].set_xlabel('Model', fontsize=12)
    axes[0].legend(loc='lower right', fontsize=10)
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_ylim([0, 1])
    axes[0].tick_params(axis='x', rotation=45)
    
    # ROC-AUC comparison
    comparison_df['roc_auc'].plot(kind='barh', ax=axes[1], color='steelblue', 
                                   alpha=0.8, edgecolor='black')
    axes[1].set_title('ROC-AUC Comparison', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('ROC-AUC Score', fontsize=12)
    axes[1].set_ylabel('Model', fontsize=12)
    axes[1].grid(axis='x', alpha=0.3)
    axes[1].set_xlim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to {save_path}")
    
    plt.show()
    
    return comparison_df


def calculate_business_metrics(y_true, y_pred, y_pred_proba, 
                               default_cost=10000, approval_profit=500):
    """
    Calculate business-oriented metrics for credit risk.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_pred_proba : array-like
        Predicted probabilities
    default_cost : float
        Cost of a default (false negative)
    approval_profit : float
        Profit from correct approval (true negative)
        
    Returns:
    --------
    dict
        Business metrics
    """
    from sklearn.metrics import confusion_matrix
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Calculate costs and profits
    total_cost = fn * default_cost  # Missed defaults
    opportunity_cost = fp * approval_profit  # Rejected good customers
    total_profit = tn * approval_profit  # Correctly approved
    net_profit = total_profit - total_cost - opportunity_cost
    
    # Calculate rates
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    business_metrics = {
        'net_profit': net_profit,
        'total_cost': total_cost,
        'total_profit': total_profit,
        'opportunity_cost': opportunity_cost,
        'false_negative_rate': false_negative_rate,
        'false_positive_rate': false_positive_rate,
        'avg_profit_per_customer': net_profit / len(y_true)
    }
    
    print("\nBusiness Metrics:")
    print("="*50)
    for metric, value in business_metrics.items():
        if 'profit' in metric or 'cost' in metric:
            print(f"{metric.replace('_', ' ').title():.<35} ${value:,.2f}")
        else:
            print(f"{metric.replace('_', ' ').title():.<35} {value:.4f}")
    
    return business_metrics


def generate_risk_segments(y_pred_proba, n_segments=5):
    """
    Segment customers into risk categories based on predicted probabilities.
    
    Parameters:
    -----------
    y_pred_proba : array-like
        Predicted probabilities
    n_segments : int
        Number of risk segments
        
    Returns:
    --------
    np.array
        Risk segment labels
    """
    segments = pd.qcut(y_pred_proba, q=n_segments, 
                       labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    
    segment_counts = segments.value_counts().sort_index()
    
    print("\nRisk Segmentation:")
    print("="*50)
    for segment, count in segment_counts.items():
        pct = (count / len(segments)) * 100
        print(f"{segment} Risk: {count:>6} ({pct:>5.2f}%)")
    
    return segments


def export_results_to_csv(X_test, y_test, y_pred, y_pred_proba, filepath):
    """
    Export test results to CSV file.
    
    Parameters:
    -----------
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        True labels
    y_pred : array-like
        Predicted labels
    y_pred_proba : array-like
        Predicted probabilities
    filepath : str
        Path to save CSV
    """
    results_df = X_test.copy()
    results_df['Actual_Label'] = y_test.values
    results_df['Predicted_Label'] = y_pred
    results_df['Default_Probability'] = y_pred_proba
    results_df['Risk_Segment'] = generate_risk_segments(y_pred_proba)
    
    results_df.to_csv(filepath, index=False)
    print(f"\nResults exported to {filepath}")
    
    return results_df


def set_plot_style():
    """
    Set consistent plotting style for all visualizations.
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.titlesize'] = 16


def validate_data(df, required_columns=None):
    """
    Validate dataframe has expected structure.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe to validate
    required_columns : list, optional
        List of required column names
        
    Returns:
    --------
    bool
        True if valid, raises ValueError otherwise
    """
    if df is None or df.empty:
        raise ValueError("Dataframe is None or empty")
    
    if required_columns:
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
    
    print("Data validation passed.")
    return True


if __name__ == "__main__":
    print("Utility functions module loaded successfully.")
    print("Available functions:")
    print("  - create_directory")
    print("  - save/load_metrics")
    print("  - plotting functions")
    print("  - business metrics calculation")
    print("  - risk segmentation")
    print("  - data validation")