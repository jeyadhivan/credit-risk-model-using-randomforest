"""
LIME Analysis Module

Implements LIME (Local Interpretable Model-agnostic Explanations) for
local model interpretability in credit risk models.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from lime import lime_tabular
import warnings
warnings.filterwarnings('ignore')


def initialize_lime_explainer(X_train, feature_names, class_names=['No Default', 'Default']):
    """
    Initialize LIME explainer for tabular data.
    
    Parameters:
    -----------
    X_train : pd.DataFrame or np.array
        Training data
    feature_names : list
        List of feature names
    class_names : list
        List of class names
        
    Returns:
    --------
    lime_tabular.LimeTabularExplainer
        Initialized LIME explainer
    """
    print("Initializing LIME explainer...")
    
    explainer = lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        class_names=class_names,
        mode='classification',
        discretize_continuous=True
    )
    
    print("LIME explainer initialized successfully.")
    return explainer


def explain_instance_lime(explainer, model, instance, feature_names, num_features=10):
    """
    Generate LIME explanation for a single instance.
    
    Parameters:
    -----------
    explainer : lime_tabular.LimeTabularExplainer
        Initialized LIME explainer
    model : sklearn model
        Trained model
    instance : np.array
        Single instance to explain
    feature_names : list
        List of feature names
    num_features : int
        Number of features to include in explanation
        
    Returns:
    --------
    lime.explanation.Explanation
        LIME explanation object
    """
    print(f"\nGenerating LIME explanation for instance...")
    
    explanation = explainer.explain_instance(
        data_row=instance,
        predict_fn=model.predict_proba,
        num_features=num_features
    )
    
    return explanation


def plot_lime_explanation(explanation, instance_index=0, save_path=None):
    """
    Plot LIME explanation.
    
    Parameters:
    -----------
    explanation : lime.explanation.Explanation
        LIME explanation object
    instance_index : int
        Index of instance (for title)
    save_path : str, optional
        Path to save the plot
    """
    print(f"Plotting LIME explanation for instance {instance_index}...")
    
    fig = explanation.as_pyplot_figure()
    plt.title(f'LIME Explanation - Instance {instance_index}\nFeature Contributions to Default Prediction', 
              fontsize=12, fontweight='bold', pad=20)
    plt.xlabel('Feature Contribution', fontsize=11)
    plt.ylabel('Features', fontsize=11)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"LIME explanation plot saved to {save_path}")
    
    plt.show()


def get_lime_feature_weights(explanation):
    """
    Extract feature weights from LIME explanation.
    
    Parameters:
    -----------
    explanation : lime.explanation.Explanation
        LIME explanation object
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with features and their weights
    """
    # Get explanation for default class (class 1)
    exp_list = explanation.as_list(label=1)
    
    features = [item[0] for item in exp_list]
    weights = [item[1] for item in exp_list]
    
    df = pd.DataFrame({
        'Feature': features,
        'Weight': weights
    }).sort_values('Weight', key=abs, ascending=False)
    
    return df


def analyze_borderline_cases(model, X_test, y_test, explainer, feature_names,
                            lower_threshold=0.4, upper_threshold=0.6,
                            num_samples=5):
    """
    Analyze borderline cases using LIME.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_test : pd.DataFrame
        Test data
    y_test : pd.Series
        Test labels
    explainer : lime_tabular.LimeTabularExplainer
        LIME explainer
    feature_names : list
        List of feature names
    lower_threshold : float
        Lower probability threshold for borderline
    upper_threshold : float
        Upper probability threshold for borderline
    num_samples : int
        Number of borderline cases to analyze
        
    Returns:
    --------
    list
        List of LIME explanations for borderline cases
    """
    print(f"\nAnalyzing borderline cases (probability between {lower_threshold} and {upper_threshold})...")
    
    # Get predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Find borderline cases
    borderline_mask = (y_pred_proba >= lower_threshold) & (y_pred_proba <= upper_threshold)
    borderline_indices = np.where(borderline_mask)[0]
    
    print(f"Found {len(borderline_indices)} borderline cases.")
    
    # Select random samples
    if len(borderline_indices) > num_samples:
        selected_indices = np.random.choice(borderline_indices, num_samples, replace=False)
    else:
        selected_indices = borderline_indices
    
    # Generate explanations
    explanations = []
    for idx in selected_indices:
        instance = X_test.iloc[idx].values
        exp = explain_instance_lime(explainer, model, instance, feature_names)
        explanations.append({
            'index': idx,
            'probability': y_pred_proba[idx],
            'actual_label': y_test.iloc[idx],
            'explanation': exp
        })
        
        print(f"\nInstance {idx}:")
        print(f"  Predicted Probability: {y_pred_proba[idx]:.3f}")
        print(f"  Actual Label: {y_test.iloc[idx]}")
        print(f"  Top Features:")
        weights_df = get_lime_feature_weights(exp)
        print(weights_df.head().to_string(index=False))
    
    return explanations


def compare_lime_shap(lime_weights, shap_values, instance_index, feature_names):
    """
    Compare LIME and SHAP feature importance for an instance.
    
    Parameters:
    -----------
    lime_weights : pd.DataFrame
        LIME feature weights
    shap_values : np.array
        SHAP values for the instance
    instance_index : int
        Index of instance
    feature_names : list
        List of feature names
        
    Returns:
    --------
    pd.DataFrame
        Comparison of LIME and SHAP weights
    """
    print(f"\nComparing LIME and SHAP for instance {instance_index}...")
    
    # Create SHAP DataFrame
    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'SHAP_Value': shap_values
    }).sort_values('SHAP_Value', key=abs, ascending=False)
    
    # Merge with LIME
    comparison = lime_weights.merge(shap_df, on='Feature', how='outer')
    comparison = comparison.fillna(0)
    comparison['Agreement'] = np.sign(comparison['Weight']) == np.sign(comparison['SHAP_Value'])
    
    print("\nLIME vs SHAP Comparison:")
    print(comparison.head(10).to_string(index=False))
    
    return comparison


def plot_lime_comparison(explanations, save_path=None):
    """
    Plot comparison of LIME explanations for multiple instances.
    
    Parameters:
    -----------
    explanations : list
        List of LIME explanation dictionaries
    save_path : str, optional
        Path to save the plot
    """
    print("\nPlotting LIME comparison across instances...")
    
    fig, axes = plt.subplots(len(explanations), 1, figsize=(10, 4*len(explanations)))
    
    if len(explanations) == 1:
        axes = [axes]
    
    for i, exp_dict in enumerate(explanations):
        exp = exp_dict['explanation']
        idx = exp_dict['index']
        prob = exp_dict['probability']
        
        # Get feature weights
        weights_df = get_lime_feature_weights(exp)
        
        # Plot
        ax = axes[i]
        colors = ['red' if w < 0 else 'green' for w in weights_df['Weight']]
        ax.barh(range(len(weights_df)), weights_df['Weight'], color=colors, alpha=0.7)
        ax.set_yticks(range(len(weights_df)))
        ax.set_yticklabels(weights_df['Feature'], fontsize=9)
        ax.set_xlabel('Feature Weight', fontsize=10)
        ax.set_title(f'Instance {idx} (Prob: {prob:.3f})', fontsize=11, fontweight='bold')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"LIME comparison plot saved to {save_path}")
    
    plt.show()


def generate_lime_explanations(model, X_train, X_test, y_test, feature_names,
                               num_instances=3, save_plots=True, output_dir='./plots'):
    """
    Complete LIME analysis pipeline.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_train : pd.DataFrame
        Training data
    X_test : pd.DataFrame
        Test data
    y_test : pd.Series
        Test labels
    feature_names : list
        List of feature names
    num_instances : int
        Number of instances to explain
    save_plots : bool
        Whether to save plots
    output_dir : str
        Directory to save plots
        
    Returns:
    --------
    tuple
        (explainer, explanations)
    """
    print("="*60)
    print("LIME INTERPRETABILITY ANALYSIS")
    print("="*60)
    
    # Initialize explainer
    explainer = initialize_lime_explainer(X_train, feature_names)
    
    # Analyze borderline cases
    borderline_explanations = analyze_borderline_cases(
        model, X_test, y_test, explainer, feature_names, num_samples=num_instances
    )
    
    # Plot explanations
    if save_plots and len(borderline_explanations) > 0:
        # Plot first instance
        plot_lime_explanation(
            borderline_explanations[0]['explanation'],
            instance_index=borderline_explanations[0]['index'],
            save_path=f'{output_dir}/lime_explanation.png'
        )
        
        # Plot comparison
        plot_lime_comparison(
            borderline_explanations,
            save_path=f'{output_dir}/lime_comparison.png'
        )
    
    print("\n" + "="*60)
    print("LIME ANALYSIS COMPLETE")
    print("="*60 + "\n")
    
    return explainer, borderline_explanations


if __name__ == "__main__":
    from preprocess import load_and_preprocess_data
    from train_model import train_and_evaluate_model
    
    # Load data
    X_train, X_test, y_train, y_test, features = load_and_preprocess_data(
        './data/cs_training.csv'
    )
    
    # Train model
    model, metrics, predictions = train_and_evaluate_model(
        X_train, X_test, y_train, y_test
    )
    
    # Generate LIME explanations
    explainer, explanations = generate_lime_explanations(
        model, X_train, X_test, y_test, features
    )