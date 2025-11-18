"""
SHAP Analysis Module - OPTIMIZED VERSION

Implements SHAP with performance optimizations for faster computation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
import os
warnings.filterwarnings('ignore')


def initialize_shap_explainer(model, X_train, model_type='tree', max_samples=100):
    """
    Initialize SHAP explainer with optimization.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_train : pd.DataFrame
        Training data for background (will be sampled)
    model_type : str
        Type of explainer ('tree', 'kernel', 'linear')
    max_samples : int
        Maximum samples for background dataset
        
    Returns:
    --------
    shap.Explainer
        Initialized SHAP explainer
    """
    print("Initializing SHAP explainer (optimized)...")
    
    if model_type == 'tree':
        # TreeExplainer is fast, no sampling needed
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation='tree_path_dependent'  # Faster method
        )
        print("Using TreeExplainer (fast computation)")
    elif model_type == 'kernel':
        # Sample background for kernel explainer
        if len(X_train) > max_samples:
            background = shap.sample(X_train, max_samples, random_state=42)
            print(f"Sampled {max_samples} background instances for KernelExplainer")
        else:
            background = X_train
        explainer = shap.KernelExplainer(model.predict_proba, background)
    else:
        explainer = shap.Explainer(model, X_train)
    
    print("SHAP explainer initialized successfully.")
    return explainer


def calculate_shap_values(explainer, X_data, max_samples=500, check_additivity=False):
    """
    Calculate SHAP values with sampling for speed.
    
    Parameters:
    -----------
    explainer : shap.Explainer
        Initialized SHAP explainer
    X_data : pd.DataFrame
        Data to explain (will be sampled if too large)
    max_samples : int
        Maximum samples to explain
    check_additivity : bool
        Whether to check additivity property (slower)
        
    Returns:
    --------
    tuple
        (shap_values, X_sample) SHAP values and the sampled data
    """
    print("Calculating SHAP values...")
    
    # Sample data if too large
    if len(X_data) > max_samples:
        print(f"Sampling {max_samples} instances from {len(X_data)} for faster computation...")
        X_sample = X_data.sample(n=max_samples, random_state=42)
    else:
        X_sample = X_data
    
    print(f"Computing SHAP values for {len(X_sample)} instances...")
    
    # Calculate SHAP values
    shap_values = explainer(X_sample, check_additivity=check_additivity)
    
    print(f"✓ SHAP values calculated. Shape: {shap_values.values.shape}")
    return shap_values, X_sample


def plot_shap_summary(shap_values, X_data, max_display=20, save_path=None):
    """
    Create SHAP summary plot (beeswarm plot) - FAST VERSION.
    """
    print("\nGenerating SHAP summary plot...")
    
    plt.figure(figsize=(12, 8))
    
    # For binary classification, use values for positive class
    if len(shap_values.values.shape) == 3:
        shap.summary_plot(
            shap_values[:, :, 1], 
            X_data, 
            max_display=max_display, 
            show=False,
            plot_size=(12, 8)
        )
    else:
        shap.summary_plot(
            shap_values, 
            X_data, 
            max_display=max_display, 
            show=False,
            plot_size=(12, 8)
        )
    
    plt.title('SHAP Summary Plot - Feature Impact on Default Risk', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ SHAP summary plot saved to {save_path}")
    
    plt.show()
    plt.close()


def plot_shap_bar(shap_values, X_data, max_display=15, save_path=None):
    """
    Create SHAP bar plot - FAST VERSION.
    """
    print("\nGenerating SHAP bar plot...")
    
    plt.figure(figsize=(10, 8))
    
    # For binary classification, use values for positive class
    if len(shap_values.values.shape) == 3:
        shap.plots.bar(
            shap_values[:, :, 1], 
            max_display=max_display, 
            show=False
        )
    else:
        shap.plots.bar(
            shap_values, 
            max_display=max_display, 
            show=False
        )
    
    plt.title('SHAP Bar Plot - Global Feature Importance', 
              fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ SHAP bar plot saved to {save_path}")
    
    plt.show()
    plt.close()


def plot_shap_waterfall(shap_values, instance_index=0, save_path=None):
    """
    Create SHAP waterfall plot - FAST VERSION.
    """
    print(f"\nGenerating SHAP waterfall plot for instance {instance_index}...")
    
    plt.figure(figsize=(10, 8))
    
    # For binary classification, use values for positive class
    if len(shap_values.values.shape) == 3:
        shap.plots.waterfall(
            shap_values[instance_index, :, 1], 
            show=False,
            max_display=15
        )
    else:
        shap.plots.waterfall(
            shap_values[instance_index], 
            show=False,
            max_display=15
        )
    
    plt.title(f'SHAP Waterfall - Individual Prediction (Instance {instance_index})', 
              fontsize=12, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ SHAP waterfall plot saved to {save_path}")
    
    plt.show()
    plt.close()


def get_top_features_by_shap(shap_values, feature_names, top_n=10):
    """
    Get top features ranked by mean absolute SHAP value - FAST VERSION.
    """
    # For binary classification, use values for positive class
    if len(shap_values.values.shape) == 3:
        values = shap_values.values[:, :, 1]
    else:
        values = shap_values.values
    
    # Calculate mean absolute SHAP value for each feature
    mean_abs_shap = np.abs(values).mean(axis=0)
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean_Abs_SHAP': mean_abs_shap
    }).sort_values('Mean_Abs_SHAP', ascending=False).head(top_n)
    
    print(f"\n✓ Top {top_n} Features by Mean Absolute SHAP Value:")
    print("="*60)
    print(importance_df.to_string(index=False))
    
    return importance_df


def generate_shap_explanations(model, X_train, X_test, 
                               max_train_samples=100,
                               max_test_samples=500,
                               save_plots=True, 
                               output_dir='./plots/shap'):
    """
    Complete SHAP analysis pipeline - OPTIMIZED VERSION.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_train : pd.DataFrame
        Training data (will be sampled)
    X_test : pd.DataFrame
        Test data (will be sampled)
    max_train_samples : int
        Max samples for background (100 is usually enough)
    max_test_samples : int
        Max samples to explain (500 is good balance)
    save_plots : bool
        Whether to save plots
    output_dir : str
        Directory to save plots
        
    Returns:
    --------
    tuple
        (explainer, shap_values, feature_importance_df, X_sample)
    """
    print("="*60)
    print("SHAP INTERPRETABILITY ANALYSIS (OPTIMIZED)")
    print("="*60)
    print(f"\nOptimization settings:")
    print(f"  - Background samples: {max_train_samples}")
    print(f"  - Test samples to explain: {max_test_samples}")
    print(f"  - Expected time: 30-60 seconds")
    
    # Initialize explainer (with sampled background)
    explainer = initialize_shap_explainer(
        model, 
        X_train, 
        model_type='tree',
        max_samples=max_train_samples
    )
    
    # Calculate SHAP values (with sampled test set)
    shap_values, X_sample = calculate_shap_values(
        explainer, 
        X_test,
        max_samples=max_test_samples,
        check_additivity=False  # Faster
    )

    # Ensure output directory exists
    if save_plots:
        os.makedirs(output_dir, exist_ok=True)  # <-- THIS LINE
        print(f"Output directory '{output_dir}' verified/created.")
    
    # Generate plots
    if save_plots:
        print("\nGenerating visualizations...")
        plot_shap_summary(
            shap_values, 
            X_sample, 
            save_path=f'{output_dir}/shap_summary.png'
        )
        plot_shap_bar(
            shap_values, 
            X_sample, 
            save_path=f'{output_dir}/shap_bar.png'
        )
        plot_shap_waterfall(
            shap_values, 
            instance_index=0, 
            save_path=f'{output_dir}/shap_waterfall.png'
        )
    
    # Get feature importance
    importance_df = get_top_features_by_shap(
        shap_values, 
        X_sample.columns.tolist()
    )
    
    print("\n" + "="*60)
    print("SHAP ANALYSIS COMPLETE ✓")
    print("="*60 + "\n")
    
    return explainer, shap_values, importance_df, X_sample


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
    
    # Generate SHAP explanations (OPTIMIZED - FAST VERSION)
print("SHAP ANALYSIS - OPTIMIZED")

print("⚡ Using optimized SHAP computation:")
print("  - Background samples: 100")
print("  - Test samples: 500")
print("  - Expected time: 30-60 seconds\n")

explainer, shap_values, importance_df, X_test_sample = generate_shap_explanations(
    model=model,
    X_train=X_train,
    X_test=X_test,
    max_train_samples=100,    # Small background is enough
    max_test_samples=500,     # Good balance of speed vs accuracy
    save_plots=True,
    output_dir='./plots'
)

print("\n✓ SHAP analysis completed in under 1 minute!")