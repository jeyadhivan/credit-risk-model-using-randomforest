"""
Data Preprocessing Module

Handles data loading, cleaning, feature engineering, and preparation
for credit risk modeling.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


def load_data(filepath):
    """
    Load credit risk dataset from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    # print(f"Loading data from {../data/cs_training.csv}...")

    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df



def handle_missing_values(df):
    """
    Handle missing values in the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with missing values handled
    """
    print("\nHandling missing values...")
    
    # Check missing values
    missing_counts = df.isnull().sum()
    missing_features = missing_counts[missing_counts > 0]
    
    if len(missing_features) > 0:
        print(f"Features with missing values:\n{missing_features}")
        
        # MonthlyIncome: fill with median
        if 'MonthlyIncome' in df.columns and df['MonthlyIncome'].isnull().any():
            median_income = df['MonthlyIncome'].median()
            df['MonthlyIncome'].fillna(median_income, inplace=True)
            print(f"Filled MonthlyIncome with median: {median_income}")
        
        # NumberOfDependents: fill with mode (most common value)
        if 'NumberOfDependents' in df.columns and df['NumberOfDependents'].isnull().any():
            mode_dependents = df['NumberOfDependents'].mode()[0]
            df['NumberOfDependents'].fillna(mode_dependents, inplace=True)
            print(f"Filled NumberOfDependents with mode: {mode_dependents}")
    else:
        print("No missing values found.")
    
    return df


def remove_outliers(df, columns=None, threshold=3):
    """
    Remove outliers using IQR method or Z-score.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    columns : list, optional
        Columns to check for outliers
    threshold : float
        Z-score threshold for outlier detection
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with outliers removed
    """
    print("\nRemoving outliers...")
    initial_shape = df.shape[0]
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'SeriousDlqin2yrs' in columns:
            columns.remove('SeriousDlqin2yrs')
    
    # Cap extreme values instead of removing
    for col in columns:
        if col in df.columns:
            Q1 = df[col].quantile(0.01)
            Q3 = df[col].quantile(0.99)
            df[col] = df[col].clip(lower=Q1, upper=Q3)
    
    print(f"Outliers capped. Records retained: {df.shape[0]} (removed: {initial_shape - df.shape[0]})")
    
    return df


def feature_engineering(df):
    """
    Create new features from existing ones.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
        
    Returns:
    --------
    pd.DataFrame
        Dataframe with engineered features
    """
    print("\nEngineering new features...")
    
    # Income to Debt Ratio
    if 'MonthlyIncome' in df.columns and 'DebtRatio' in df.columns:
        df['IncomeToDebtRatio'] = df['MonthlyIncome'] / (df['DebtRatio'] + 1)
    
    # Total Past Due Incidents
    past_due_cols = [col for col in df.columns if 'Past' in col or 'Late' in col]
    if past_due_cols:
        df['TotalPastDueIncidents'] = df[past_due_cols].sum(axis=1)
    
    # Credit Lines per Dependent
    if 'NumberOfOpenCreditLinesAndLoans' in df.columns and 'NumberOfDependents' in df.columns:
        df['CreditLinesPerDependent'] = df['NumberOfOpenCreditLinesAndLoans'] / (df['NumberOfDependents'] + 1)
    
    # Age Groups
    if 'age' in df.columns:
        df['AgeGroup'] = pd.cut(df['age'], bins=[0, 25, 35, 45, 55, 65, 100], 
                                labels=['18-25', '26-35', '36-45', '46-55', '56-65', '65+'])
        # Convert to numeric for modeling
        age_group_mapping = {'18-25': 1, '26-35': 2, '36-45': 3, '46-55': 4, '56-65': 5, '65+': 6}
        df['AgeGroup_Numeric'] = df['AgeGroup'].map(age_group_mapping)
        df.drop('AgeGroup', axis=1, inplace=True)
    
    print(f"Feature engineering complete. New shape: {df.shape}")
    
    return df


def prepare_features_target(df, target_column='SeriousDlqin2yrs'):
    """
    Separate features and target variable.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    target_column : str
        Name of target column
        
    Returns:
    --------
    tuple
        (X, y) features and target
    """
    print(f"\nPreparing features and target...")
    
    # Remove identifier columns if present
    id_columns = ['Unnamed: 0', 'Id', 'id']
    for col in id_columns:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)
    
    # Separate target
    y = df[target_column]
    X = df.drop(target_column, axis=1)
    
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts(normalize=True)}")
    
    return X, y


def load_and_preprocess_data(filepath, test_size=0.3, random_state=42, scale_features=False):
    """
    Complete preprocessing pipeline.
    
    Parameters:
    -----------
    filepath : str
        Path to dataset
    test_size : float
        Proportion of test set
    random_state : int
        Random seed for reproducibility
    scale_features : bool
        Whether to scale features
        
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test, feature_names)
    """
    print("="*50)
    print("CREDIT RISK DATA PREPROCESSING PIPELINE")
    print("="*50)
    
    # Load data
    df = load_data(filepath)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Remove outliers
    df = remove_outliers(df)
    
    # Feature engineering
    df = feature_engineering(df)
    
    # Prepare features and target
    X, y = prepare_features_target(df)
    
    # Train-test split
    print("\nSplitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Optional scaling
    if scale_features:
        print("\nScaling features...")
        scaler = StandardScaler()
        X_train = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_test = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        print("Features scaled successfully.")
    
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE")
    print("="*50 + "\n")
    
    return X_train, X_test, y_train, y_test, X.columns.tolist()


if __name__ == "__main__":
    # Example usage
    X_train, X_test, y_train, y_test, features = load_and_preprocess_data(
        "./data/cs_training.csv"
    )
    print(f"\nFeature names: {features}")