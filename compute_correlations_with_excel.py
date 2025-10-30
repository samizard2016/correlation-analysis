import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, pointbiserialr, kruskal
from pingouin import correlation
import warnings

def compute_correlations(data: pd.DataFrame, continuous_vars: list, categorical_vars: list) -> dict:
    """Compute correlations for mixed continuous and categorical variables.

    Args:
        data: DataFrame containing the variables.
        continuous_vars: List of column names for continuous variables.
        categorical_vars: List of column names for categorical variables.

    Returns:
        Dictionary with correlations for continuous vs. continuous, categorical vs. categorical,
        and continuous vs. categorical pairs.
    """
    # Initialize result dictionary
    correlations = {
        'continuous_vs_continuous': {},
        'categorical_vs_categorical': {},
        'continuous_vs_categorical': {}
    }
    
    # Check for missing columns
    all_vars = continuous_vars + categorical_vars
    missing_cols = [col for col in all_vars if col not in data.columns]
    if missing_cols:
        raise KeyError(f"Columns {missing_cols} not found in data")
    
    # Continuous vs. Continuous (Spearman's correlation)
    for i, var1 in enumerate(continuous_vars):
        for var2 in continuous_vars[i+1:]:
            if var1 in data.columns and var2 in data.columns:
                # Drop NaN pairs to avoid errors
                valid_data = data[[var1, var2]].dropna()
                if len(valid_data) > 1:  # Ensure enough data points
                    corr, p_value = correlation.spearmanr(valid_data[var1], valid_data[var2])
                    correlations['continuous_vs_continuous'][f"{var1}_vs_{var2}"] = {
                        'spearman_corr': corr,
                        'p_value': p_value
                    }
    
    # Categorical vs. Categorical (Cramer's V)
    def cramers_v(x, y):
        contingency_table = pd.crosstab(x, y)
        chi2 = chi2_contingency(contingency_table)[0]
        n = contingency_table.sum().sum()
        phi2 = chi2 / n
        r, k = contingency_table.shape
        phi2corr = max(0, phi2 - ((k-1)*(r-1))/(n-1))
        rcorr = r - ((r-1)**2)/(n-1)
        kcorr = k - ((k-1)**2)/(n-1)
        return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))
    
    for i, var1 in enumerate(categorical_vars):
        for var2 in categorical_vars[i+1:]:
            if var1 in data.columns and var2 in data.columns:
                # Drop NaN pairs
                valid_data = data[[var1, var2]].dropna()
                if len(valid_data) > 1:
                    corr = cramers_v(valid_data[var1], valid_data[var2])
                    correlations['categorical_vs_categorical'][f"{var1}_vs_{var2}"] = {
                        'cramers_v': corr
                    }
    
    # Continuous vs. Categorical (Point-Biserial or Correlation Ratio)
    for cont_var in continuous_vars:
        for cat_var in categorical_vars:
            if cont_var in data.columns and cat_var in data.columns:
                # Drop NaN pairs
                valid_data = data[[cont_var, cat_var]].dropna()
                if len(valid_data) > 1:
                    # Check if categorical variable is binary
                    if valid_data[cat_var].nunique() == 2:
                        # Point-Biserial for binary categorical
                        binary_values = valid_data[cat_var].astype('category').cat.codes
                        corr, p_value = pointbiserialr(binary_values, valid_data[cont_var])
                        correlations['continuous_vs_categorical'][f"{cont_var}_vs_{cat_var}"] = {
                            'point_biserial': corr,
                            'p_value': p_value
                        }
                    else:
                        # Correlation Ratio for multi-category nominal
                        groups = [valid_data[cont_var][valid_data[cat_var] == cat] 
                                 for cat in valid_data[cat_var].unique()]
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            stat, p_value = kruskal(*groups, nan_policy='omit')
                        total_var = valid_data[cont_var].var()
                        group_means = valid_data.groupby(cat_var)[cont_var].mean()
                        between_var = group_means.var() * (len(group_means) - 1) / len(valid_data)
                        eta_squared = between_var / total_var if total_var > 0 else 0
                        correlations['continuous_vs_categorical'][f"{cont_var}_vs_{cat_var}"] = {
                            'correlation_ratio': eta_squared,
                            'p_value': p_value
                        }
    
    return correlations

def correlations_to_dataframe(correlations: dict) -> pd.DataFrame:
    """Convert correlation dictionary to a DataFrame.

    Args:
        correlations: Dictionary returned by compute_correlations.

    Returns:
        DataFrame with columns: Variable1, Variable2, Correlation_Type, Correlation_Value, P_Value.
    """
    rows = []
    
    # Continuous vs. Continuous
    for pair, result in correlations['continuous_vs_continuous'].items():
        var1, var2 = pair.split('_vs_')
        rows.append({
            'Variable1': var1,
            'Variable2': var2,
            'Correlation_Type': 'Spearman',
            'Correlation_Value': result['spearman_corr'],
            'P_Value': result['p_value']
        })
    
    # Categorical vs. Categorical
    for pair, result in correlations['categorical_vs_categorical'].items():
        var1, var2 = pair.split('_vs_')
        rows.append({
            'Variable1': var1,
            'Variable2': var2,
            'Correlation_Type': "Cramer's V",
            'Correlation_Value': result['cramers_v'],
            'P_Value': np.nan  # Cramer's V does not provide a p-value in this implementation
        })
    
    # Continuous vs. Categorical
    for pair, result in correlations['continuous_vs_categorical'].items():
        var1, var2 = pair.split('_vs_')
        if 'point_biserial' in result:
            corr_type = 'Point-Biserial'
            corr_value = result['point_biserial']
            p_value = result['p_value']
        else:
            corr_type = 'Correlation Ratio'
            corr_value = result['correlation_ratio']
            p_value = result['p_value']
        rows.append({
            'Variable1': var1,
            'Variable2': var2,
            'Correlation_Type': corr_type,
            'Correlation_Value': corr_value,
            'P_Value': p_value
        })
    
    # Create DataFrame
    df = pd.DataFrame(rows)
    # Sort by Variable1 and Variable2 for readability
    df = df.sort_values(['Variable1', 'Variable2']).reset_index(drop=True)
    # Round numeric columns to 3 decimal places
    df['Correlation_Value'] = df['Correlation_Value'].round(3)
    df['P_Value'] = df['P_Value'].round(3)
    return df

if __name__ == "__main__":
    # Load data
    # data = pd.read_excel("labour_study_source_data.xlsx")
    
    # # Define variables based on your dictionary
    # categorical_vars = [
    #     'urban_rural', 'state_code', 'gender', 'employment_status', 
    #     'employment_classification', 'employment_industry', 'residence_origin', 
    #     'migration_status', 'migration_type', 'migrant_classification', 
    #     'employment_interest', 'sector_interest', 'govt_job_preparation', 
    #     'marital_status', 'education_level'
    # ]
    # continuous_vars = ['age', 'experience_years', 'personal_income_mid', 'willingness_pay_rent_mid']
    
    # # Rename columns to match the variable names
    # d = {
    #     'URBANRURAL': 'urban_rural',
    #     'STATE_CODE': 'state_code', 
    #     'VBB': 'gender', 
    #     'VBF': 'employment_status', 
    #     'VBM': 'employment_classification', 
    #     'VBG': 'employment_industry',        
    #     'VBH': 'residence_origin', 
    #     'VBJ': 'migration_status', 
    #     'VBK': 'migration_type', 
    #     'VBL': 'migrant_classification', 
    #     'VGQ': 'employment_interest', 
    #     'VBP': 'sector_interest', 
    #     'VHT': 'govt_job_preparation', 
    #     'VGB': 'marital_status', 
    #     'VGC': 'education_level',
    #     'VBC': 'age', 
    #     'VHN': 'experience_years',
    #     'VBD': 'personal_income_mid', 
    #     'VDD': 'willingness_pay_rent_mid'
    # }
    # data = data.rename(columns={k: v for k, v in d.items()})
    
    # # Compute correlations
    # correlations = compute_correlations(data, continuous_vars, categorical_vars)
    
    # # Convert correlations to DataFrame
    # corr_df = correlations_to_dataframe(correlations)
    
    # # Save to Excel
    # corr_df.to_excel('correlations_output.xlsx', index=False)
    # print("Correlations saved to 'correlations_output.xlsx'")
    
    # # Print results for verification
    # print("\nCorrelation Results:")
    # print(corr_df)
    
    ## predicted dataset
    data = pd.read_excel("labour_study_source_data.xlsx")
    
    # Define variables based on your dictionary
    categorical_vars = [
        'urban_rural', 'state_code', 'gender', 'employment_status', 
        'employment_classification', 'employment_industry', 'residence_origin', 
        'migration_status', 'migration_type', 'migrant_classification', 
        'employment_interest', 'sector_interest', 'govt_job_preparation', 
        'marital_status', 'education_level','personal_income_range','willingness_pay_rent_range'
    ]
    continuous_vars = ['age', 'experience_years','personal_income_mid','willingness_pay_rent_mid']
    
    # Rename columns to match the variable names
    d = {
        'URBANRURAL': 'urban_rural',
        'STATE_CODE': 'state_code', 
        'VBB': 'gender', 
        'VBF': 'employment_status', 
        'VBM': 'employment_classification', 
        'VBG': 'employment_industry',        
        'VBH': 'residence_origin', 
        'VBJ': 'migration_status', 
        'VBK': 'migration_type', 
        'VBL': 'migrant_classification', 
        'VGQ': 'employment_interest', 
        'VBP': 'sector_interest', 
        'VHT': 'govt_job_preparation', 
        'VGB': 'marital_status', 
        'VGC': 'education_level',
        'VBC': 'age', 
        'VHN': 'experience_years',
        'VBD': 'pred_income_mid_val', 
        'VDD': 'pred_rent_mid_val'
    }
    data = data.rename(columns={k: v for k, v in d.items()})
    
    # Compute correlations
    correlations = compute_correlations(data, continuous_vars, categorical_vars)
    
    # Convert correlations to DataFrame
    corr_df = correlations_to_dataframe(correlations)
    
    # Save to Excel
    corr_df.to_excel('correlations_output for predicted_dataset.xlsx', index=False)
    print("Correlations saved to 'correlations_output.xlsx'")
    
    # Print results for verification
    print("\nCorrelation Results:")
    print(corr_df)
    