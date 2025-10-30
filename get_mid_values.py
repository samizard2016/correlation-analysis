import numpy as np
import math

def get_mid_values(categories_dict):
    def parse_range(category, is_income=True):
        # Strip leading/trailing whitespace
        category = category.strip()
        
        # Handle special cases
        if 'unemployed or not earning' in category:
            return 0
        if 'Up to' in category:
            value = float(category.replace('Up to ₹', '').replace(',', ''))
            return value / 2
        if 'More than' in category:
            value = float(category.replace('More than ₹', '').replace(',', ''))
            # For rent, assume next 1000; for income, assume next 5000
            increment = 5000 if is_income else 1000
            return value + increment / 2
        if 'Less than' in category:
            # Handle both "Less than ₹X" and "Less than X"
            value_str = category.replace('Less than ₹', '').replace('Less than ', '').replace(',', '')
            value = float(value_str)
            return value / 2
        
        # Handle standard ranges (e.g., "₹3,001 – ₹5,000" or "₹ 3,001 - 4,000")
        range_str = category.replace('₹', '').replace(',', '').strip()
        # Try splitting with en dash (–) first, then hyphen (-)
        try:
            lower, upper = map(float, range_str.split(' – '))
        except ValueError:
            lower, upper = map(float, range_str.split(' - '))
        # Round down to nearest integer for standard ranges
        return math.floor((lower + upper) / 2)

    # Create nested dictionary for midpoints
    mid_values = {
        'predicted_income_cat': {},
        'predicted_rent_cat': {}
    }
    
    # Process income categories
    for cat in categories_dict['predicted_income_cat']:
        mid_values['predicted_income_cat'][cat] = parse_range(cat, is_income=True)
    
    # Process rent categories
    for cat in categories_dict['predicted_rent_cat']:
        mid_values['predicted_rent_cat'][cat] = parse_range(cat, is_income=False)
    
    return mid_values

# Example usage:
categories = {
    'predicted_income_cat': np.array(['₹3,001 – ₹5,000', '0 - Respondent is unemployed or not earning',
                                     '₹10,001 – ₹12500', '₹7,501 – ₹10,000', '₹15,001 – ₹17,500',
                                     '₹1,001 – ₹3,000', '₹12501 – ₹15,000', '₹5,001 – ₹7,500',
                                     '₹17501 – ₹20,000', 'Up to ₹1,000']),
    'predicted_rent_cat': np.array(['₹ 1,001 – 1,500', '₹ 4,001 – 5,000', '₹ 1,501 – 2,000',
                                    '₹ 2,001 – 3,000', 'Less than 1,000', 'More than ₹ 5,000',
                                    '₹ 3,001 - 4,000'])
}

result = get_mid_values(categories)
print("Mid values:", result)