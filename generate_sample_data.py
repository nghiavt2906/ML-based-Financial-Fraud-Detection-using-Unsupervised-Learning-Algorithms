"""
Sample Transaction Data Generator
Generates synthetic transaction data for testing the fraud detection system.
Creates both normal and fraudulent transactions with realistic patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


def generate_normal_transactions(n_transactions):
    """
    Generate normal transaction patterns.
    
    Args:
        n_transactions (int): Number of normal transactions to generate
        
    Returns:
        pandas.DataFrame: Normal transactions
    """
    np.random.seed(42)
    random.seed(42)
    
    transactions = []
    
    for i in range(n_transactions):
        # Normal transaction patterns
        transaction = {
            'transaction_id': f'TXN{i+1:05d}',
            'amount': round(np.random.normal(100, 50), 2),  # Mean $100, std $50
            'time_of_day': round(np.random.normal(14, 4), 1),  # Peak around 2 PM
            'customer_age': int(np.random.normal(40, 15)),  # Mean age 40
            'location_distance': round(np.random.exponential(10), 1),  # Typically nearby
            'transaction_count_today': int(np.random.poisson(2)),  # Average 2 per day
            'days_since_last': int(np.random.exponential(3))  # Average 3 days
        }
        
        # Ensure positive values
        transaction['amount'] = max(1, transaction['amount'])
        transaction['time_of_day'] = max(0, min(24, transaction['time_of_day']))
        transaction['customer_age'] = max(18, min(100, transaction['customer_age']))
        transaction['location_distance'] = max(0, transaction['location_distance'])
        transaction['transaction_count_today'] = max(0, transaction['transaction_count_today'])
        transaction['days_since_last'] = max(0, transaction['days_since_last'])
        
        transactions.append(transaction)
    
    return pd.DataFrame(transactions)


def generate_fraudulent_transactions(n_fraud):
    """
    Generate fraudulent transaction patterns (anomalies).
    
    Args:
        n_fraud (int): Number of fraudulent transactions to generate
        
    Returns:
        pandas.DataFrame: Fraudulent transactions
    """
    transactions = []
    start_id = 90000  # Different ID range for clarity
    
    fraud_patterns = [
        # Pattern 1: Unusually large amounts
        lambda i: {
            'transaction_id': f'TXN{start_id+i:05d}',
            'amount': round(np.random.uniform(5000, 15000), 2),
            'time_of_day': round(np.random.uniform(0, 6), 1),  # Late night
            'customer_age': int(np.random.normal(40, 15)),
            'location_distance': round(np.random.uniform(200, 500), 1),
            'transaction_count_today': int(np.random.uniform(10, 20)),
            'days_since_last': 0
        },
        # Pattern 2: Multiple transactions in short time
        lambda i: {
            'transaction_id': f'TXN{start_id+i:05d}',
            'amount': round(np.random.uniform(200, 800), 2),
            'time_of_day': round(np.random.uniform(1, 4), 1),
            'customer_age': int(np.random.normal(40, 15)),
            'location_distance': round(np.random.uniform(50, 200), 1),
            'transaction_count_today': int(np.random.uniform(15, 30)),
            'days_since_last': 0
        },
        # Pattern 3: Unusual location (far from home)
        lambda i: {
            'transaction_id': f'TXN{start_id+i:05d}',
            'amount': round(np.random.uniform(500, 2000), 2),
            'time_of_day': round(np.random.uniform(0, 24), 1),
            'customer_age': int(np.random.normal(40, 15)),
            'location_distance': round(np.random.uniform(1000, 5000), 1),
            'transaction_count_today': int(np.random.uniform(1, 3)),
            'days_since_last': int(np.random.uniform(0, 1))
        },
        # Pattern 4: Unusual time + large amount
        lambda i: {
            'transaction_id': f'TXN{start_id+i:05d}',
            'amount': round(np.random.uniform(3000, 8000), 2),
            'time_of_day': round(np.random.uniform(2, 5), 1),  # Very early morning
            'customer_age': int(np.random.normal(40, 15)),
            'location_distance': round(np.random.uniform(100, 300), 1),
            'transaction_count_today': int(np.random.uniform(8, 15)),
            'days_since_last': 0
        }
    ]
    
    for i in range(n_fraud):
        # Choose a random fraud pattern
        pattern = random.choice(fraud_patterns)
        transaction = pattern(i)
        
        # Ensure reasonable bounds
        transaction['customer_age'] = max(18, min(100, transaction['customer_age']))
        
        transactions.append(transaction)
    
    return pd.DataFrame(transactions)


def main():
    """
    Main function to generate sample transaction data.
    """
    print("\n" + "="*60)
    print("SAMPLE TRANSACTION DATA GENERATOR")
    print("="*60)
    
    # Configuration
    n_normal = 900  # 90% normal transactions
    n_fraud = 100   # 10% fraudulent transactions
    output_file = 'sample_transactions.csv'
    
    print(f"\nGenerating transaction data...")
    print(f"  - Normal transactions: {n_normal}")
    print(f"  - Fraudulent transactions: {n_fraud}")
    print(f"  - Total: {n_normal + n_fraud}")
    
    # Generate transactions
    normal_df = generate_normal_transactions(n_normal)
    fraud_df = generate_fraudulent_transactions(n_fraud)
    
    # Add ground-truth labels
    normal_df['is_fraud'] = 0
    fraud_df['is_fraud'] = 1
    
    # Combine and shuffle
    all_transactions = pd.concat([normal_df, fraud_df], ignore_index=True)
    all_transactions = all_transactions.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Add a date column for realism
    base_date = datetime.now() - timedelta(days=30)
    all_transactions['transaction_date'] = [
        (base_date + timedelta(days=random.randint(0, 30))).strftime('%Y-%m-%d')
        for _ in range(len(all_transactions))
    ]
    
    # Reorder columns
    columns_order = ['transaction_id', 'transaction_date', 'amount', 'time_of_day', 
                     'customer_age', 'location_distance', 'transaction_count_today', 
                     'days_since_last', 'is_fraud']
    all_transactions = all_transactions[columns_order]
    
    # Save to CSV
    all_transactions.to_csv(output_file, index=False)
    
    print(f"\n✓ Sample data generated successfully!")
    print(f"✓ Saved to: {output_file}")
    
    # Display sample statistics
    print("\n" + "-"*60)
    print("SAMPLE STATISTICS")
    print("-"*60)
    print(all_transactions.describe().round(2))
    
    print("\n" + "-"*60)
    print("FIRST 5 TRANSACTIONS")
    print("-"*60)
    print(all_transactions.head())
    
    print("\n" + "="*60)
    print("You can now test the fraud detector with:")
    print(f"  python main.py {output_file}")
    print(f"  python main.py {output_file} -l is_fraud  (with ground-truth evaluation)")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()