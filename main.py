"""
Fraud Detection with Anomaly Analysis
Main program entry point for the fraud detection system.

This command-line application analyzes CSV files containing transaction data
and identifies potentially fraudulent transactions using machine learning.

Title: Computer Software Foundation Project
Author: Nghia Trong Vo
Date: 2025
"""

import sys
import argparse
from datetime import datetime
from fraud_detector import FraudDetector


def validate_contamination(value):
    """
    Validate the contamination parameter provided by the user.
    
    The contamination parameter represents the expected proportion of fraudulent
    transactions in the dataset. It must be between 0 and 1 (exclusive).
    
    For example:
    - 0.01 = expect 1% fraud
    - 0.10 = expect 10% fraud
    - 0.20 = expect 20% fraud
    
    Args:
        value (str): String representation of the contamination value from command line
        
    Returns:
        float: Validated contamination value
        
    Raises:
        argparse.ArgumentTypeError: If value is invalid or out of range
    """
    try:
        fvalue = float(value)
        if fvalue <= 0 or fvalue >= 1:
            raise argparse.ArgumentTypeError(
                f"Contamination must be between 0 and 1 (exclusive), got {value}"
            )
        return fvalue
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid contamination value: {value}")


def main():
    """
    Main function that orchestrates the fraud detection process.
    
    This function handles:
    1. Command-line argument parsing
    2. Initializing the fraud detector
    3. Loading and preprocessing data
    4. Training the model
    5. Detecting anomalies
    6. Generating reports
    7. Error handling
    
    Returns:
        int: Exit code (0 for success, 1 for error)
    """
    # Set up command-line argument parser
    parser = argparse.ArgumentParser(
        description="Fraud Detection with Anomaly Analysis - Detects potentially fraudulent transactions using machine learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py transactions.csv
    python main.py transactions.csv -c 0.05
    python main.py transactions.csv -o results.csv
    python main.py transactions.csv -c 0.15 -o fraud_report.csv
    python main.py large_dataset.csv -s 50000 -b 5000
    python main.py transactions.csv -l is_fraud
    python main.py transactions.csv -l fraud_label -c 0.05 -o results.csv

Notes:
    - The contamination parameter (-c) controls detection sensitivity
    - Higher contamination = more transactions flagged as fraud
    - Use -s to limit training samples for very large datasets
    - Use -b to adjust batch size for memory management
    - Use -l to specify ground-truth label column for model evaluation
        """
    )
    
    # Required argument: input CSV file
    parser.add_argument(
        'input_file',
        help='Path to the CSV file containing transaction data'
    )
    
    # Optional argument: contamination rate
    parser.add_argument(
        '-c', '--contamination',
        type=validate_contamination,
        default=0.1,
        help='Expected proportion of fraudulent transactions (default: 0.1 = 10%%)'
    )
    
    # Optional argument: output file
    parser.add_argument(
        '-o', '--output',
        help='Path to save the results CSV file with fraud flags (optional)'
    )
    
    # Optional argument: maximum training samples
    parser.add_argument(
        '-s', '--max-samples',
        type=int,
        default=100000,
        help='Maximum number of samples to use for training (default: 100,000)'
    )
    
    # Optional argument: batch size for prediction
    parser.add_argument(
        '-b', '--batch-size',
        type=int,
        default=10000,
        help='Number of transactions to process at once (default: 10,000)'
    )
    
    # Optional argument: random seed
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    
    # Optional flag: disable memory reduction
    parser.add_argument(
        '--no-memory-reduction',
        action='store_true',
        help='Disable automatic memory reduction'
    )
    
    # Optional argument: ground-truth label column
    parser.add_argument(
        '-l', '--label-column',
        type=str,
        help='Name of the column containing ground-truth labels (for evaluation)'
    )
    
    # Parse command-line arguments
    args = parser.parse_args()
    
    try:
        # Display welcome banner
        print("\n" + "="*60)
        print("FRAUD DETECTION WITH ANOMALY ANALYSIS")
        print("="*60)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Input File: {args.input_file}")
        print(f"Expected Fraud Rate: {args.contamination*100}%")
        if args.max_samples < 1000000:
            print(f"Max Training Samples: {args.max_samples:,}")
        if args.label_column:
            print(f"Ground-truth Label Column: {args.label_column}")
        print("="*60)
        
        # Initialize the fraud detector with specified parameters
        detector = FraudDetector(
            contamination=args.contamination,
            random_state=args.seed,
            max_samples=args.max_samples,
            label_column=args.label_column
        )
        
        # Step 1: Load transaction data from CSV file
        df = detector.load_data(args.input_file, reduce_memory=not args.no_memory_reduction)
        
        # Step 2: Preprocess data (extract features, handle missing values)
        X = detector.preprocess_data(df)
        
        # Step 3: Train the machine learning model
        detector.train_model(X)
        
        # Step 4: Detect anomalies in the transactions
        predictions, scores = detector.detect_anomalies(X, args.batch_size)
        
        # Step 4.5: Evaluate model performance if ground-truth labels are available
        if args.label_column:
            metrics = detector.evaluate_model(df, predictions)
        
        # Step 5: Generate and display the fraud detection report
        detector.generate_report(df, predictions, scores, args.output)
        
        # Success message
        print("\n✓ Fraud detection completed successfully!\n")
        return 0
        
    except FileNotFoundError as e:
        # Handle missing file errors
        print(f"\n✗ {str(e)}")
        print("Please check the file path and try again.\n")
        return 1
        
    except ValueError as e:
        # Handle invalid data or parameter errors
        print(f"\n✗ {str(e)}\n")
        return 1
        
    except KeyboardInterrupt:
        # Handle user cancellation (Ctrl+C)
        print("\n\n✗ Operation cancelled by user.\n")
        return 1
        
    except Exception as e:
        # Handle any other unexpected errors
        print(f"\n✗ Unexpected error: {str(e)}")
        print("Please check your input file and parameters, then try again.\n")
        return 1


if __name__ == "__main__":
    # Run the main function and exit with its return code
    sys.exit(main())