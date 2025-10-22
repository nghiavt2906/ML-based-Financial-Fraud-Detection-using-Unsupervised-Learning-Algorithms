"""
Fraud Detection with Anomaly Analysis
Core module containing the FraudDetector class for identifying
potentially fraudulent transactions using machine learning.

Title: Computer Software Foundation Project
Author: Nghia Trong Vo
Date: 2025
"""

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class FraudDetector:
    """
    Main class for fraud detection using the Isolation Forest algorithm.
    Handles data loading, preprocessing, model training, and anomaly detection
    for transaction datasets of various sizes.
    """
    
    def __init__(self, contamination=0.1, random_state=42, max_samples=100000, label_column=None):
        """
        Initialize the fraud detector with specified parameters.
        
        Args:
            contamination (float): Expected proportion of anomalies in the dataset
                                  (default: 0.1 means 10% of transactions expected to be fraudulent)
            random_state (int): Random seed for reproducibility of results
            max_samples (int): Maximum number of samples to use for model training
                              (for handling large datasets efficiently)
            label_column (str, optional): Name of the column containing ground-truth labels
                                         (will be excluded from training features)
        """
        self.contamination = contamination
        self.random_state = random_state
        self.max_samples = max_samples
        self.label_column = label_column
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def get_file_size(self, filepath):
        """
        Calculate the size of a file in megabytes.
        Used to determine the best loading strategy for the file.
        
        Args:
            filepath (str): Path to the file
            
        Returns:
            float: File size in megabytes
        """
        size_bytes = os.path.getsize(filepath)
        size_mb = size_bytes / (1024 * 1024)
        return size_mb
    
    def optimize_dtypes(self, df):
        """
        Reduce memory usage by converting DataFrame columns to appropriate data types.
        This function analyzes the actual values in each column and selects the
        most efficient data type that can hold those values without loss of information.
        
        For example:
        - If an integer column only contains values 0-100, it uses int8 instead of int64
        - If a float column can be stored as float32 without precision loss, it does so
        
        Args:
            df (pandas.DataFrame): Input DataFrame to process
            
        Returns:
            pandas.DataFrame: DataFrame with more efficient data types
        """
        start_mem = df.memory_usage().sum() / 1024**2
        
        for col in df.columns:
            col_type = df[col].dtype
            
            # Only optimize numerical columns
            if col_type != object:
                c_min = df[col].min()
                c_max = df[col].max()
                
                # Optimize integer columns
                if str(col_type)[:3] == 'int':
                    if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                        df[col] = df[col].astype(np.int8)
                    elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                        df[col] = df[col].astype(np.int16)
                    elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                        df[col] = df[col].astype(np.int32)
                    elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                        df[col] = df[col].astype(np.int64)
                
                # Optimize float columns
                else:
                    if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                        df[col] = df[col].astype(np.float32)
                    else:
                        df[col] = df[col].astype(np.float64)
        
        end_mem = df.memory_usage().sum() / 1024**2
        print(f"Memory usage reduced: {start_mem:.2f}MB → {end_mem:.2f}MB "
              f"({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)")
        
        return df
    
    def load_data_chunked(self, filepath, chunksize=50000):
        """
        Load large CSV files by reading them in smaller chunks.
        This prevents memory errors when working with very large files.
        
        Instead of loading the entire file at once (which might exceed available memory),
        this function reads the file piece by piece and combines the pieces at the end.
        
        Args:
            filepath (str): Path to the CSV file
            chunksize (int): Number of rows to read at a time (default: 50,000)
            
        Returns:
            pandas.DataFrame: Complete DataFrame loaded from all chunks
            
        Raises:
            Exception: If there's an error reading the file
        """
        print(f"Loading large file in chunks of {chunksize:,} rows...")
        
        chunks = []
        total_rows = 0
        
        try:
            # Read the CSV file in chunks
            for i, chunk in enumerate(pd.read_csv(filepath, chunksize=chunksize)):
                chunks.append(chunk)
                total_rows += len(chunk)
                # Display progress to the user
                print(f"  Loaded chunk {i+1}: {total_rows:,} rows total", end='\r')
            
            print(f"\n✓ Successfully loaded {total_rows:,} rows from {len(chunks)} chunks")
            
            # Combine all chunks into a single DataFrame
            df = pd.concat(chunks, ignore_index=True)
            return df
            
        except Exception as e:
            raise Exception(f"Error loading file in chunks: {str(e)}")
    
    def load_data(self, filepath, reduce_memory=True):
        """
        Load transaction data from a CSV file with automatic handling of various file sizes.
        
        This function intelligently handles files of different sizes:
        - Small files (< 100MB): Standard loading
        - Large files (>= 100MB): Chunked loading to prevent memory issues
        
        Args:
            filepath (str): Path to the CSV file
            reduce_memory (bool): Whether to apply memory reduction techniques
            
        Returns:
            pandas.DataFrame: Loaded transaction data
            
        Raises:
            FileNotFoundError: If the specified file doesn't exist
            ValueError: If the file is empty or has invalid format
            Exception: For other loading errors
        """
        # Validate file existence
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Error: File '{filepath}' not found.")
        
        # Validate file extension
        if not filepath.lower().endswith('.csv'):
            raise ValueError("Error: File must be a CSV file.")
        
        # Determine file size to choose loading strategy
        file_size_mb = self.get_file_size(filepath)
        print(f"File size: {file_size_mb:.2f} MB")
        
        try:
            # Choose loading strategy based on file size
            if file_size_mb > 100:
                print("Large file detected. Using chunked loading...")
                df = self.load_data_chunked(filepath)
            else:
                # Standard loading for smaller files
                df = pd.read_csv(filepath)
                print(f"✓ Successfully loaded {len(df):,} transactions")
            
            # Check if file is empty
            if df.empty:
                raise ValueError("Error: CSV file is empty.")
            
            # Apply memory reduction if requested
            if reduce_memory:
                df = self.optimize_dtypes(df)
            
            return df
            
        except pd.errors.EmptyDataError:
            raise ValueError("Error: CSV file is empty or corrupted.")
        except pd.errors.ParserError:
            raise ValueError("Error: CSV file is malformed or has parsing errors.")
        except Exception as e:
            raise Exception(f"Error loading file: {str(e)}")
    
    def preprocess_data(self, df):
        """
        Prepare transaction data for machine learning by extracting numerical features
        and handling data quality issues.
        
        This function:
        1. Identifies numerical columns (only numbers can be analyzed by the algorithm)
        2. Handles missing values by filling them with the median
        3. Handles infinite values by replacing them with maximum values
        
        Args:
            df (pandas.DataFrame): Raw transaction data from CSV
            
        Returns:
            pandas.DataFrame: Clean numerical features ready for model training
            
        Raises:
            ValueError: If no numerical columns are found in the data
        """
        print("\n--- Data Preprocessing ---")
        print(f"Dataset shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
        
        # Identify all numerical columns in the dataset
        numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Exclude the label column if specified
        if self.label_column:
            if self.label_column in df.columns:
                if self.label_column in numerical_columns:
                    numerical_columns.remove(self.label_column)
                    print(f"✓ Excluding ground-truth label column: '{self.label_column}'")
            else:
                print(f"⚠ Warning: Label column '{self.label_column}' not found in dataset")
        
        # Ensure we have at least one numerical column to work with
        if len(numerical_columns) == 0:
            raise ValueError("Error: No numerical columns found for analysis.")
        
        print(f"Numerical features detected: {', '.join(numerical_columns)}")
        self.feature_columns = numerical_columns
        
        # Extract only numerical features
        X = df[numerical_columns].copy()
        
        # Handle missing values (NaN)
        missing_count = X.isnull().sum().sum()
        if missing_count > 0:
            print(f"⚠ Warning: Found {missing_count:,} missing values. Filling with median...")
            # Use median instead of mean as it's more robust to outliers
            X.fillna(X.median(), inplace=True)
        
        # Handle infinite values (inf, -inf)
        if np.isinf(X.values).any():
            print("⚠ Warning: Found infinite values. Replacing with maximum finite values...")
            X.replace([np.inf, -np.inf], np.nan, inplace=True)
            X.fillna(X.max(), inplace=True)
        
        print(f"✓ Preprocessing complete. Using {len(numerical_columns)} features.")
        
        return X
    
    def train_model(self, X):
        """
        Train the Isolation Forest model on transaction data.
        
        The Isolation Forest algorithm works by building random decision trees
        and measuring how quickly each transaction can be isolated. Fraudulent
        transactions (anomalies) are typically isolated more quickly than normal ones.
        
        For very large datasets, this function uses sampling to train on a subset
        of the data, which improves performance while maintaining accuracy.
        
        Args:
            X (pandas.DataFrame): Preprocessed numerical features
        """
        print("\n--- Model Training ---")
        
        n_samples = len(X)
        
        # Use sampling for very large datasets
        if n_samples > self.max_samples:
            print(f"Dataset has {n_samples:,} rows. Training on {self.max_samples:,} samples...")
            print("(Using a representative sample for efficient training)")
            
            # Randomly select samples for training
            sample_indices = np.random.choice(n_samples, self.max_samples, replace=False)
            X_train = X.iloc[sample_indices]
        else:
            X_train = X
            print(f"Training on all {n_samples:,} samples...")
        
        # Standardize features (important for many ML algorithms)
        # This scales all features to have mean=0 and standard deviation=1
        print("Standardizing features...")
        X_scaled = self.scaler.fit_transform(X_train)
        
        # Initialize and train the Isolation Forest model
        print(f"Training Isolation Forest with {self.contamination*100}% expected anomaly rate...")
        self.model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100,  # Number of decision trees to build
            max_samples=min(256, len(X_scaled)),  # Samples per tree
            n_jobs=-1,  # Use all available CPU cores for parallel processing
            verbose=0
        )
        
        self.model.fit(X_scaled)
        print("✓ Model training complete.")
    
    def detect_anomalies(self, X, batch_size=10000):
        """
        Identify fraudulent transactions by detecting anomalies in the dataset.
        
        This function processes transactions in batches to handle large datasets
        effectively. Each transaction receives an anomaly score - lower scores
        indicate more suspicious transactions.
        
        Args:
            X (pandas.DataFrame): Preprocessed numerical features
            batch_size (int): Number of transactions to process at once
            
        Returns:
            tuple: (predictions, scores) where:
                - predictions: Array of 1 (normal) or -1 (fraudulent) for each transaction
                - scores: Array of anomaly scores (lower = more suspicious)
        """
        print("\n--- Anomaly Detection ---")
        
        n_samples = len(X)
        all_predictions = []
        all_scores = []
        
        # Calculate number of batches needed
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        print(f"Processing {n_samples:,} transactions in {n_batches} batch(es)...")
        
        # Process transactions in batches
        for i in range(0, n_samples, batch_size):
            batch_end = min(i + batch_size, n_samples)
            X_batch = X.iloc[i:batch_end]
            
            # Standardize the batch using the same scaler from training
            X_scaled = self.scaler.transform(X_batch)
            
            # Predict: 1 = normal, -1 = anomaly (fraud)
            predictions = self.model.predict(X_scaled)
            
            # Get anomaly scores (lower scores = more anomalous)
            scores = self.model.score_samples(X_scaled)
            
            all_predictions.extend(predictions)
            all_scores.extend(scores)
            
            # Show progress to the user
            progress = (batch_end / n_samples) * 100
            print(f"  Progress: {progress:.1f}% ({batch_end:,}/{n_samples:,})", end='\r')
        
        print(f"\n✓ Anomaly detection complete.")
        
        return np.array(all_predictions), np.array(all_scores)
    
    def evaluate_model(self, df, predictions):
        """
        Evaluate model performance against ground-truth labels if available.
        
        Calculates various performance metrics including:
        - Accuracy: Overall correctness
        - Precision: Of predicted frauds, how many are actually frauds
        - Recall: Of actual frauds, how many were detected
        - F1-Score: Harmonic mean of precision and recall
        - Confusion Matrix: Detailed breakdown of predictions
        
        Args:
            df (pandas.DataFrame): Original transaction data with ground-truth labels
            predictions (array): Model predictions (-1 for fraud, 1 for normal)
            
        Returns:
            dict: Dictionary containing all performance metrics, or None if no labels available
        """
        if not self.label_column or self.label_column not in df.columns:
            return None
        
        print("\n" + "="*60)
        print("MODEL PERFORMANCE EVALUATION")
        print("="*60)
        
        # Get ground-truth labels
        true_labels = df[self.label_column].values
        
        # Convert predictions from {-1, 1} to {1, 0} (fraud=1, normal=0)
        pred_binary = (predictions == -1).astype(int)
        
        # Try to convert true labels to binary format
        # Handle various label formats: 1/0, True/False, 'fraud'/'normal', etc.
        if true_labels.dtype == 'object' or true_labels.dtype.name == 'category':
            # String labels - convert to binary
            true_labels_str = true_labels.astype(str).str.lower()
            # Check common fraud indicators
            fraud_indicators = ['fraud', 'fraudulent', '1', 'true', 'yes', 'anomaly']
            true_binary = np.array([1 if any(ind in label for ind in fraud_indicators) else 0 
                                   for label in true_labels_str])
        else:
            # Numeric labels - assume 1=fraud, 0=normal (or convert if needed)
            unique_vals = np.unique(true_labels)
            if len(unique_vals) == 2:
                # Binary labels - normalize to 0 and 1
                true_binary = (true_labels == unique_vals[1]).astype(int)
            else:
                print("⚠ Warning: Ground-truth labels have more than 2 unique values")
                print(f"   Unique values: {unique_vals}")
                # Assume anything > 0 is fraud
                true_binary = (true_labels > 0).astype(int)
        
        # Calculate confusion matrix components
        true_positives = np.sum((pred_binary == 1) & (true_binary == 1))
        true_negatives = np.sum((pred_binary == 0) & (true_binary == 0))
        false_positives = np.sum((pred_binary == 1) & (true_binary == 0))
        false_negatives = np.sum((pred_binary == 0) & (true_binary == 1))
        
        # Calculate metrics
        total = len(true_binary)
        accuracy = (true_positives + true_negatives) / total
        
        # Precision: Of predicted frauds, how many are actually frauds
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        
        # Recall (Sensitivity): Of actual frauds, how many were detected
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        
        # Specificity: Of actual normals, how many were correctly identified
        specificity = true_negatives / (true_negatives + false_positives) if (true_negatives + false_positives) > 0 else 0
        
        # F1-Score: Harmonic mean of precision and recall
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Display results
        print(f"\nGround-truth label column: '{self.label_column}'")
        print(f"Total samples: {total:,}")
        print(f"Actual frauds in dataset: {np.sum(true_binary):,} ({np.sum(true_binary)/total*100:.2f}%)")
        print(f"Actual normals in dataset: {np.sum(true_binary==0):,} ({np.sum(true_binary==0)/total*100:.2f}%)")
        
        print("\n" + "-"*60)
        print("PERFORMANCE METRICS:")
        print("-"*60)
        print(f"Accuracy:    {accuracy*100:6.2f}%  (Overall correctness)")
        print(f"Precision:   {precision*100:6.2f}%  (Fraud predictions that are correct)")
        print(f"Recall:      {recall*100:6.2f}%  (Actual frauds detected)")
        print(f"Specificity: {specificity*100:6.2f}%  (Actual normals detected)")
        print(f"F1-Score:    {f1_score*100:6.2f}%  (Balance of precision & recall)")
        
        print("\n" + "-"*60)
        print("CONFUSION MATRIX:")
        print("-"*60)
        print("                    Predicted")
        print("                 Normal  Fraud")
        print(f"Actual Normal   {true_negatives:6,}  {false_positives:6,}")
        print(f"       Fraud    {false_negatives:6,}  {true_positives:6,}")
        print("-"*60)
        
        # Store metrics in a dictionary
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'f1_score': f1_score,
            'true_positives': true_positives,
            'true_negatives': true_negatives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'total_samples': total,
            'actual_frauds': np.sum(true_binary),
            'actual_normals': np.sum(true_binary == 0)
        }
        
        return metrics
    
    def generate_report(self, df, predictions, scores, output_file=None, top_n=20):
        """
        Create a comprehensive report of fraud detection results.
        
        This function analyzes the detection results and presents them in a
        user-friendly format, showing:
        - Overall statistics (how many transactions were flagged)
        - Details of the most suspicious transactions
        - Option to save full results to a CSV file
        
        Args:
            df (pandas.DataFrame): Original transaction data
            predictions (array): Anomaly predictions (-1 for fraud, 1 for normal)
            scores (array): Anomaly scores for each transaction
            output_file (str, optional): Path to save results CSV file
            top_n (int): Number of top suspicious transactions to display (default: 20)
        """
        print("\n" + "="*60)
        print("FRAUD DETECTION REPORT")
        print("="*60)
        
        # Calculate overall statistics
        total_transactions = len(predictions)
        fraudulent_count = np.sum(predictions == -1)
        normal_count = total_transactions - fraudulent_count
        fraud_percentage = (fraudulent_count / total_transactions) * 100
        
        # Display summary statistics
        print(f"\nTotal Transactions Analyzed: {total_transactions:,}")
        print(f"Normal Transactions: {normal_count:,} ({100-fraud_percentage:.2f}%)")
        print(f"Potentially Fraudulent: {fraudulent_count:,} ({fraud_percentage:.2f}%)")
        print("-"*60)
        
        # Display details of fraudulent transactions
        if fraudulent_count > 0:
            print(f"\n⚠ TOP {min(top_n, fraudulent_count)} SUSPICIOUS TRANSACTIONS:")
            print("-"*60)
            
            # Get indices of all fraudulent transactions
            fraud_indices = np.where(predictions == -1)[0]
            fraud_scores = scores[fraud_indices]
            
            # Sort by anomaly score (most suspicious first)
            sorted_indices = fraud_indices[np.argsort(fraud_scores)]
            
            # Display the top N most suspicious transactions
            for idx, orig_idx in enumerate(sorted_indices[:top_n], 1):
                print(f"\n{idx}. Anomaly Score: {scores[orig_idx]:.4f}")
                row = df.iloc[orig_idx]
                
                # Show the first 5 features to avoid overwhelming output
                for col in self.feature_columns[:5]:
                    print(f"   {col}: {row[col]}")
                
                # Indicate if there are more features not shown
                if len(self.feature_columns) > 5:
                    print(f"   ... and {len(self.feature_columns)-5} more features")
            
            # Indicate if there are more fraudulent transactions not displayed
            if fraudulent_count > top_n:
                print(f"\n... and {fraudulent_count - top_n:,} more potentially fraudulent transactions")
        else:
            print("\n✓ No fraudulent transactions detected.")
        
        # Save complete results to CSV file if requested
        if output_file:
            print(f"\nSaving results to '{output_file}'...")
            
            # Create result DataFrame with all original data plus fraud indicators
            result_df = df.copy()
            result_df['anomaly_score'] = scores
            result_df['is_fraudulent'] = predictions == -1
            result_df['fraud_flag'] = result_df['is_fraudulent'].map(
                {True: 'FRAUD', False: 'NORMAL'}
            )
            
            # For very large files, use compression to save disk space
            if len(result_df) > 100000:
                output_file_compressed = output_file.replace('.csv', '.csv.gz')
                result_df.to_csv(output_file_compressed, index=False, compression='gzip')
                print(f"✓ Results saved (compressed): {output_file_compressed}")
            else:
                result_df.to_csv(output_file, index=False)
                print(f"✓ Results saved: {output_file}")
        
        print("\n" + "="*60)