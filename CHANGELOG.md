# Changelog

## October 5, 2025 - Ground-Truth Label Support

### New Features

#### 1. Ground-Truth Label Column Support
- Added ability to specify a column containing ground-truth fraud labels
- The specified label column is automatically excluded from model training features
- Prevents data leakage by ensuring the model doesn't train on the actual labels

**Usage:**
```bash
python main.py transactions.csv -l is_fraud
python main.py transactions.csv --label-column fraud_label
```

#### 2. Model Performance Evaluation
When ground-truth labels are provided, the program now calculates and displays:

**Performance Metrics:**
- **Accuracy**: Overall percentage of correct predictions
- **Precision**: Of transactions flagged as fraud, what percentage are actually fraud
- **Recall (Sensitivity)**: Of actual frauds, what percentage were detected
- **Specificity**: Of actual normals, what percentage were correctly identified
- **F1-Score**: Harmonic mean of precision and recall (balanced metric)

**Confusion Matrix:**
- True Positives: Correctly identified frauds
- True Negatives: Correctly identified normal transactions
- False Positives: Normal transactions incorrectly flagged as fraud
- False Negatives: Fraudulent transactions that were missed

**Example Output:**
```
============================================================
MODEL PERFORMANCE EVALUATION
============================================================

Ground-truth label column: 'is_fraud'
Total samples: 1,000
Actual frauds in dataset: 100 (10.00%)
Actual normals in dataset: 900 (90.00%)

------------------------------------------------------------
PERFORMANCE METRICS:
------------------------------------------------------------
Accuracy:     98.40%  (Overall correctness)
Precision:    92.00%  (Fraud predictions that are correct)
Recall:       92.00%  (Actual frauds detected)
Specificity:  99.11%  (Actual normals detected)
F1-Score:     92.00%  (Balance of precision & recall)

------------------------------------------------------------
CONFUSION MATRIX:
------------------------------------------------------------
                    Predicted
                 Normal  Fraud
Actual Normal      892       8
       Fraud         8      92
------------------------------------------------------------
```

### Technical Changes

#### `fraud_detector.py`
1. **Updated `__init__` method**:
   - Added `label_column` parameter (default: None)
   - Stores the label column name for later use

2. **Updated `preprocess_data` method**:
   - Checks if label column exists in the dataset
   - Excludes label column from numerical features used for training
   - Displays confirmation message when label column is excluded

3. **New `evaluate_model` method**:
   - Validates that label column exists in the dataset
   - Handles various label formats (0/1, True/False, 'fraud'/'normal', etc.)
   - Calculates confusion matrix components
   - Computes all performance metrics
   - Displays formatted evaluation results
   - Returns metrics dictionary for programmatic access

#### `main.py`
1. **Added command-line argument**:
   - `-l` or `--label-column`: Specify ground-truth label column name

2. **Updated workflow**:
   - Passes `label_column` parameter to FraudDetector initialization
   - Calls `evaluate_model()` after anomaly detection if labels are provided
   - Updated help text with new examples

3. **Enhanced help examples**:
   - Added examples showing label column usage
   - Updated notes to mention evaluation capability

#### `generate_sample_data.py`
1. **Added ground-truth labels**:
   - Normal transactions: `is_fraud = 0`
   - Fraudulent transactions: `is_fraud = 1`
   - Labels are included in the generated CSV file

2. **Updated usage instructions**:
   - Shows both standard and evaluation mode examples

#### `README.md`
1. **Updated documentation**:
   - Added `-l/--label-column` to command-line arguments
   - Added new usage examples with labels
   - Documented CSV format with ground-truth labels
   - Added performance metrics explanation
   - Updated output section to include evaluation metrics

### Backward Compatibility
- All existing functionality remains unchanged
- Label column support is completely optional
- Programs runs normally without the `-l` argument
- No breaking changes to existing code or usage patterns

### Testing
Tested with:
- ✅ Dataset with ground-truth labels (evaluation mode)
- ✅ Dataset without specifying label column (standard mode)
- ✅ Various label formats (numeric, boolean, string)
- ✅ Edge cases (missing label column, invalid column name)

### Benefits
1. **Educational Value**: Helps understand model performance with real metrics
2. **Model Tuning**: Allows adjusting contamination parameter based on actual performance
3. **Validation**: Confirms the model is working correctly on known data
4. **Business Impact**: Demonstrates real-world accuracy for stakeholders
5. **Debugging**: Helps identify if the model needs improvement

### Future Enhancements
Potential additions based on this foundation:
- ROC curve and AUC score calculation
- Precision-recall curves
- Cross-validation support
- Model comparison with different algorithms
- Export evaluation metrics to file
