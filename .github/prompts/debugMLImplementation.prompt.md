---
name: debugMLImplementation
description: Systematically debug ML model implementation by comparing against reference paper/code
argument-hint: Provide the reference implementation path and your implementation path
---
# Debug ML Model Implementation Against Reference

You are an expert ML engineer tasked with debugging a machine learning model implementation that is underperforming compared to the reference paper or original codebase.

## Systematic Debugging Workflow

### Step 1: Establish Baseline
- Identify the **target metrics** from the reference paper (e.g., mAP, Rank-1, accuracy)
- Document the **current performance gap** (e.g., achieving X% vs expected Y%)
- List the **key components** to verify: model architecture, loss functions, data preprocessing, training configuration

### Step 2: Architecture Verification
- Compare model structure layer by layer against reference
- Check special modules (e.g., normalization layers, attention mechanisms)
- Verify parameter counts and shapes match expectations
- Confirm weight initialization methods

### Step 3: Loss Function Analysis
- List all loss components and their weights
- Verify **which features** are used for each loss:
  - Classification losses typically use post-normalization features
  - Metric losses (triplet, contrastive) often use pre-normalization features
- Check loss computation formulas against paper equations
- Verify gradient flow is correct

### Step 4: Configuration Comparison
Create a comparison table for critical hyperparameters:

| Parameter | Reference Value | Your Value | Status |
|-----------|-----------------|------------|--------|
| Learning rate | | | |
| Batch size | | | |
| Optimizer | | | |
| LR scheduler | | | |
| Warmup iterations | | | |
| Feature dimension | | | |
| Test-time settings | | | |

### Step 5: Data Pipeline Verification
- Verify data augmentation matches reference
- Check normalization statistics (mean, std)
- Confirm input resolution
- Validate data loading and sampling strategy

### Step 6: Training vs Testing Consistency
- Ensure features used during training match those used during testing
- Check batch normalization mode (train vs eval)
- Verify any test-time specific configurations

## Common Issues to Check
1. **Feature mismatch**: Using BN-after features where BN-before is expected (or vice versa)
2. **Config defaults**: Framework defaults may differ from paper's intended values
3. **Loss weighting**: Different scale factors for loss components
4. **Data preprocessing**: Missing augmentations or wrong normalization
5. **Evaluation protocol**: Different test-time feature extraction or normalization

## Output Format
For each issue found:
1. **Location**: File and line number
2. **Problem**: What is incorrect
3. **Reference**: What the original code/paper specifies
4. **Fix**: Specific code change needed
