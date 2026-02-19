import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    roc_curve, auc, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, cohen_kappa_score
)
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------- CONFIG -----------
IMG_HEIGHT = 64
IMG_WIDTH = 64
BATCH_SIZE = 32
MODEL_FILENAME = 'malaria_cnn_model_binary.h5'
TEST_DATA_DIR = 'cell_images'  # Use validation split for testing
RESULTS_DIR = 'evaluation_results'

os.makedirs(RESULTS_DIR, exist_ok=True)

# ----------- LOAD MODEL -----------
print("[INFO] Loading trained model...")
try:
    model = load_model(MODEL_FILENAME)
    print("[INFO] Model loaded successfully!")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    exit(1)

# ----------- LOAD TEST DATA -----------
print("[INFO] Loading test data...")

test_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

test_generator = test_datagen.flow_from_directory(
    TEST_DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=False,
    seed=42
)

print(f"[INFO] Test samples: {test_generator.samples}")
print(f"[INFO] Class indices: {test_generator.class_indices}")
class_names = list(test_generator.class_indices.keys())

# ----------- PREDICTIONS -----------
print("\n[INFO] Making predictions on test set...")
test_generator.reset()

y_true = test_generator.classes
y_pred_proba = model.predict(test_generator, verbose=1)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

print(f"[INFO] Predictions complete: {len(y_pred)} samples")

# ----------- CONFUSION MATRIX -----------
print("\n[INFO] Generating confusion matrix...")

cm = confusion_matrix(y_true, y_pred)

# Plot confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Raw counts
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'}, ax=axes[0])
axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('True Label', fontsize=12)
axes[0].set_xlabel('Predicted Label', fontsize=12)

# Normalized (percentages)
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Percentage'}, ax=axes[1])
axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('True Label', fontsize=12)
axes[1].set_xlabel('Predicted Label', fontsize=12)

plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# ----------- CLASSIFICATION REPORT -----------
print("\n[INFO] Classification Report:")
print("=" * 70)
report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
print(report)

# Save report
with open(f'{RESULTS_DIR}/classification_report.txt', 'w') as f:
    f.write("=" * 70 + "\n")
    f.write("CLASSIFICATION REPORT\n")
    f.write("=" * 70 + "\n\n")
    f.write(report)

# ----------- ROC CURVE -----------
print("\n[INFO] Generating ROC curve...")

fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
         label='Random Classifier (AUC = 0.5000)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate (Recall)', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curve', 
          fontsize=16, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# ----------- PRECISION-RECALL CURVE -----------
print("[INFO] Generating Precision-Recall curve...")

precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
pr_auc = auc(recall_curve, precision_curve)

plt.figure(figsize=(10, 8))
plt.plot(recall_curve, precision_curve, color='blue', lw=2, 
         label=f'PR curve (AUC = {pr_auc:.4f})')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
plt.legend(loc="lower left", fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/precision_recall_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# ----------- THRESHOLD ANALYSIS -----------
print("[INFO] Analyzing optimal threshold...")

# Find optimal threshold using Youden's J statistic
j_scores = tpr - fpr
optimal_idx = np.argmax(j_scores)
optimal_threshold = thresholds[optimal_idx]
optimal_tpr = tpr[optimal_idx]
optimal_fpr = fpr[optimal_idx]

print(f"\n[INFO] Optimal Threshold Analysis:")
print(f"  Optimal threshold: {optimal_threshold:.4f}")
print(f"  TPR at optimal: {optimal_tpr:.4f}")
print(f"  FPR at optimal: {optimal_fpr:.4f}")
print(f"  Youden's J: {j_scores[optimal_idx]:.4f}")

# Plot threshold analysis
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# TPR and FPR vs Threshold
axes[0].plot(thresholds, tpr, label='TPR (Sensitivity)', color='green', lw=2)
axes[0].plot(thresholds, fpr, label='FPR (1-Specificity)', color='red', lw=2)
axes[0].axvline(optimal_threshold, color='blue', linestyle='--', 
                label=f'Optimal Threshold = {optimal_threshold:.3f}')
axes[0].set_xlabel('Threshold', fontsize=12)
axes[0].set_ylabel('Rate', fontsize=12)
axes[0].set_title('TPR and FPR vs Threshold', fontsize=14, fontweight='bold')
axes[0].legend(loc='best')
axes[0].grid(True, alpha=0.3)

# Youden's J statistic
axes[1].plot(thresholds, j_scores, color='purple', lw=2)
axes[1].axvline(optimal_threshold, color='blue', linestyle='--',
                label=f'Optimal Threshold = {optimal_threshold:.3f}')
axes[1].axhline(j_scores[optimal_idx], color='blue', linestyle=':', alpha=0.5)
axes[1].set_xlabel('Threshold', fontsize=12)
axes[1].set_ylabel("Youden's J Statistic", fontsize=12)
axes[1].set_title("Optimal Threshold Selection", fontsize=14, fontweight='bold')
axes[1].legend(loc='best')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/threshold_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ----------- CALCULATE ALL METRICS -----------
print("\n[INFO] Calculating comprehensive metrics...")

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
specificity = cm[0][0] / (cm[0][0] + cm[0][1])
sensitivity = cm[1][1] / (cm[1][1] + cm[1][0])
mcc = matthews_corrcoef(y_true, y_pred)
kappa = cohen_kappa_score(y_true, y_pred)

# Additional metrics
tn, fp, fn, tp = cm.ravel()
ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
fpr_calc = fp / (fp + tn) if (fp + tn) > 0 else 0
fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
prevalence = (tp + fn) / (tp + tn + fp + fn)

# ----------- DETAILED METRICS REPORT -----------
metrics_report = f"""
{'='*70}
COMPREHENSIVE MODEL EVALUATION REPORT
{'='*70}

BASIC METRICS:
--------------
Accuracy:              {accuracy:.4f} ({accuracy*100:.2f}%)
Precision (PPV):       {precision:.4f}
Recall (Sensitivity):  {recall:.4f}
Specificity:           {specificity:.4f}
F1-Score:              {f1:.4f}

ADVANCED METRICS:
-----------------
Matthews Correlation:  {mcc:.4f}
Cohen's Kappa:         {kappa:.4f}
ROC-AUC Score:         {roc_auc:.4f}
PR-AUC Score:          {pr_auc:.4f}

CONFUSION MATRIX DETAILS:
-------------------------
True Negatives (TN):   {tn:6d}
False Positives (FP):  {fp:6d}
False Negatives (FN):  {fn:6d}
True Positives (TP):   {tp:6d}

Total Samples:         {tn+fp+fn+tp:6d}

RATES:
------
True Positive Rate (TPR/Sensitivity): {sensitivity:.4f}
True Negative Rate (TNR/Specificity): {specificity:.4f}
False Positive Rate (FPR):            {fpr_calc:.4f}
False Negative Rate (FNR):            {fnr:.4f}

Positive Predictive Value (PPV):      {ppv:.4f}
Negative Predictive Value (NPV):      {npv:.4f}

Disease Prevalence:                   {prevalence:.4f}

OPTIMAL THRESHOLD:
------------------
Default Threshold:     0.5000
Optimal Threshold:     {optimal_threshold:.4f}
TPR at Optimal:        {optimal_tpr:.4f}
FPR at Optimal:        {optimal_fpr:.4f}
Youden's J:            {j_scores[optimal_idx]:.4f}

CLASS DISTRIBUTION:
-------------------
{class_names[0]}: {np.sum(y_true == 0):6d} ({np.sum(y_true == 0)/len(y_true)*100:.2f}%)
{class_names[1]}: {np.sum(y_true == 1):6d} ({np.sum(y_true == 1)/len(y_true)*100:.2f}%)

{'='*70}
"""

print(metrics_report)

# Save comprehensive report
with open(f'{RESULTS_DIR}/comprehensive_metrics.txt', 'w') as f:
    f.write(metrics_report)

# ----------- PREDICTION DISTRIBUTION -----------
print("[INFO] Analyzing prediction distribution...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Distribution of predictions by true class
axes[0].hist(y_pred_proba[y_true == 0], bins=50, alpha=0.7, 
            label=f'{class_names[0]} (True)', color='blue', edgecolor='black')
axes[0].hist(y_pred_proba[y_true == 1], bins=50, alpha=0.7, 
            label=f'{class_names[1]} (True)', color='red', edgecolor='black')
axes[0].axvline(0.5, color='green', linestyle='--', linewidth=2, 
               label='Default Threshold (0.5)')
axes[0].axvline(optimal_threshold, color='orange', linestyle='--', linewidth=2,
               label=f'Optimal Threshold ({optimal_threshold:.3f})')
axes[0].set_xlabel('Predicted Probability', fontsize=12)
axes[0].set_ylabel('Frequency', fontsize=12)
axes[0].set_title('Prediction Distribution by True Class', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Box plot
data_to_plot = [y_pred_proba[y_true == 0], y_pred_proba[y_true == 1]]
axes[1].boxplot(data_to_plot, labels=class_names, patch_artist=True,
               boxprops=dict(facecolor='lightblue', color='blue'),
               medianprops=dict(color='red', linewidth=2),
               whiskerprops=dict(color='blue'),
               capprops=dict(color='blue'))
axes[1].axhline(0.5, color='green', linestyle='--', linewidth=2, 
               label='Default Threshold')
axes[1].axhline(optimal_threshold, color='orange', linestyle='--', linewidth=2,
               label='Optimal Threshold')
axes[1].set_ylabel('Predicted Probability', fontsize=12)
axes[1].set_title('Prediction Distribution Box Plot', fontsize=14, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{RESULTS_DIR}/prediction_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# ----------- SAVE SUMMARY -----------
print(f"\n[INFO] All evaluation results saved to '{RESULTS_DIR}/' directory")
print("[INFO] Evaluation complete!")
print("="*70)