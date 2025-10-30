mport numpy as np
from sklearn.metrics import precision_recall_fscore_support

# Note: sklearn's precision_recall_fscore_support can compute from y_true and y_pred,
# but since we have confusion matrix, we can compute manually or derive y_true/y_pred.
# For simplicity, I'll compute manually using numpy.

def compute_classification_report(conf_matrix, labels):
    """
    Compute precision, recall, F1, support from confusion matrix.
    conf_matrix: np.array where rows are true labels, columns predicted.
    labels: list of class names.
    """
    n_classes = len(labels)
    tp = np.diag(conf_matrix)
    fp = np.sum(conf_matrix, axis=0) - tp
    fn = np.sum(conf_matrix, axis=1) - tp
    support = np.sum(conf_matrix, axis=1)
   
    precision = np.zeros(n_classes)
    recall = np.zeros(n_classes)
    f1 = np.zeros(n_classes)
   
    for i in range(n_classes):
        if tp[i] + fp[i] > 0:
            precision[i] = tp[i] / (tp[i] + fp[i])
        if tp[i] + fn[i] > 0:
            recall[i] = tp[i] / (tp[i] + fn[i])
        if precision[i] + recall[i] > 0:
            f1[i] = 2 * precision[i] * recall[i] / (precision[i] + recall[i])
   
    # Macro avg
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
   
    # Weighted avg
    total_support = np.sum(support)
    weighted_precision = np.sum(precision * support) / total_support if total_support > 0 else 0
    weighted_recall = np.sum(recall * support) / total_support if total_support > 0 else 0
    weighted_f1 = np.sum(f1 * support) / total_support if total_support > 0 else 0
   
    # Accuracy
    accuracy = np.sum(tp) / total_support if total_support > 0 else 0
   
    # Print report
    print("Classification Report")
    print(f"{'Category':<45} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    for i, label in enumerate(labels):
        print(f"{label:<45} {precision[i]:<10.4f} {recall[i]:<10.4f} {f1[i]:<10.4f} {support[i]:<10}")
   
    print(f"{'macro avg':<45} {macro_precision:<10.4f} {macro_recall:<10.4f} {macro_f1:<10.4f} {total_support:<10}")
    print(f"{'weighted avg':<45} {weighted_precision:<10.4f} {weighted_recall:<10.4f} {weighted_f1:<10.4f} {total_support:<10}")
    print(f"{'accuracy':<45} {'':<10} {'':<10} {accuracy:<10.4f} {total_support:<10}")

# Income confusion matrix (10x10)
# Rows: true, Columns: predicted, order as given
income_labels = [
    "0 - Respondent is unemployed or not earning",
    "Up to ₹1,000",
    "₹1,001 – ₹3,000",
    "₹10,001 – ₹12500",
    "₹12501 – ₹15,000",
    "₹15,001 – ₹17,500",
    "₹17501 – ₹20,000",
    "₹3,001 – ₹5,000",
    "₹5,001 – ₹7,500",
    "₹7,501 – ₹10,000"
]

income_cm = np.array([
    [362, 7, 36, 23, 41, 1, 4, 41, 39, 57],
    [10, 1, 4, 2, 1, 0, 0, 3, 1, 1],
    [47, 3, 16, 2, 6, 0, 2, 10, 13, 15],
    [38, 0, 9, 122, 117, 4, 19, 25, 47, 57],
    [48, 0, 14, 111, 117, 9, 22, 20, 44, 72],
    [0, 0, 0, 4, 7, 1, 5, 1, 0, 3],
    [3, 0, 0, 11, 13, 8, 21, 0, 9, 13],
    [33, 5, 11, 16, 16, 1, 3, 23, 28, 31],
    [30, 2, 15, 19, 31, 1, 5, 22, 44, 49],
    [60, 5, 13, 43, 66, 6, 26, 32, 47, 75]
])

print("Income Report:")
compute_classification_report(income_cm, income_labels)

# Rent confusion matrix (7x7)
rent_labels = [
    "Less than 1,000",
    "More than ₹ 5,000",
    "₹ 1,001 – 1,500",
    "₹ 1,501 – 2,000",
    "₹ 2,001 – 3,000",
    "₹ 3,001 - 4,000",
    "₹ 4,001 – 5,000"
]

rent_cm = np.array([
    [218, 30, 47, 68, 65, 29, 14],
    [27, 19, 27, 23, 23, 12, 10],
    [73, 17, 48, 75, 90, 40, 15],
    [102, 40, 63, 193, 149, 86, 26],
    [66, 22, 58, 114, 134, 70, 18],
    [43, 15, 44, 62, 80, 32, 17],
    [15, 15, 16, 20, 14, 12, 4]
])

print("\nRent Report:")
compute_classification_report(rent_cm, rent_labels)

# For ROC curves: As noted, these require probabilities, not just confusion matrices.
# If you have y_prob (probabilities), you can use sklearn.metrics.roc_curve for binary,
# or for multi-class, one-vs-rest with roc_auc_score.
# Example skeleton (assuming binary for simplicity):
# from sklearn.metrics import roc_curve, auc
# fpr, tpr, _ = roc_curve(y_true, y_prob)
# roc_auc = auc(fpr, tpr)
# Then plot with matplotlib.