from sklearn.metrics import precision_score
import numpy as np

def precision_at_n(y_true, scores):
    """
    Computes precision@n based on anomaly scores.
    Top N are flagged as anomalies, where N = # of true anomalies.
    """
    outlier_ratio = np.count_nonzero(y_true) / len(y_true)
    threshold = np.percentile(scores, 100 * (1 - outlier_ratio))
    predictions = (scores > threshold).astype(int)
    return precision_score(y_true, predictions)