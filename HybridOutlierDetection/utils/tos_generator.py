import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from pyod.models.lof import LOF
from sklearn.metrics import roc_auc_score, precision_score


def compute_roc_prc(y_true, scores):
    roc = roc_auc_score(y_true, scores)
    out_perc = np.count_nonzero(y_true) / len(y_true)
    thresh = np.percentile(scores, 100 * (1 - out_perc))
    preds = (scores > thresh).astype(int)
    prec = precision_score(y_true, preds)
    return roc, prec


def get_TOS_knn(X, y, k_range=[5, 10, 20]):
    scores_list, roc_list, prc_list = [], [], []
    for k in k_range:
        nn = NearestNeighbors(n_neighbors=k)
        nn.fit(X)
        distances, _ = nn.kneighbors(X)
        scores = np.mean(distances, axis=1)
        roc, prc = compute_roc_prc(y, scores)
        scores_list.append(scores.reshape(-1, 1))
        roc_list.append(roc)
        prc_list.append(prc)
    return np.concatenate(scores_list, axis=1), roc_list, prc_list


def get_TOS_lof(X, y, k_range=[5, 10, 20]):
    scores_list, roc_list, prc_list = [], [], []
    for k in k_range:
        model = LOF(n_neighbors=k)
        model.fit(X)
        scores = model.decision_scores_
        roc, prc = compute_roc_prc(y, scores)
        scores_list.append(scores.reshape(-1, 1))
        roc_list.append(roc)
        prc_list.append(prc)
    return np.concatenate(scores_list, axis=1), roc_list, prc_list


def get_TOS_svm(X, y, nu_range=[0.01, 0.1, 0.2]):
    scores_list, roc_list, prc_list = [], [], []
    for nu in nu_range:
        model = OneClassSVM(kernel='rbf', nu=nu)
        model.fit(X)
        scores = -model.decision_function(X)
        roc, prc = compute_roc_prc(y, scores)
        scores_list.append(scores.reshape(-1, 1))
        roc_list.append(roc)
        prc_list.append(prc)
    return np.concatenate(scores_list, axis=1), roc_list, prc_list


def get_TOS_iforest(X, y, n_estimators_list=[50, 100]):
    scores_list, roc_list, prc_list = [], [], []
    for n in n_estimators_list:
        model = IsolationForest(n_estimators=n, random_state=42)
        model.fit(X)
        scores = -model.score_samples(X)
        roc, prc = compute_roc_prc(y, scores)
        scores_list.append(scores.reshape(-1, 1))
        roc_list.append(roc)
        prc_list.append(prc)
    return np.concatenate(scores_list, axis=1), roc_list, prc_list


def get_TOS_loop(X, y, k_range=[5, 10, 20]):
    # Using LOF as proxy for LoOP due to similar behavior
    return get_TOS_lof(X, y, k_range)