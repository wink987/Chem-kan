import torch
import random
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import roc_auc_score


def set_random_seed(seed=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def evaluate(label, output):
    zs_proba = torch.sigmoid(output).detach().cpu().numpy().reshape(-1)
    ts = label.detach().cpu().numpy().astype(int).reshape(-1)
    preds = (zs_proba >= 0.5).astype(int)

    acc = accuracy_score(ts, preds)
    f1 = f1_score(ts, preds, zero_division=0)
    sn = recall_score(ts, preds, zero_division=0)
    ppv = precision_score(ts, preds, zero_division=0)

    conf_matrix = confusion_matrix(ts, preds, labels=[0, 1])
    TN, FP = conf_matrix[0, 0], conf_matrix[0, 1]
    FN, TP = conf_matrix[1, 0], conf_matrix[1, 1]
    sp = TN / (TN + FP) if (TN + FP) else 0.0
    npv = TN / (TN + FN) if (TN + FN) else 0.0

    ccr = (sn + sp) / 2
    mcc = matthews_corrcoef(ts, preds)

    auc = roc_auc_score(ts, zs_proba)

    return acc, f1, sn, sp, ccr, mcc, auc, npv, ppv
