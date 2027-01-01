"""Fast ranking metrics for the clustered bootstrap of merge_natural_lowfpr_leakage.py.

Two layers:
  1. fast_roc_auc / fast_average_precision / fast_sens_at_fpr: unweighted drop-in replacements
     for sklearn roc_auc_score, average_precision_score and the roc_curve-based sens_at_fpr.
  2. Weighted versions that evaluate a bootstrap resample through integer multiplicity weights
     (how many times each positive / negative was drawn) instead of materialising the resampled
     arrays. Because a resample only changes multiplicities, the weighted curve over the
     distinct scores of the ORIGINAL arrays equals the curve sklearn computes on the resampled
     arrays (samples with weight 0 drop out; duplicated samples merge into one threshold).

Definitions (binary labels, higher score = positive), matching sklearn:
  * thresholds at distinct score values, scores descending.
  * roc_curve points: fpr = fps / n_neg, tpr = tps / n_pos, with leading (0, 0).
  * roc_auc_score = trapezoidal area under (fpr, tpr).
  * average_precision_score = sum_n (R_n - R_{n-1}) * P_n.
  * sens_at_fpr(alpha) = max tpr over ROC points with fpr <= alpha (+1e-12), else 0.
"""
import numpy as np


def _curve(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")[::-1]
    ys = y[order]
    ss = s[order]
    distinct = np.where(np.diff(ss))[0]
    idx = np.r_[distinct, ys.size - 1]
    tps = np.cumsum(ys)[idx]
    fps = 1 + idx - tps
    return tps.astype(np.float64), fps.astype(np.float64)


def fast_roc_auc(y, s):
    tps, fps = _curve(y, s)
    n_pos = float(np.sum(np.asarray(y) == 1))
    n_neg = float(np.asarray(y).size - n_pos)
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def fast_average_precision(y, s):
    tps, fps = _curve(y, s)
    n_pos = float(np.sum(np.asarray(y) == 1))
    precision = tps / (tps + fps)
    recall = tps / n_pos
    d_recall = np.diff(np.r_[0.0, recall])
    return float(np.sum(d_recall * precision))


def fast_sens_at_fpr(y, s, alpha):
    tps, fps = _curve(y, s)
    n_pos = float(np.sum(np.asarray(y) == 1))
    n_neg = float(np.asarray(y).size - n_pos)
    fpr = np.r_[0.0, fps / n_neg]
    tpr = np.r_[0.0, tps / n_pos]
    ok = fpr <= alpha + 1e-12
    return float(tpr[ok].max()) if np.any(ok) else 0.0


class WeightedFamilyScores:
    """Pre-sorted layout of one (family positives, family negatives) score pair."""

    def __init__(self, sp, sn):
        self.sp = np.asarray(sp, dtype=np.float64)
        self.sn = np.asarray(sn, dtype=np.float64)
        self.n_pos = self.sp.size
        self.n_neg = self.sn.size
        s = np.concatenate([self.sp, self.sn])
        is_pos = np.concatenate([np.ones(self.n_pos, dtype=bool), np.zeros(self.n_neg, dtype=bool)])
        order = np.argsort(-s, kind="mergesort")
        ss = s[order]
        self.is_pos_sorted = is_pos[order]
        # original index within its own array (positive or negative)
        orig = np.concatenate([np.arange(self.n_pos), np.arange(self.n_neg)])
        self.orig_sorted = orig[order]
        # group id of each sorted element among distinct scores
        new_grp = np.r_[True, ss[1:] != ss[:-1]]
        self.grp = np.cumsum(new_grp) - 1
        self.n_grp = int(self.grp[-1]) + 1 if ss.size else 0

    def metrics(self, pos_idx, neg_idx, alphas=(0.01, 0.001, 0.0001)):
        wp = np.bincount(pos_idx, minlength=self.n_pos).astype(np.float64)
        wn = np.bincount(neg_idx, minlength=self.n_neg).astype(np.float64)
        w = np.empty(self.orig_sorted.size, dtype=np.float64)
        w[self.is_pos_sorted] = wp[self.orig_sorted[self.is_pos_sorted]]
        w[~self.is_pos_sorted] = wn[self.orig_sorted[~self.is_pos_sorted]]
        gw = np.bincount(self.grp, weights=w, minlength=self.n_grp)
        gp = np.bincount(self.grp, weights=w * self.is_pos_sorted, minlength=self.n_grp)
        gn = gw - gp
        keep = gw > 0
        keep_idx = keep
        tps = np.cumsum(gp[keep])
        fps = np.cumsum(gn[keep])
        n_pos = float(wp.sum())
        n_neg = float(wn.sum())
        tpr = np.r_[0.0, tps / n_pos]
        fpr = np.r_[0.0, fps / n_neg]
        auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
        prec_den = tps + fps
        precision = np.divide(tps, prec_den, out=np.zeros_like(tps), where=prec_den > 0)
        recall = tps / n_pos
        ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
        out = {"auroc": auc, "auprc": ap}
        # sklearn roc_curve(drop_intermediate=True) removes interior thresholds whose point is
        # collinear with its neighbours, detected as zero second difference of both fps and tps.
        fps_k = fps
        tps_k = tps
        if fps_k.shape[0] > 2:
            dm = np.zeros(fps_k.shape[0], dtype=bool)
            dm[0] = True
            dm[-1] = True
            dm[1:-1] = (np.diff(fps_k, n=2) != 0) | (np.diff(tps_k, n=2) != 0)
            fps_k = fps_k[dm]
            tps_k = tps_k[dm]
        fpr_d = np.r_[0.0, fps_k / n_neg]
        tpr_d = np.r_[0.0, tps_k / n_pos]
        for a in alphas:
            ok = fpr_d <= a + 1e-12
            out[f"sens_at_fpr_{a:g}"] = float(tpr_d[ok].max()) if np.any(ok) else 0.0
        return out
