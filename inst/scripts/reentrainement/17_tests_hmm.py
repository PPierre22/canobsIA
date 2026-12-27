###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 17 (test) : lissage HMM des prédictions croisées de 13
#
#   Auteur : PPierre22
#
#   Une seule matrice de transitions entre L, D, F et D-L (pas de tempérament),
#   comptée sur les labels successifs des plis d'apprentissage, pseudo-compte
#   0,5 sur la diagonale. Une série est coupée après plus de 60 jours sans image.
#   Émissions = probabilités du modèle à la puissance alpha (alpha choisi sur
#   les plis d'apprentissage), lissage avant-arrière, seuils F1 réglés à nouveau
#   sur les plis d'apprentissage.
#   Entrée : modele_13/predictions_croisees.csv (colonnes L, D, F, DL, label5).
#   Exemple : p["label"] = p["label5"]; p["arbre"] = p["site"] + "_" + p["id"]
#             d, info = hmm_cv(p)
#
###############################################################################
# HMM v2 : une seule matrice de transitions (sans tempérament), lissage avant-arrière
import numpy as np, pandas as pd
CL = ["L", "D", "F", "DL"]

def f1(lab, pr, k):
    tp = np.sum((lab == k) & (pr == k)); return 2 * tp / max(2 * tp + np.sum((lab != k) & (pr == k)) + np.sum((lab == k) & (pr != k)), 1)
def seuil(y, p):
    if y.all() or not y.any(): return 0.5
    best, bt = -1, 0.5
    for t in np.unique(np.quantile(p, np.arange(0.01, 0.999, 0.0025))):
        pr = p > t; tp = np.sum(pr & y); f = 2 * tp / max(2 * tp + (y.sum() - tp) + (pr.sum() - tp), 1)
        if f > best: best, bt = f, t
    return bt
def etages(P): return np.column_stack([P[:, 1], P[:, 2] / np.maximum(1 - P[:, 1], 1e-9), P[:, 3] / np.maximum(P[:, 0] + P[:, 3], 1e-9)])
def decide(P, s):
    a = etages(P); o = np.array(["L"] * len(P), dtype=object)
    o[a[:, 2] > s[2]] = "DL"; o[a[:, 1] > s[1]] = "F"; o[a[:, 0] > s[0]] = "D"; return o
def seuils(P, lab):
    a = etages(P); s = [seuil(lab == "D", a[:, 0])]
    g = lab != "D"; s.append(seuil(lab[g] == "F", a[g, 1])); g = np.isin(lab, ["L", "DL"]); s.append(seuil(lab[g] == "DL", a[g, 2])); return s

def segments(d, gap_max=60):
    """indices des séquences : un arbre, coupé quand deux images sont séparées de plus de gap_max jours"""
    dt = pd.to_datetime(d["date"]); new = (d["arbre"] != d["arbre"].shift()) | (dt.diff().dt.days > gap_max)
    seg = new.cumsum().values; return [np.where(seg == s)[0] for s in np.unique(seg)]

def transitions(d, segs, ok_arbre):
    lab = d["label"].map({c: i for i, c in enumerate(CL)}).values; C = np.diag(np.full(4, 0.5))
    for r in segs:
        if not ok_arbre[r[0]]: continue
        l = lab[r]
        for a, b in zip(l[:-1], l[1:]):
            if not (np.isnan(a) or np.isnan(b)): C[int(a), int(b)] += 1
    return C / C.sum(1, keepdims=True)

def lisser(P, segs, A, alpha, pi):
    out = np.zeros_like(P)
    for r in segs:
        e = np.clip(P[r], 1e-6, 1) ** alpha; T = len(r); fw = np.zeros((T, 4)); bw = np.ones((T, 4))
        f = pi * e[0]; fw[0] = f / f.sum()
        for t in range(1, T): f = (fw[t - 1] @ A) * e[t]; fw[t] = f / f.sum()
        for t in range(T - 2, -1, -1): b = A @ (e[t + 1] * bw[t + 1]); bw[t] = b / b.sum()
        g = fw * bw; out[r] = g / g.sum(1, keepdims=True)
    return out

def hmm_cv(d, alphas=(1, 2, 3, 4, 6)):
    d = d.sort_values(["arbre", "date"]).reset_index(drop=True); segs = segments(d)
    P = d[CL].values.astype(float); P = P / P.sum(1, keepdims=True); lab = d["label"].fillna("").values
    pred = np.array([""] * len(d), dtype=object); info = []
    for k in sorted(d["pli_spatial"].unique()):
        tr = (d["pli_spatial"] != k).values; A = transitions(d, segs, tr)
        pi = np.bincount(d.loc[tr & d.label.isin(CL), "label"].map({c: i for i, c in enumerate(CL)}), minlength=4) / (tr & d.label.isin(CL).values).sum()
        best = (-1, None, None)
        for a in alphas:
            S = lisser(P, segs, A, a, pi); m = tr & np.isin(lab, CL); s = seuils(S[m], lab[m]); pr = decide(S[m], s)
            sc = np.mean([f1(lab[m], pr, c) for c in ["D", "F", "DL"]])
            if sc > best[0]: best = (sc, a, s, S)
        te = (d["pli_spatial"] == k).values; pred[te] = decide(best[3][te], best[2]); info.append((k, best[1], np.round(A, 3)))
    d["hmm"] = pred; return d, info
