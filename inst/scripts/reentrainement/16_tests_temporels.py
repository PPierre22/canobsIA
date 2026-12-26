###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 16 (test) : modèles temporels sur la série de chaque couronne
#
#   Auteur : PPierre22
#
#   Deux modèles, appris en validation croisée spatiale (5 plis : 3 pour
#   apprendre, 1 pour l'arrêt et les seuils F1, 1 pour le test) :
#     - "gru"  : réseau récurrent bidirectionnel léger sur les résumés de
#                couronne du modèle « tout combiné » (scores du niveau A :
#                moyenne, écart-type, q10, q90 par étage + couleur) ;
#     - "cnn"  : réseau convolutif temporel (type TempCNN, 3 couches, noyau 5)
#                sur les moyennes DINOv3 + couleur de chaque couronne et date.
#   Entrées supplémentaires : écart en jours avec la date précédente,
#   indicateur décidu, site. Les dates elles-mêmes ne sont jamais des
#   prédicteurs.
#   Entrées : modele_15/hmm_predictions.csv (labels, plis, prédictions de
#   référence), .cache/seq_resumes.parquet, .cache/seq_moyennes.parquet.
#   Utilisation : exec(open("16_tests_temporels.py").read()); d = cv("moyennes", "cnn")
#
###############################################################################
import numpy as np, pandas as pd, torch, torch.nn as nn, time
torch.set_num_threads(4)
CL = ["L", "D", "F", "DL"]

def charger(kind):
    p = pd.read_csv("modele_15/hmm_predictions.csv", dtype={"id": str})
    p["date"] = p["date"].astype(str)
    if kind == "resumes":
        x = pd.read_parquet(".cache/seq_resumes.parquet"); x["id"] = x["id"].astype(str); x["date"] = x["date"].astype(str)
        x = x.drop(columns=["pli_spatial"])
        x["c_rcc_sd"] = x["c_rcc_sd"].fillna(0)
    else:
        x = pd.read_parquet(".cache/seq_moyennes.parquet").drop(columns=["n"])
    d = p.merge(x, on=["site", "id", "date"], how="inner")
    feats = [c for c in x.columns if c not in ("site", "id", "date")]
    return d, feats

def sequences(d, feats):
    d = d.sort_values(["arbre", "date"]).reset_index(drop=True)
    dt = pd.to_datetime(d["date"])
    gap = dt.groupby(d["arbre"]).diff().dt.days.fillna(60).clip(0, 120).values
    doy = dt.dt.dayofyear.values  # pas utilisé comme prédicteur (les dates ne sont jamais des prédicteurs)
    extra = np.column_stack([np.log1p(gap) / np.log1p(120),
                             (d["groupe"] == "Decidue").astype(float), (d["site"] == "Bouamir").astype(float)])
    y = d["label"].map({c: i for i, c in enumerate(CL)}).fillna(-1).astype(int).values
    arbres = d["arbre"].values
    idx = [np.where(arbres == a)[0] for a in pd.unique(arbres)]
    return d, d[feats].values.astype(np.float32), extra.astype(np.float32), y, idx

class GRU(nn.Module):
    def __init__(s, n_in, h=32):
        super().__init__(); s.rnn = nn.GRU(n_in, h, batch_first=True, bidirectional=True); s.out = nn.Linear(2 * h, 4)
    def forward(s, x): return s.out(s.rnn(x)[0])

class TempCNN(nn.Module):
    def __init__(s, n_in, h=64, k=5, drop=0.3):
        super().__init__()
        L = []
        for i in range(3):
            L += [nn.Conv1d(n_in if i == 0 else h, h, k, padding=k // 2), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
        s.conv = nn.Sequential(*L); s.out = nn.Conv1d(h, 4, 1)
    def forward(s, x): return s.out(s.conv(x.transpose(1, 2))).transpose(1, 2)

def lot(ids, idx, X, E, y):
    T = max(len(idx[i]) for i in ids); n = len(ids); F = X.shape[1] + E.shape[1]
    xb = np.zeros((n, T, F), np.float32); yb = -np.ones((n, T), np.int64)
    for j, i in enumerate(ids):
        r = idx[i]; xb[j, :len(r)] = np.hstack([X[r], E[r]]); yb[j, :len(r)] = y[r]
    return torch.from_numpy(xb), torch.from_numpy(yb)

def predire(m, ids, idx, X, E, n):
    m.eval(); P = np.zeros((n, 4), np.float32)
    with torch.no_grad():
        for b in range(0, len(ids), 64):
            bi = ids[b:b + 64]; xb, _ = lot(bi, idx, X, E, np.zeros(n, int))
            pr = torch.softmax(m(xb), -1).numpy()
            for j, i in enumerate(bi): P[idx[i]] = pr[j, :len(idx[i])]
    return P

def f1(lab, pr, k):
    tp = np.sum((lab == k) & (pr == k)); return 2 * tp / max(2 * tp + np.sum((lab != k) & (pr == k)) + np.sum((lab == k) & (pr != k)), 1)

def seuil(y, p):
    if y.all() or not y.any(): return 0.5
    cand = np.unique(np.quantile(p, np.arange(0.01, 0.999, 0.0025)))
    best, bt = -1, 0.5
    for t in cand:
        pr = p > t; tp = np.sum(pr & y); f = 2 * tp / max(2 * tp + (y.sum() - tp) + (pr.sum() - tp), 1)
        if f > best: best, bt = f, t
    return bt

def etages(P):
    return np.column_stack([P[:, 1], P[:, 2] / np.maximum(1 - P[:, 1], 1e-9), P[:, 3] / np.maximum(P[:, 0] + P[:, 3], 1e-9)])

def decide(P, s):
    a = etages(P); o = np.array(["L"] * len(P), dtype=object)
    o[a[:, 2] > s[2]] = "DL"; o[a[:, 1] > s[1]] = "F"; o[a[:, 0] > s[0]] = "D"; return o

def seuils(P, lab):
    a = etages(P); s = [seuil(lab == "D", a[:, 0])]
    g = lab != "D"; s.append(seuil(lab[g] == "F", a[g, 1])); g = np.isin(lab, ["L", "DL"]); s.append(seuil(lab[g] == "DL", a[g, 2])); return s

def cv(kind, arch, epochs=40, graine=1):
    torch.manual_seed(graine); np.random.seed(graine)
    d, feats = charger(kind); d, X, E, y, idx = sequences(d, feats)
    pli = np.array([d["pli_spatial"].values[r[0]] for r in idx]); lab = d["label"].fillna("").values
    pred = np.array([""] * len(d), dtype=object); P_all = np.zeros((len(d), 4), np.float32); t0 = time.time()
    for k in range(1, 6):
        autres = [j for j in range(1, 6) if j != k]; kv = autres[(k) % 4]          # un pli de validation parmi les 4
        tr = [i for i in range(len(idx)) if pli[i] not in (k, kv)]; va = [i for i in range(len(idx)) if pli[i] == kv]
        te = [i for i in range(len(idx)) if pli[i] == k]
        rtr = np.concatenate([idx[i] for i in tr]); mu = X[rtr].mean(0); sd = X[rtr].std(0) + 1e-6
        Xs = (X - mu) / sd
        cnt = np.bincount(y[rtr][y[rtr] >= 0], minlength=4); w = torch.tensor((cnt.sum() / (4 * cnt)) ** 0.5, dtype=torch.float32)
        m = (GRU if arch == "gru" else TempCNN)(Xs.shape[1] + E.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
        best, best_state, patience = -1, None, 0
        for ep in range(epochs):
            m.train(); perm = np.random.permutation(tr)
            for b in range(0, len(perm), 32):
                xb, yb = lot(perm[b:b + 32], idx, Xs, E, y); opt.zero_grad()
                l = lossf(m(xb).reshape(-1, 4), yb.reshape(-1)); l.backward(); opt.step()
            Pv = predire(m, va, idx, Xs, E, len(d)); rv = np.concatenate([idx[i] for i in va]); lv = lab[rv]; ok = np.isin(lv, CL)
            s = seuils(Pv[rv][ok], lv[ok]); pv = decide(Pv[rv][ok], s); sc = np.mean([f1(lv[ok], pv, c) for c in ["D", "F", "DL"]])
            if sc > best: best, best_state, best_s, patience = sc, {kk: vv.clone() for kk, vv in m.state_dict().items()}, s, 0
            else:
                patience += 1
                if patience >= 6: break
        m.load_state_dict(best_state)
        Pt = predire(m, te, idx, Xs, E, len(d)); rt = np.concatenate([idx[i] for i in te])
        pred[rt] = decide(Pt[rt], best_s); P_all[rt] = Pt[rt]
        print(f"{kind}/{arch} pli {k}: validation {best:.3f}, {ep + 1} époques, {time.time() - t0:.0f} s", flush=True)
    d["seq"] = pred
    for i, c in enumerate(CL): d["p" + c] = P_all[:, i]
    return d
