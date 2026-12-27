###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 16 (test) : modèles temporels sur la série de chaque couronne
#
#   Auteur : PPierre22
#
#   Version 2 : sans tempérament (non disponible a priori). Entrées : moyennes
#   DINOv3 + couleur par couronne et date, écart en jours avec l'image
#   précédente, site. Les dates ne sont jamais des prédicteurs.
#   - TempCNNw : 3 couches convolutives, fenêtre exacte (avant, après) en dates ;
#     espèce en option (embedding).
#   - EspaceTemps : 5 points par couronne-date, combinés par attention apprise
#   - GRUs : réseau récurrent bidirectionnel léger (32 unités), lit toute la
#     série de la couronne (cv_v2(..., arch="gru")).
#   - tests_durs : année 2025 jamais vue et site de Bouamir jamais vu.
#     (ou moyenne), puis TempCNNw.
#   Validation croisée spatiale (5 plis : 3 apprentissage, 1 arrêt + seuils F1,
#   1 test).
#   Entrées : modele_15/hmm_predictions.csv, .cache/seq_moyennes.parquet,
#   .cache/points_meta.csv + .cache/points_X.f32 (exportés de passe1.rds).
#   Exemple : data = charger_v2(); pred, P = cv_v2(data, 2, 2)
#
###############################################################################
# Modèles temporels v2 : sans tempérament, fenêtre (avant, après) exacte, espèce en option
import numpy as np, pandas as pd, torch, torch.nn as nn, time
CL = ["L", "D", "F", "DL"]

def charger_v2():
    p = pd.read_csv("modele_15/hmm_predictions.csv", dtype={"id": str}); p["date"] = p["date"].astype(str)
    x = pd.read_parquet(".cache/seq_moyennes.parquet").drop(columns=["n"])
    d = p.merge(x, on=["site", "id", "date"], how="inner")
    feats = [c for c in x.columns if c not in ("site", "id", "date")]
    d = d.sort_values(["arbre", "date"]).reset_index(drop=True)
    dt = pd.to_datetime(d["date"])
    gap = dt.groupby(d["arbre"]).diff().dt.days.fillna(60).clip(0, 120).values
    # entrées en plus : écart en jours avec l'image précédente, site (le tempérament n'est PAS utilisé)
    E = np.column_stack([np.log1p(gap) / np.log1p(120), (d["site"] == "Bouamir").astype(float)]).astype(np.float32)
    y = d["label"].map({c: i for i, c in enumerate(CL)}).fillna(-1).astype(int).values
    arbres = d["arbre"].values; idx = [np.where(arbres == a)[0] for a in pd.unique(arbres)]
    return d, d[feats].values.astype(np.float32), E, y, idx

def repartir(n, k=3):
    return [n // k + (i < n % k) for i in range(k)]

class TempCNNw(nn.Module):
    """3 couches convolutives ; la fenêtre totale vaut exactement `avant` dates avant et `apres` dates après."""
    def __init__(s, n_in, avant, apres, h=64, drop=0.3, n_esp=0, d_esp=8):
        super().__init__()
        s.emb = nn.Embedding(n_esp, d_esp) if n_esp else None
        n0 = n_in + (d_esp if n_esp else 0); L = []
        for i, (b, a) in enumerate(zip(repartir(avant), repartir(apres))):
            L += [nn.ConstantPad1d((b, a), 0.), nn.Conv1d(n0 if i == 0 else h, h, b + a + 1), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
        s.conv = nn.Sequential(*L); s.out = nn.Conv1d(h, 4, 1)
    def forward(s, x, esp=None):
        if s.emb is not None: x = torch.cat([x, s.emb(esp)], -1)
        return s.out(s.conv(x.transpose(1, 2))).transpose(1, 2)

def lot(ids, idx, X, E, y, S=None):
    T = max(len(idx[i]) for i in ids); n = len(ids); F = X.shape[1] + E.shape[1]
    xb = np.zeros((n, T, F), np.float32); yb = -np.ones((n, T), np.int64); sb = np.zeros((n, T), np.int64)
    for j, i in enumerate(ids):
        r = idx[i]; xb[j, :len(r)] = np.hstack([X[r], E[r]]); yb[j, :len(r)] = y[r]
        if S is not None: sb[j, :len(r)] = S[r]
    return torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(sb)

def predire(m, ids, idx, X, E, n, S=None):
    m.eval(); P = np.zeros((n, 4), np.float32)
    with torch.no_grad():
        for b in range(0, len(ids), 64):
            bi = ids[b:b + 64]; xb, _, sb = lot(bi, idx, X, E, np.zeros(n, int), S)
            pr = torch.softmax(m(xb, sb), -1).numpy()
            for j, i in enumerate(bi): P[idx[i]] = pr[j, :len(idx[i])]
    return P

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

class GRUs(nn.Module):
    """réseau récurrent bidirectionnel léger (lit toute la série de l'arbre)"""
    def __init__(s, n_in, h=32):
        super().__init__(); s.rnn = nn.GRU(n_in, h, batch_first=True, bidirectional=True); s.out = nn.Linear(2 * h, 4)
    def forward(s, x, esp=None): return s.out(s.rnn(x)[0])

def cv_v2(data, avant, apres, espece=False, epochs=40, graine=1, verbose=True, arch="cnn"):
    d, X, E, y, idx = data; torch.manual_seed(graine); np.random.seed(graine)
    pli = np.array([d["pli_spatial"].values[r[0]] for r in idx]); lab = d["label"].fillna("").values
    pred = np.array([""] * len(d), dtype=object); P_all = np.zeros((len(d), 4), np.float32); t0 = time.time()
    for k in range(1, 6):
        autres = [j for j in range(1, 6) if j != k]; kv = autres[k % 4]
        tr = [i for i in range(len(idx)) if pli[i] not in (k, kv)]; va = [i for i in range(len(idx)) if pli[i] == kv]; te = [i for i in range(len(idx)) if pli[i] == k]
        rtr = np.concatenate([idx[i] for i in tr]); mu = X[rtr].mean(0); sd = X[rtr].std(0) + 1e-6; Xs = (X - mu) / sd
        S = None; n_esp = 0
        if espece:   # espèces vues dans >= 5 arbres d'apprentissage, les autres regroupées (indice 0)
            ea = pd.Series([d["espece"].values[idx[i][0]] for i in tr]).value_counts(); garde = list(ea[ea >= 5].index)
            code = {e: j + 1 for j, e in enumerate(garde)}; S = d["espece"].map(code).fillna(0).astype(int).values; n_esp = len(garde) + 1
        cnt = np.bincount(y[rtr][y[rtr] >= 0], minlength=4); w = torch.tensor((cnt.sum() / (4 * cnt)) ** 0.5, dtype=torch.float32)
        m = TempCNNw(Xs.shape[1] + E.shape[1], avant, apres, n_esp=n_esp) if arch == "cnn" else GRUs(Xs.shape[1] + E.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
        rv = np.concatenate([idx[i] for i in va]); lv = lab[rv]; ok = np.isin(lv, CL); best, pat = -1, 0
        for ep in range(epochs):
            m.train(); perm = np.random.permutation(tr)
            for b in range(0, len(perm), 32):
                xb, yb, sb = lot(perm[b:b + 32], idx, Xs, E, y, S); opt.zero_grad()
                lossf(m(xb, sb).reshape(-1, 4), yb.reshape(-1)).backward(); opt.step()
            Pv = predire(m, va, idx, Xs, E, len(d), S); s = seuils(Pv[rv][ok], lv[ok]); pv = decide(Pv[rv][ok], s)
            sc = np.mean([f1(lv[ok], pv, c) for c in ["D", "F", "DL"]])
            if sc > best: best, st, bs, pat = sc, {kk: vv.clone() for kk, vv in m.state_dict().items()}, s, 0
            else:
                pat += 1
                if pat >= 6: break
        m.load_state_dict(st); rt = np.concatenate([idx[i] for i in te])
        Pt = predire(m, te, idx, Xs, E, len(d), S); pred[rt] = decide(Pt[rt], bs); P_all[rt] = Pt[rt]
        if verbose: print(f"  fenêtre -{avant}/+{apres}{' +espèce' if espece else ''} pli {k}: validation {best:.3f}, {time.time() - t0:.0f} s", flush=True)
    return pred, P_all


# ── Version espace-temps (points) ─────────────────────────────────────────
# Version espace-temps allégée : le réseau combine lui-même les points de la couronne (attention), puis TempCNN
exec(open(".cache/seq_v2.py").read())
NP = 5

def charger_points(d):
    meta = pd.read_csv(".cache/points_meta.csv", dtype={"id": str}); meta["date"] = meta["date"].astype(str)
    Xp = np.fromfile(".cache/points_X.f32", dtype=np.float32).reshape(len(meta), 390)
    cle = d["site"] + "|" + d["id"].astype(str) + "|" + d["date"]; pos = pd.Series(np.arange(len(d)), index=cle.values)
    km = (meta["site"] + "|" + meta["id"] + "|" + meta["date"]).values
    row = pos.reindex(km).values; keep = ~np.isnan(row); row = row[keep].astype(int); Xp = Xp[keep]
    rang = pd.Series(row).groupby(row).cumcount().values; k2 = rang < NP
    Pts = np.zeros((len(d), NP, 390), np.float16); M = np.zeros((len(d), NP), bool)
    Pts[row[k2], rang[k2]] = Xp[k2]; M[row[k2], rang[k2]] = True
    return Pts, M

class EspaceTemps(nn.Module):
    def __init__(s, n_pt, n_e, avant, apres, h=64, mode="attention"):
        super().__init__(); s.mode = mode
        s.pt = nn.Sequential(nn.Linear(n_pt, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU())
        s.att = nn.Linear(h, 1); s.tc = TempCNNw(h + n_e, avant, apres)
    def forward(s, xp, m, e):            # xp [B,T,P,F], m [B,T,P], e [B,T,E]
        z = s.pt(xp) if s.mode != "moyenne_brute" else xp
        if s.mode == "attention":
            a = s.att(z).squeeze(-1).masked_fill(~m, -1e4); w = torch.softmax(a, -1)
        else:
            w = m.float() / m.float().sum(-1, keepdim=True).clamp(min=1)
        g = (w.unsqueeze(-1) * z).sum(-2)
        if s.mode == "moyenne_brute": g = s.pt(g)
        return s.tc(torch.cat([g, e], -1))

def lot_pts(ids, idx, Pts, M, E, y, mu, sd):
    T = max(len(idx[i]) for i in ids); n = len(ids)
    xb = np.zeros((n, T, NP, Pts.shape[2]), np.float32); mb = np.zeros((n, T, NP), bool); eb = np.zeros((n, T, E.shape[1]), np.float32); yb = -np.ones((n, T), np.int64)
    for j, i in enumerate(ids):
        r = idx[i]; L = len(r); xb[j, :L] = (Pts[r].astype(np.float32) - mu) / sd; mb[j, :L] = M[r]; eb[j, :L] = E[r]; yb[j, :L] = y[r]
    xb *= mb[..., None]; mb[:, :, 0] |= ~mb.any(-1)   # évite une couronne-date sans point
    return torch.from_numpy(xb), torch.from_numpy(mb), torch.from_numpy(eb), torch.from_numpy(yb)

def cv_espace(data, Pts, M, avant=6, apres=6, mode="attention", epochs=40, graine=1):
    d, X, E, y, idx = data; torch.manual_seed(graine); np.random.seed(graine)
    pli = np.array([d["pli_spatial"].values[r[0]] for r in idx]); lab = d["label"].fillna("").values
    pred = np.array([""] * len(d), dtype=object); t0 = time.time()
    def pred_P(m, ids, mu, sd):
        m.eval(); P = np.zeros((len(d), 4), np.float32)
        with torch.no_grad():
            for b in range(0, len(ids), 64):
                bi = ids[b:b + 64]; xb, mb, eb, _ = lot_pts(bi, idx, Pts, M, E, y, mu, sd); pr = torch.softmax(m(xb, mb, eb), -1).numpy()
                for j, i in enumerate(bi): P[idx[i]] = pr[j, :len(idx[i])]
        return P
    for k in range(1, 6):
        autres = [j for j in range(1, 6) if j != k]; kv = autres[k % 4]
        tr = [i for i in range(len(idx)) if pli[i] not in (k, kv)]; va = [i for i in range(len(idx)) if pli[i] == kv]; te = [i for i in range(len(idx)) if pli[i] == k]
        rtr = np.concatenate([idx[i] for i in tr]); sel = Pts[rtr][M[rtr]].astype(np.float32); mu = sel.mean(0); sd = sel.std(0) + 1e-6; del sel
        cnt = np.bincount(y[rtr][y[rtr] >= 0], minlength=4); w = torch.tensor((cnt.sum() / (4 * cnt)) ** 0.5, dtype=torch.float32)
        m = EspaceTemps(Pts.shape[2], E.shape[1], avant, apres, mode=mode)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
        rv = np.concatenate([idx[i] for i in va]); lv = lab[rv]; ok = np.isin(lv, CL); best, pat = -1, 0
        for ep in range(epochs):
            m.train(); perm = np.random.permutation(tr)
            for b in range(0, len(perm), 32):
                xb, mb, eb, yb = lot_pts(perm[b:b + 32], idx, Pts, M, E, y, mu, sd); opt.zero_grad()
                lossf(m(xb, mb, eb).reshape(-1, 4), yb.reshape(-1)).backward(); opt.step()
            Pv = pred_P(m, va, mu, sd); s = seuils(Pv[rv][ok], lv[ok]); pv = decide(Pv[rv][ok], s)
            sc = np.mean([f1(lv[ok], pv, c) for c in ["D", "F", "DL"]])
            if sc > best: best, st, bs, pat = sc, {kk: vv.clone() for kk, vv in m.state_dict().items()}, s, 0
            else:
                pat += 1
                if pat >= 6: break
        m.load_state_dict(st); rt = np.concatenate([idx[i] for i in te]); pred[rt] = decide(pred_P(m, te, mu, sd)[rt], bs)
        print(f"  espace-temps ({mode}) pli {k}: validation {best:.3f}, {ep + 1} époques, {time.time() - t0:.0f} s", flush=True)
    return pred


# ── Tests durs ───────────────────────────────────────────────────────────
# Tests durs (année 2025 jamais vue, site Bouamir jamais vu) pour un réseau temporel donné
def entrainer_dur(data, tr, va, Xs, E_, ytr, vmask, arch="cnn", a=2, b=2):
    d, X, E, y, idx = data; lab = d["label"].fillna("").values
    torch.manual_seed(1); np.random.seed(1)
    rtr = np.concatenate([idx[i] for i in tr]); yy = ytr[rtr]; cnt = np.bincount(yy[yy >= 0], minlength=4)
    w = torch.tensor((cnt.sum() / (4 * cnt)) ** 0.5, dtype=torch.float32)
    m = TempCNNw(Xs.shape[1] + E_.shape[1], a, b) if arch == "cnn" else GRUs(Xs.shape[1] + E_.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
    rv = np.concatenate([idx[i] for i in va]); rv = rv[vmask[rv]]; lv = lab[rv]; okv = np.isin(lv, CL); best, pat = -1, 0
    for ep in range(40):
        m.train(); perm = np.random.permutation(tr)
        for k in range(0, len(perm), 32):
            xb, yb, sb = lot(perm[k:k + 32], idx, Xs, E_, ytr); opt.zero_grad(); lossf(m(xb, sb).reshape(-1, 4), yb.reshape(-1)).backward(); opt.step()
        Pv = predire(m, va, idx, Xs, E_, len(d)); s = seuils(Pv[rv][okv], lv[okv]); scv = np.mean([f1(lv[okv], decide(Pv[rv][okv], s), c) for c in ["D", "F", "DL"]])
        if scv > best: best, st, bs, pat = scv, {kk: vv.clone() for kk, vv in m.state_dict().items()}, s, 0
        else:
            pat += 1
            if pat >= 6: break
    m.load_state_dict(st); return m, bs

def tests_durs(data, arch="cnn", a=2, b=2):
    d, X, E, y, idx = data
    an = pd.to_datetime(d["date"]).dt.year.values; pli = np.array([d["pli_spatial"].values[r[0]] for r in idx]); site_a = np.array([d["site"].values[r[0]] for r in idx])
    avant = an < 2025; seq_t = np.array([""] * len(d), dtype=object)
    for k in range(1, 6):
        autres = [j for j in range(1, 6) if j != k]; kv = autres[k % 4]
        tr = [i for i in range(len(idx)) if pli[i] not in (k, kv)]; va = [i for i in range(len(idx)) if pli[i] == kv]; te = [i for i in range(len(idx)) if pli[i] == k]
        rtr = np.concatenate([idx[i] for i in tr]); rtr = rtr[avant[rtr]]; mu = X[rtr].mean(0); sd = X[rtr].std(0) + 1e-6; Xs = (X - mu) / sd
        ytr = y.copy(); ytr[~avant] = -1; m, s = entrainer_dur(data, tr, va, Xs, E, ytr, avant, arch, a, b)
        rt = np.concatenate([idx[i] for i in te]); seq_t[rt] = decide(predire(m, te, idx, Xs, E, len(d))[rt], s)
    E2 = E.copy(); E2[:, 1] = 0
    tr = [i for i in range(len(idx)) if site_a[i] == "Mbalmayo" and pli[i] != 1]; va = [i for i in range(len(idx)) if site_a[i] == "Mbalmayo" and pli[i] == 1]; te = [i for i in range(len(idx)) if site_a[i] == "Bouamir"]
    rtr = np.concatenate([idx[i] for i in tr]); mu = X[rtr].mean(0); sd = X[rtr].std(0) + 1e-6; Xs = (X - mu) / sd
    m, s = entrainer_dur(data, tr, va, Xs, E2, y, np.ones(len(d), bool), arch, a, b); rt = np.concatenate([idx[i] for i in te])
    seq_s = np.array([""] * len(d), dtype=object); seq_s[rt] = decide(predire(m, te, idx, Xs, E2, len(d))[rt], s)
    return seq_t, seq_s
