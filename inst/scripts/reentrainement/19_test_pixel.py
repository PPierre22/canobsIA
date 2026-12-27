###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 19 (test) : prédiction « au pixel » (point échantillon)
#
#   Auteur : PPierre22
#
#   Un TempCNN par point échantillon, appris sur les seules couronnes pures
#   (L, D ou F : on suppose que tous leurs points ont ce label), puis
#   regroupement des points de chaque couronne x date en un label couronne
#   (L, D, F, D-L) par des seuils sur les parts de points D, F et L réglés sur
#   le pli de validation. Validation croisée spatiale (5 plis).
#   Entrées : .cache/pix_meta.parquet, .cache/pix_X.f16 (ACP 64 axes des 384
#   features DINOv3 + couleur brute et normalisée par mosaïque, par point x date).
#   Sorties : modele_19/pixel_predictions_points.parquet,
#             modele_19/pixel_couronnes.csv, modele_19/pixel_regles.csv
#
###############################################################################
# Test « au pixel » : un TempCNN par point échantillon, appris sur les seules couronnes pures (L, D, F),
# puis regroupement des points en un label par couronne (L, D, F, DL)
import numpy as np, pandas as pd, torch, torch.nn as nn, time, os

# ── 0. Construction des séries par point (à lancer une fois) ─────────────────
def construire(dossier_features, f_labels="modele_15/nuit_variantes_predictions.csv", C=".cache/"):
    """Lit tous les parquets de features DINOv3, garde les points entièrement dans
    la mosaïque des couronnes x dates labellisées, réduit les 384 features à 64 axes
    (ACP sur un échantillon) et ajoute la couleur (gcc, rcc, luminosité), brute et
    normalisée par mosaïque (médiane, MAD)."""
    import glob, pyarrow.parquet as pq
    lab = pd.read_csv(f_labels, usecols=["site", "id", "date", "label", "pli_spatial", "espece"], dtype={"id": str})
    lab["date"] = lab.date.astype(str); keys = set(lab.site + "|" + lab.id + "|" + lab.date)
    files = sorted(glob.glob(dossier_features + "/*/dinov3_vits16/crowns/*.parquet")); fcols = [f"f{i:03d}" for i in range(384)]
    rng = np.random.default_rng(1); samp = []
    for f in files[::5]:
        t = pq.read_table(f, columns=["valid_frac"] + fcols).to_pandas(); t = t[t.valid_frac >= 1]
        samp.append(t[fcols].values[rng.choice(len(t), min(3000, len(t)), replace=False)])
    S = np.concatenate(samp).astype(np.float64); mu = S.mean(0); W = np.linalg.svd(S - mu, full_matrices=False)[2][:64].T
    metas, Xs = [], []
    for f in files:
        t = pq.read_table(f, columns=["point_id", "id", "site", "date", "valid_frac", "R", "G", "B"] + fcols).to_pandas(); t = t[t.valid_frac >= 1]
        t["id"] = t.id.astype(str); t["date"] = pd.to_datetime(t.date).dt.strftime("%Y-%m-%d")
        R, G, B = [t[c].values.astype(float) for c in "RGB"]; s3 = R + G + B + 1e-6
        col = np.c_[G / s3, R / s3, s3 / 3]; med = np.median(col, 0); mad = np.median(np.abs(col - med), 0) * 1.4826 + 1e-9
        keep = pd.Series((t.site + "|" + t.id + "|" + t.date).values).isin(keys).values; t = t[keep]
        Xs.append(np.c_[(t[fcols].values - mu) @ W, col[keep], ((col - med) / mad)[keep]].astype(np.float16)); metas.append(t[["point_id", "site", "id", "date"]])
    meta = pd.concat(metas, ignore_index=True).merge(lab[["site", "id", "date", "label", "pli_spatial", "espece"]], on=["site", "id", "date"], how="left")
    meta.to_parquet(C + "pix_meta.parquet"); np.concatenate(Xs).tofile(C + "pix_X.f16")

torch.set_num_threads(4); C = ".cache/"; OUT = "modele_19/"; os.makedirs(OUT, exist_ok=True)
CL3 = ["L", "D", "F"]
meta = pd.read_parquet(C + "pix_meta.parquet"); X = np.fromfile(C + "pix_X.f16", dtype=np.float16).reshape(len(meta), 70)
meta["serie"] = meta.site + "|" + meta.point_id.astype(str); meta["couronne"] = meta.site + "|" + meta.id.astype(str)
o = np.lexsort((meta.date.values, meta.serie.values)); meta = meta.iloc[o].reset_index(drop=True); X = X[o]
dt = pd.to_datetime(meta.date); gap = dt.groupby(meta.serie).diff().dt.days.fillna(60).clip(0, 120).values
E = np.c_[np.log1p(gap) / np.log1p(120), (meta.site == "Bouamir").astype(float)].astype(np.float32)
y = meta.label.map({c: i for i, c in enumerate(CL3)}).fillna(-1).astype(int).values   # DL et sans label : ignorés à l'apprentissage
lab = meta.label.fillna("").values
ser = meta.serie.values; cut = np.r_[0, np.where(ser[1:] != ser[:-1])[0] + 1, len(ser)]
idx = [np.arange(cut[i], cut[i + 1]) for i in range(len(cut) - 1)]
pli = meta.pli_spatial.values[cut[:-1]]; cour = meta.couronne.values[cut[:-1]]
rng = np.random.default_rng(1)
# au plus 10 points par couronne pour apprendre, 5 pour la validation (vitesse) ; tous pour le test
rang = pd.Series(rng.random(len(idx))).groupby(cour).rank().values
print(len(meta), "points x dates,", len(idx), "séries de points,", len(set(cour)), "couronnes", flush=True)

def repartir(n, k=3): return [n // k + (i < n % k) for i in range(k)]
class TempCNNp(nn.Module):
    def __init__(s, n_in, avant, apres, h=64, drop=0.3, n_out=3):
        super().__init__(); L = []
        for i, (b, a) in enumerate(zip(repartir(avant), repartir(apres))):
            L += [nn.ConstantPad1d((b, a), 0.), nn.Conv1d(n_in if i == 0 else h, h, b + a + 1), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
        s.conv = nn.Sequential(*L); s.out = nn.Conv1d(h, n_out, 1)
    def forward(s, x): return s.out(s.conv(x.transpose(1, 2))).transpose(1, 2)

def lot(ids, Xs, yy):
    T = max(len(idx[i]) for i in ids); xb = np.zeros((len(ids), T, Xs.shape[1] + 2), np.float32); yb = -np.ones((len(ids), T), np.int64)
    for j, i in enumerate(ids):
        r = idx[i]; xb[j, :len(r)] = np.hstack([Xs[r], E[r]]); yb[j, :len(r)] = yy[r]
    return torch.from_numpy(xb), torch.from_numpy(yb)
def predire(m, ids, Xs, P):
    m.eval()
    with torch.no_grad():
        for b in range(0, len(ids), 256):
            bi = ids[b:b + 256]; xb, _ = lot(bi, Xs, y); pr = torch.softmax(m(xb), -1).numpy()
            for j, i in enumerate(bi): P[idx[i]] = pr[j, :len(idx[i])]
def f1(l, p, k):
    tp = np.sum((l == k) & (p == k)); return 2 * tp / max(2 * tp + np.sum((l != k) & (p == k)) + np.sum((l == k) & (p != k)), 1)
def seuil(yb, p):
    best, bt = -1, .5
    for t in np.unique(np.quantile(p, np.arange(.01, .999, .005))):
        pr = p > t; tp = np.sum(pr & yb); f = 2 * tp / max(2 * tp + (yb.sum() - tp) + (pr.sum() - tp), 1)
        if f > best: best, bt = f, t
    return bt
def decide3(P, s):
    o = np.array(["L"] * len(P), dtype=object); o[P[:, 2] / np.maximum(1 - P[:, 1], 1e-9) > s[1]] = "F"; o[P[:, 1] > s[0]] = "D"; return o
def seuils3(P, l):
    s0 = seuil(l == "D", P[:, 1]); g = l != "D"; return [s0, seuil(l[g] == "F", P[g, 2] / np.maximum(1 - P[g, 1], 1e-9))]

def regrouper(pt, keys):
    """part des points prédits D, F, L pour chaque couronne x date"""
    g = pd.DataFrame({"k": keys, "D": pt == "D", "F": pt == "F", "L": pt == "L"}).groupby("k", sort=False).mean(); return g
def classer_couronne(g, tD, tF, tL):
    """F si assez de points F ; sinon D-L si assez de D et assez de L ; sinon D si assez de D ; sinon L"""
    o = np.array(["L"] * len(g), dtype=object); D = g.D.values >= tD
    o[D & (g.L.values >= tL)] = "DL"; o[D & (g.L.values < tL)] = "D"; o[g.F.values >= tF] = "F"; return o
GRILLE = [(a, b, c) for a in (.1, .2, .3, .4, .5, .6) for b in (.1, .2, .3, .4, .5) for c in (.2, .3, .4, .5, .6, .7)]

avant, apres = 2, 2
pt_all = np.array([""] * len(meta), dtype=object); P_all = np.zeros((len(meta), 3), np.float32); cour_pred = {}; t0 = time.time(); regles = []
kc = (meta.couronne + "|" + meta.date).values
for k in range(1, 6):
    torch.manual_seed(1); np.random.seed(1)
    autres = [j for j in range(1, 6) if j != k]; kv = autres[k % 4]
    tr = [i for i in range(len(idx)) if pli[i] not in (k, kv) and rang[i] <= 10]
    va = [i for i in range(len(idx)) if pli[i] == kv]; va_s = [i for i in va if rang[i] <= 5]
    te = [i for i in range(len(idx)) if pli[i] == k]
    rtr = np.concatenate([idx[i] for i in tr]); Xf = X[rtr].astype(np.float32); mu = Xf.mean(0); sd = Xf.std(0) + 1e-6; del Xf
    Xs = ((X.astype(np.float32) - mu) / sd).astype(np.float32)
    cnt = np.bincount(y[rtr][y[rtr] >= 0], minlength=3); w = torch.tensor((cnt.sum() / (3 * cnt)) ** .5, dtype=torch.float32)
    m = TempCNNp(72, avant, apres); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
    rv = np.concatenate([idx[i] for i in va_s]); lv = lab[rv]; okv = np.isin(lv, CL3); best, pat = -1, 0; P = np.zeros((len(meta), 3), np.float32)
    for ep in range(25):
        m.train(); perm = np.random.permutation(tr)
        for b in range(0, len(perm), 128):
            xb, yb = lot(perm[b:b + 128], Xs, y); opt.zero_grad(); lossf(m(xb).reshape(-1, 3), yb.reshape(-1)).backward(); opt.step()
        predire(m, va_s, Xs, P); s = seuils3(P[rv][okv], lv[okv]); sc = np.mean([f1(lv[okv], decide3(P[rv][okv], s), c) for c in ["D", "F"]])
        if sc > best: best, st, bs, pat = sc, {a: v.clone() for a, v in m.state_dict().items()}, s, 0
        else:
            pat += 1
            if pat >= 4: break
    m.load_state_dict(st)
    # règle de regroupement réglée sur la validation (tous les points des couronnes de validation, toutes classes)
    rva = np.concatenate([idx[i] for i in va]); predire(m, va, Xs, P); gv = regrouper(decide3(P[rva], bs), kc[rva])
    lv2 = pd.Series(lab[rva], index=kc[rva]).groupby(level=0, sort=False).first().reindex(gv.index).values; ok2 = np.isin(lv2, ["L", "D", "F", "DL"])
    sc_r = [np.mean([f1(lv2[ok2], classer_couronne(gv[ok2], *r), c) for c in ["D", "F", "DL"]]) for r in GRILLE]; rb = GRILLE[int(np.argmax(sc_r))]
    rt = np.concatenate([idx[i] for i in te]); predire(m, te, Xs, P); pt_all[rt] = decide3(P[rt], bs); P_all[rt] = P[rt]
    gt = regrouper(pt_all[rt], kc[rt]); cp = classer_couronne(gt, *rb); cour_pred.update(dict(zip(gt.index, cp)))
    regles.append(dict(pli=k, epoques=ep + 1, val_points=round(best, 3), seuil_D=bs[0], seuil_F=bs[1], tD=rb[0], tF=rb[1], tL=rb[2], val_couronnes=round(max(sc_r), 3)))
    print(f"pli {k}: {ep + 1} époques, validation points {best:.3f}, règle couronne {rb} (validation {max(sc_r):.3f}), {time.time() - t0:.0f} s", flush=True)

pd.DataFrame(regles).to_csv(OUT + "pixel_regles.csv", index=False)
meta["pix_pred"] = pt_all; meta[["pD", "pF", "pL"]] = P_all[:, [1, 2, 0]]
meta[["site", "id", "point_id", "date", "label", "pli_spatial", "pix_pred", "pD", "pF", "pL"]].to_parquet(OUT + "pixel_predictions_points.parquet")
# parts par couronne x date
g = pd.DataFrame({"k": kc, "D": pt_all == "D", "F": pt_all == "F", "L": pt_all == "L"}).groupby("k").agg(n_points=("D", "size"), part_D=("D", "mean"), part_F=("F", "mean"), part_L=("L", "mean"))
g["pixel"] = pd.Series(cour_pred); g.index.name = "k"; g = g.reset_index()
g[["site", "id", "date"]] = g.k.str.split("|", expand=True); g.drop(columns="k").to_csv(OUT + "pixel_couronnes.csv", index=False)
print("fait", time.time() - t0)


# ---------------------------------------------------------------------------
# Évaluation : couronne (pixel remonté) contre TempCNN couronne, mêmes couronnes × dates labellisées
# Puis lancer 18_evaluation_pheno.R avec f_pred = modele_19/predictions_pixel_couronnes.csv
# et approches = c(Pixel = "pixel", TempCNN_1mois = "tc_m2_p2")
# ---------------------------------------------------------------------------
def evaluer(dir_base="."):
    import pandas as pd
    cou = pd.read_csv(f"{dir_base}/modele_19/pixel_couronnes.csv")
    var = pd.read_csv(f"{dir_base}/modele_15/nuit_variantes_predictions.csv", keep_default_na=False)
    cc = var[["site", "id", "date", "label", "tc_m2_p2"]].merge(cou[["site", "id", "date", "pixel"]], on=["site", "id", "date"])
    out = cc.copy(); out.to_csv(f"{dir_base}/modele_19/predictions_pixel_couronnes.csv", index=False)
    cc = cc[cc.label.isin(["L", "D", "F", "DL"])]
    def f1(l, p, k):
        tp = ((l == k) & (p == k)).sum(); return 2 * tp / (2 * tp + ((l != k) & (p == k)).sum() + ((l == k) & (p != k)).sum())
    return pd.DataFrame([dict(classe=k, pixel=round(f1(cc.label, cc.pixel, k), 3), tempcnn=round(f1(cc.label, cc.tc_m2_p2, k), 3)) for k in ["L", "D", "F", "DL"]])
