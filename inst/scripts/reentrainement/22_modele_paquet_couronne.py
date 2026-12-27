# Étape 22 : modèle final « couronne » du package (pheno_tempcnn_couronne), lancé depuis le dossier de travail
# (DOSSIER_TRAVAIL) qui contient .cache/seq_moyennes_149.parquet (moyennes par couronne x date) et
# modele_15/nuit_hmm_predictions.csv (labels et plis spatiaux). Sorties dans modele_paquet/.
# Modèle final « couronne » pour le package : TempCNN ±2, DINOv3 (384) + gcc, rcc, bri bruts + écart en jours.
# Appris sur les plis spatiaux 1 à 4, arrêt et seuils réglés sur le pli 5. Exporté en .npz (sans pickle) + .json.
import os, json, numpy as np, pandas as pd, torch, torch.nn as nn, pyarrow.parquet as pq
os.chdir(os.environ.get('DOSSIER_TRAVAIL', '.')); torch.set_num_threads(4)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outils_tempcnn.py')).read())   # TempCNNw, lot, predire, seuils, decide, f1
p = pd.read_csv("modele_15/nuit_hmm_predictions.csv", dtype={"id": str}); p["date"] = p["date"].astype(str)
dino = [f"f{i:03d}" for i in range(384)]; cols = dino + ["gcc", "rcc", "bri"]
x = pd.read_parquet(".cache/seq_moyennes_149.parquet", columns=["site", "id", "date"] + cols)
d = p.merge(x, on=["site", "id", "date"], how="inner").sort_values(["arbre", "date"]).reset_index(drop=True)
dt = pd.to_datetime(d["date"]); gap = dt.groupby(d["arbre"]).diff().dt.days.fillna(60).clip(0, 120).values
E = np.column_stack([np.log1p(gap) / np.log1p(120)]).astype(np.float32)
y = d["label"].map({c: i for i, c in enumerate(CL)}).fillna(-1).astype(int).values
arbres = d["arbre"].values; idx = [np.where(arbres == a)[0] for a in pd.unique(arbres)]
lab = d["label"].fillna("").values; X = np.nan_to_num(d[cols].values.astype(np.float32))
pli = np.array([d["pli_spatial"].values[r[0]] for r in idx])
torch.manual_seed(1); np.random.seed(1)
tr = [i for i in range(len(idx)) if pli[i] != 5]; va = [i for i in range(len(idx)) if pli[i] == 5]
rtr = np.concatenate([idx[i] for i in tr]); mu = X[rtr].mean(0); sd = X[rtr].std(0) + 1e-6; Xs = (X - mu) / sd
cnt = np.bincount(y[rtr][y[rtr] >= 0], minlength=4); w = torch.tensor((cnt.sum() / (4 * cnt)) ** 0.5, dtype=torch.float32)
m = TempCNNw(Xs.shape[1] + 1, 2, 2); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
rv = np.concatenate([idx[i] for i in va]); lv = lab[rv]; ok = np.isin(lv, CL); best, pat = -1, 0
for ep in range(40):
    m.train(); perm = np.random.permutation(tr)
    for b in range(0, len(perm), 32):
        xb, yb, sb = lot(perm[b:b + 32], idx, Xs, E, y); opt.zero_grad()
        lossf(m(xb, sb).reshape(-1, 4), yb.reshape(-1)).backward(); opt.step()
    Pv = predire(m, va, idx, Xs, E, len(d)); s = seuils(Pv[rv][ok], lv[ok]); pv = decide(Pv[rv][ok], s)
    sc = {c: f1(lv[ok], pv, c) for c in ["D", "F", "DL"]}; moy = np.mean(list(sc.values()))
    print(f"époque {ep + 1}: validation {moy:.3f}", {k: round(v, 3) for k, v in sc.items()}, flush=True)
    if moy > best: best, st, bs, bsc, bep, pat = moy, {k: v.clone() for k, v in m.state_dict().items()}, s, sc, ep + 1, 0
    else:
        pat += 1
        if pat >= 6: break
m.load_state_dict(st)
arr = {"w_" + k.replace(".", "__"): v.cpu().numpy() for k, v in st.items()}
np.savez("modele_paquet/pheno_tempcnn_couronne.npz", mu=mu.astype(np.float32), sd=sd.astype(np.float32), **arr)
meta = dict(nom="tempcnn_couronne", echelle="couronne", version="1.0", backbone="dinov3_vits16",
            entrees=cols, entree_ecart="log1p(jours depuis l'image précédente de la même couronne, 1re image = 60, borné à 120) / log1p(120)",
            couleurs="par cellule : s = max(R+G+B, 1), gcc = G/s, rcc = R/s, bri = s/3 ; puis moyenne sur les cellules de la couronne",
            cellules="cellules entièrement dans la mosaïque (valid_frac >= 1), au moins 3 par couronne x date",
            architecture=dict(type="TempCNNw", avant=2, apres=2, h=64, n_in=len(cols) + 1, couches=3, sorties=CL),
            seuils=dict(D=float(bs[0]), F_parmi_nonD=float(bs[1]), DL_parmi_L_DL=float(bs[2])),
            regle="D si P(D) > seuil D ; sinon F si P(F)/(1-P(D)) > seuil F ; sinon D-L si P(DL)/(P(L)+P(DL)) > seuil D-L ; sinon L",
            apprentissage=dict(plis_apprentissage=[1, 2, 3, 4], pli_validation=5, epoques=bep, n_couronnes_dates=int(len(rtr)),
                               F1_validation={k: round(float(v), 3) for k, v in bsc.items()},
                               F1_validation_croisee=dict(D=0.829, F=0.670, DL=0.521)),
            auteur="PPierre22")
json.dump(meta, open("modele_paquet/pheno_tempcnn_couronne.json", "w"), ensure_ascii=False, indent=1)
print("fini", flush=True)
