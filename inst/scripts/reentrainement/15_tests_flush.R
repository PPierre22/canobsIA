###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 15 : tests pour mieux prédire le flush (F)
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio, quand l'extraction (07b) est finie :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("15_tests_flush.R")
#   Durée : environ 2 h avec 1 cœur (DINOv3 seul, 30 régressions ridge).
#
#   But : comparer à la stratégie actuelle (moyenne des scores de 5 points par
#   couronne) trois pistes, seules et combinées :
#     1. résumer la couronne par la dispersion de ses points : moyenne,
#        écart-type, quantiles 10 % et 90 % des scores (un flush est souvent
#        partiel : quelques branches, pas toute la couronne) ;
#     2. ajouter des indices de couleur (vert relatif GCC = G/(R+G+B), rouge
#        relatif RCC, luminosité), bruts et centrés-réduits par mosaïque,
#        soit à côté des 384 features (niveau A), soit en résumé de couronne
#        (niveau B) ;
#     3. agréger les courbes de la communauté avec les probabilités (moyenne
#        de P(F) par date) au lieu de compter les classes prédites.
#   Les dates ne sont jamais des prédicteurs.
#
#   Méthode commune (identique à 13) : découpage L / D / F / D-L, DINOv3 ;
#   validation croisée sur les 5 plis spatiaux (damier de 100 m), les deux
#   sites, toutes les années. Chaque couronne est prédite par un modèle qui
#   n'a jamais vu son pli. Niveau B : effet espèce (+ site) ; seuils qui
#   maximisent le F1 sur les plis d'apprentissage.
#
#   Variantes :
#     V0_actuel        A : features        B : moyenne de 5 points
#     V1_moy_tous      A : features        B : moyenne de tous les points
#     V2_quantiles     A : features        B : moyenne, écart-type, q10, q90
#     V3_couleur_B     A : features        B : moyenne 5 points + couleur de la couronne
#     V4_couleur_A     A : features + couleur  B : moyenne de 5 points
#     V5_tout          A : features + couleur  B : quantiles + couleur de la couronne
#
#   Sorties : D:/IA_train/modele_15/
#     predictions_variantes.csv   une ligne par couronne x date x variante
#     metriques_variantes.csv     rappel, précision, F1 par label, site, variante
#     metriques_temperaments.csv  F1 de D et F à Mbalmayo par tempérament
#     courbes_variantes.csv       % D et % F par date (labels, compte, probabilités)
#     mesures_courbes.csv         r, écart moyen, rapport par variante et agrégation
#     ic_ecarts_F1.csv            écart de F1 à V0 avec intervalle à 95 % (tirage d'arbres)
#
###############################################################################

library(dplyr)
library(arrow)
library(glmnet)
library(lme4)
library(parallel)

ici <- if (file.exists("07_parametres.R")) "." else NA
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")   # base, dir_feat

# ── 0. Réglages ──────────────────────────────────────────────────────────────

if (!exists("dir_res15")) dir_res15 <- file.path(base, "modele_15")
if (!exists("dir_pheno")) dir_pheno <- "C:/R_projects/Pheno_diversty/2026_pp"   # species_classification.rds
modele         <- "dinov3_vits16"
labels_DL      <- c("D-L", "L-D")
min_valid_frac <- 1
min_points     <- 3
max_points     <- 5
ratio_L        <- 3
graine         <- 1
if (!exists("n_coeurs")) n_coeurs <- if (.Platform$OS.type == "windows") 1 else 2   # 2 au plus : chaque régression prend 3 à 4 Go
dir.create(dir_res15, showWarnings = FALSE, recursive = TRUE)
vars_couleur <- c("gcc", "rcc", "bri", "z_gcc", "z_rcc", "z_bri")

# ── 1. Couples couronne x date ───────────────────────────────────────────────

couples <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                    stringsAsFactors = FALSE) %>%
  mutate(ok = PPuncertainty %in% 0 & desynchr %in% 0,
         label = case_when(!is.na(label_pur)            ~ label_pur,
                           ok & PPfoliar %in% labels_DL ~ "DL",
                           TRUE                         ~ NA_character_),
         date = as.character(as.Date(date)), arbre = paste(site, id, sep = "_"),
         espece = ifelse(is.na(espece) | espece == "", "inconnue", espece))

taches <- list(
  D = list(garde = function(l) l %in% c("L", "D", "F", "DL"), y = function(l) l == "D"),
  F = list(garde = function(l) l %in% c("L", "F", "DL"),      y = function(l) l == "F"),
  T = list(garde = function(l) l %in% c("L", "DL"),           y = function(l) l == "DL"))

# ── 2. Outils ────────────────────────────────────────────────────────────────

poids_equilibres <- function(y) { w <- 1 / table(y)[as.character(y)]; as.numeric(w / mean(w)) }
sous_ech <- function(lignes, lab) {
  l <- lignes[lab[lignes] == "L"]; autres <- lignes[lab[lignes] != "L"]
  sort(c(autres, if (length(l) > ratio_L * length(autres)) sample(l, ratio_L * length(autres)) else l))
}
couleurs <- function(t) {
  s <- pmax(t$R + t$G + t$B, 1)
  t$gcc <- t$G / s; t$rcc <- t$R / s; t$bri <- s / 3
  for (v in c("gcc", "rcc", "bri")) {          # centré-réduit sur la mosaïque (écarts de lumière entre vols)
    m <- median(t[[v]]); e <- mad(t[[v]]); if (!is.finite(e) || e == 0) e <- sd(t[[v]])
    t[[paste0("z_", v)]] <- (t[[v]] - m) / e
  }
  t
}
lire <- function(x) {
  t <- as.data.frame(read_parquet(x))
  t$id <- as.character(t$id); t$date <- as.character(t$date); t$site <- as.character(t$site)
  t <- t[t$valid_frac >= min_valid_frac, setdiff(names(t), c("pli_spatial", "tx_sp_lvl"))]   # pli pris dans couples
  t <- couleurs(t)
  t %>% inner_join(select(couples, site, id, date, label, bloc, pli_spatial), by = c("site", "id", "date")) %>%
    group_by(site, id, date) %>% filter(n() >= min_points) %>% ungroup() %>% as.data.frame()
}
meilleur_seuil <- function(y, p) {
  if (!any(y) || all(y)) return(0.5)
  cand <- unique(quantile(p, seq(0.01, 0.999, by = 0.0025), names = FALSE))
  f <- sapply(cand, function(t) { pr <- p > t; tp <- sum(pr & y); 2 * tp / max(2 * tp + (sum(y) - tp) + (sum(pr) - tp), 1) })
  cand[which.max(f)]
}
decider <- function(pc, s) {
  out <- rep("L", nrow(pc))
  out[pc[, "T"] > s[["T"]]] <- "DL"
  out[pc[, "F"] > s[["F"]]] <- "F"
  out[pc[, "D"] > s[["D"]]] <- "D"
  out
}

fichiers <- list.files(file.path(dir_feat, unique(couples$site), modele, "crowns"), "\\.parquet$", full.names = TRUE)
if (exists("max_fichiers")) fichiers <- fichiers[round(seq(1, length(fichiers), length.out = max_fichiers))]   # essai rapide
cat(length(fichiers), "mosaïques\n")

# ── 3. Passe 1 : points d'apprentissage et couleur des couronnes ─────────────

cache1 <- file.path(dir_res15, "passe1.rds")
if (file.exists(cache1) && identical(readRDS(cache1)$fichiers, sort(basename(fichiers)))) {
  p1 <- readRDS(cache1)
} else {
  t0 <- Sys.time(); set.seed(graine)
  morceaux <- lapply(seq_along(fichiers), function(i) {
    t <- lire(fichiers[i])
    vars <- grep("^f\\d+$", names(t), value = TRUE)
    t$cle <- paste(t$site, t$id, t$date)
    ech <- t %>% group_by(cle) %>% slice_sample(n = max_points) %>% ungroup() %>% as.data.frame()   # les 5 points (stratégie actuelle)
    coul <- t %>% group_by(site, id, date) %>%
      summarise(c_gcc = mean(z_gcc), c_rcc = mean(z_rcc), c_rcc90 = quantile(z_rcc, 0.9, names = FALSE),
                c_bri = mean(z_bri), c_rcc_sd = sd(z_rcc), .groups = "drop")
    app <- ech[!is.na(ech$label), ]
    if (i %% 20 == 0) message("passe 1 : ", i, " / ", length(fichiers), " (", round(difftime(Sys.time(), t0, units = "mins")), " min)")
    list(ech_id = ech$point_id[!duplicated(ech$point_id)], ech_cle = paste(ech$cle, ech$point_id),
         app_meta = app[, c("site", "id", "date", "label", "bloc", "pli_spatial")],
         app_X = as.matrix(app[, c(vars, vars_couleur)]), coul = coul)
  })
  p1 <- list(fichiers = sort(basename(fichiers)),
             ech = unlist(lapply(morceaux, `[[`, "ech_cle")),
             meta = bind_rows(lapply(morceaux, `[[`, "app_meta")),
             X = do.call(rbind, lapply(morceaux, `[[`, "app_X")),
             coul = bind_rows(lapply(morceaux, `[[`, "coul")))
  rm(morceaux); gc()
  saveRDS(p1, cache1)
}
cat("Apprentissage :", nrow(p1$X), "points de", n_distinct(paste(p1$meta$site, p1$meta$id, p1$meta$date)), "couronnes x dates labellisées\n")

# ── 4. Niveau A : 5 plis x 3 étages x 2 jeux de prédicteurs ──────────────────

cache2 <- file.path(dir_res15, "coefs_A.rds")
jeux <- list(feat = grep("^f\\d+$", colnames(p1$X), value = TRUE),
             featcoul = c(grep("^f\\d+$", colnames(p1$X), value = TRUE), vars_couleur))
if (file.exists(cache2) && identical(readRDS(cache2)$fichiers, p1$fichiers)) {
  coefs <- readRDS(cache2)$coefs
} else {
  t0 <- Sys.time()
  grille <- expand.grid(k = sort(unique(p1$meta$pli_spatial)), e = names(taches), j = names(jeux), stringsAsFactors = FALSE)
  un_fit <- function(r) {
    k <- grille$k[r]; e <- grille$e[r]; j <- grille$j[r]
    set.seed(graine * 100 + k)
    lab <- p1$meta$label
    tr <- which(p1$meta$pli_spatial != k)
    lignes <- sous_ech(tr[taches[[e]]$garde(lab[tr])], lab)
    y <- factor(taches[[e]]$y(lab[lignes]))
    g <- unique(p1$meta$bloc[lignes]); fid <- sample(rep_len(1:5, length(g)))[match(p1$meta$bloc[lignes], g)]
    fit <- cv.glmnet(p1$X[lignes, jeux[[j]], drop = FALSE], y, family = "binomial", alpha = 0, standardize = TRUE,
                     weights = poids_equilibres(y), foldid = fid, type.measure = "deviance", nlambda = 30)
    b <- as.matrix(coef(fit, s = "lambda.1se"))[, 1]
    message("niveau A : pli ", k, ", étage ", e, ", ", j, " fait (", round(difftime(Sys.time(), t0, units = "mins")), " min)")
    b
  }
  res <- if (n_coeurs > 1) mclapply(seq_len(nrow(grille)), un_fit, mc.cores = n_coeurs, mc.preschedule = FALSE)
         else lapply(seq_len(nrow(grille)), un_fit)
  if (any(sapply(res, function(b) !is.numeric(b)))) stop("une régression du niveau A a échoué (mémoire ?) : relancer avec n_coeurs <- 1", call. = FALSE)
  coefs <- setNames(res, paste(grille$k, grille$e, grille$j, sep = "|"))
  saveRDS(list(fichiers = p1$fichiers, coefs = coefs), cache2)
}

# ── 5. Passe 2 : scores de tous les points, résumés par couronne x date ──────

cache3 <- file.path(dir_res15, "resumes_couronnes.rds")
if (file.exists(cache3) && identical(readRDS(cache3)$fichiers, p1$fichiers)) {
  cd <- readRDS(cache3)$cd
} else {
  t0 <- Sys.time()
  ech_set <- p1$ech
  cd <- bind_rows(lapply(seq_along(fichiers), function(i) {
    t <- lire(fichiers[i])
    t$cle <- paste(t$site, t$id, t$date)
    t$dans5 <- paste(t$cle, t$point_id) %in% ech_set
    out <- t[!duplicated(t$cle), c("site", "id", "date", "pli_spatial")]
    for (j in names(jeux)) {
      X <- cbind(1, as.matrix(t[, jeux[[j]]]))
      for (e in names(taches)) {
        s <- numeric(nrow(t))
        for (k in unique(t$pli_spatial)) {
          w <- t$pli_spatial == k
          s[w] <- X[w, , drop = FALSE] %*% coefs[[paste(k, e, j, sep = "|")]]
        }
        z <- data.frame(cle = t$cle, s = s, dans5 = t$dans5) %>% group_by(cle) %>%
          summarise(m5 = mean(s[dans5]), m = mean(s), sd = sd(s), q10 = quantile(s, 0.1, names = FALSE),
                    q90 = quantile(s, 0.9, names = FALSE), .groups = "drop")
        z <- z[match(paste(out$site, out$id, out$date), z$cle), -1]
        names(z) <- paste(j, e, names(z), sep = "_")
        out <- cbind(out, z)
      }
    }
    out$n_points <- as.integer(table(t$cle)[paste(out$site, out$id, out$date)])
    if (i %% 20 == 0) message("passe 2 : ", i, " / ", length(fichiers), " (", round(difftime(Sys.time(), t0, units = "mins")), " min)")
    out
  }))
  saveRDS(list(fichiers = p1$fichiers, cd = cd), cache3)
}
cd <- cd %>% left_join(p1$coul, by = c("site", "id", "date")) %>%
  inner_join(select(couples, site, id, date, arbre, espece, label, PPfoliar, annee), by = c("site", "id", "date")) %>%
  as.data.frame()
cat("Résumés :", nrow(cd), "couronnes x dates\n")

# ── 6. Niveau B par variante, pli par pli ────────────────────────────────────

variantes <- list(
  V0_actuel    = list(j = "feat",     s = "m5", coul = FALSE),
  V1_moy_tous  = list(j = "feat",     s = "m",  coul = FALSE),
  V2_quantiles = list(j = "feat",     s = c("m", "sd", "q10", "q90"), coul = FALSE),
  V3_couleur_B = list(j = "feat",     s = "m5", coul = TRUE),
  V4_couleur_A = list(j = "featcoul", s = "m5", coul = FALSE),
  V5_tout      = list(j = "featcoul", s = c("m", "sd", "q10", "q90"), coul = TRUE))
vars_coul_B <- c("c_gcc", "c_rcc", "c_rcc90", "c_bri", "c_rcc_sd")
cd$c_rcc_sd[is.na(cd$c_rcc_sd)] <- 0

ajuster_B <- function(d, x) {
  fx <- paste(x, collapse = " + ")
  f <- as.formula(paste("y ~", fx, if (length(unique(d$site)) > 1) "+ site", "+ (1 | espece)"))
  ctl <- glmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
  # nAGQ = 0 pour toutes les variantes : même approximation partout, 90 ajustements au lieu de 15
  m <- tryCatch(glmer(f, binomial, data = d, control = ctl, nAGQ = 0), error = function(e) NULL)
  if (is.null(m)) m <- glm(as.formula(paste("y ~", fx, if (length(unique(d$site)) > 1) "+ site")), binomial, data = d)
  m
}
predire_B <- function(m, nd) if (inherits(m, "glmerMod")) predict(m, nd, type = "response", allow.new.levels = TRUE) else predict(m, nd, type = "response")

pred <- list()
for (v in names(variantes)) {
  V <- variantes[[v]]; t0 <- Sys.time()
  for (k in sort(unique(cd$pli_spatial))) {
    tr <- cd[cd$pli_spatial != k & !is.na(cd$label), ]; ap <- cd[cd$pli_spatial == k, ]
    pc_tr <- matrix(NA_real_, nrow(tr), 3, dimnames = list(NULL, names(taches)))
    pc_ap <- matrix(NA_real_, nrow(ap), 3, dimnames = list(NULL, names(taches)))
    for (e in names(taches)) {
      src <- paste(V$j, e, V$s, sep = "_"); x <- paste0("x", seq_along(src))
      if (V$coul) { src <- c(src, vars_coul_B); x <- c(x, vars_coul_B) }
      mu <- sapply(src, function(s) mean(tr[[s]], na.rm = TRUE)); sg <- sapply(src, function(s) sd(tr[[s]], na.rm = TRUE))
      prep <- function(d) { for (i in seq_along(src)) d[[x[i]]] <- (d[[src[i]]] - mu[i]) / sg[i]; d }
      trp <- prep(tr); app <- prep(ap)
      g <- taches[[e]]$garde(trp$label); z <- trp[g, ]; z$y <- as.integer(taches[[e]]$y(z$label))
      m <- ajuster_B(z, x)
      pc_tr[, e] <- predire_B(m, trp); pc_ap[, e] <- predire_B(m, app)
    }
    s <- c(D = meilleur_seuil(tr$label == "D", pc_tr[, "D"]))
    g <- tr$label != "D";            s[["F"]] <- meilleur_seuil(tr$label[g] == "F", pc_tr[g, "F"])
    g <- tr$label %in% c("L", "DL"); s[["T"]] <- meilleur_seuil(tr$label[g] == "DL", pc_tr[g, "T"])
    nD <- 1 - pc_ap[, "D"]; nF <- 1 - pc_ap[, "F"]
    pred[[length(pred) + 1]] <- data.frame(
      variante = v, ap[, c("site", "id", "date", "arbre", "espece", "annee", "pli_spatial", "PPfoliar", "label")],
      pL = round(nD * nF * (1 - pc_ap[, "T"]), 4), pD = round(pc_ap[, "D"], 4), pF = round(nD * pc_ap[, "F"], 4),
      pDL = round(nD * nF * pc_ap[, "T"], 4), predit = decider(pc_ap, s))
  }
  message(v, " fait (", round(difftime(Sys.time(), t0, units = "mins"), 1), " min)")
}
pred <- bind_rows(pred)
write.csv(pred, file.path(dir_res15, "predictions_variantes.csv"), row.names = FALSE)

# ── 7. Métriques ─────────────────────────────────────────────────────────────

f1_tab <- function(z, k) {
  tp <- sum(z$label == k & z$predit == k); fp <- sum(z$label != k & z$predit == k); fn <- sum(z$label == k & z$predit != k)
  data.frame(label = k, n = tp + fn, rappel = tp / max(tp + fn, 1), precision = tp / max(tp + fp, 1),
             f1 = 2 * tp / max(2 * tp + fp + fn, 1))
}
lab <- pred[!is.na(pred$label), ]
met <- bind_rows(lapply(split(lab, list(lab$variante, lab$site), drop = TRUE), function(z)
  cbind(variante = z$variante[1], site = z$site[1], bind_rows(lapply(c("L", "D", "F", "DL"), function(k) f1_tab(z, k))))))
write.csv(met, file.path(dir_res15, "metriques_variantes.csv"), row.names = FALSE)

classif <- readRDS(file.path(dir_pheno, "species_classification.rds"))
temp <- setNames(classif$Pheno_sp, gsub("_", " ", classif$species))
lab$temperament <- ifelse(lab$espece %in% names(temp), temp[lab$espece], "non classée")
mt <- bind_rows(lapply(split(lab[lab$site == "Mbalmayo", ], list(lab$variante[lab$site == "Mbalmayo"], lab$temperament[lab$site == "Mbalmayo"]), drop = TRUE),
  function(z) cbind(variante = z$variante[1], temperament = z$temperament[1], bind_rows(lapply(c("D", "F"), function(k) f1_tab(z, k))))))
write.csv(mt, file.path(dir_res15, "metriques_temperaments.csv"), row.names = FALSE)

# Écart de F1 à V0 : intervalle à 95 % en tirant les arbres avec remise (1000 tirages).
# On compte vrais positifs, faux positifs et faux négatifs par arbre, puis on pondère
# chaque arbre par le nombre de fois où il est tiré (rapide, quelques secondes).
set.seed(graine)
arbres <- unique(lab$arbre)
W <- sapply(1:1000, function(i) tabulate(match(sample(arbres, replace = TRUE), arbres), length(arbres)))
f1c <- function(tp, fp, fn) 2 * tp / (2 * tp + fp + fn)
compte_arbre <- function(z, k) {
  a <- data.frame(arbre = z$arbre, tp = z$label == k & z$predit == k, fp = z$label != k & z$predit == k, fn = z$label == k & z$predit != k)
  a <- aggregate(cbind(tp, fp, fn) ~ arbre, data = a, FUN = sum)
  w <- W[match(a$arbre, arbres), , drop = FALSE]
  list(pt = f1c(sum(a$tp), sum(a$fp), sum(a$fn)), bt = f1c(colSums(a$tp * w), colSums(a$fp * w), colSums(a$fn * w)))
}
ic <- bind_rows(lapply(c("tous", "Bouamir", "Mbalmayo"), function(st) bind_rows(lapply(c("D", "F", "DL"), function(k) {
  zz <- if (st == "tous") lab else lab[lab$site == st, ]
  m0 <- compte_arbre(zz[zz$variante == "V0_actuel", ], k)
  bind_rows(lapply(setdiff(names(variantes), "V0_actuel"), function(v) {
    m <- compte_arbre(zz[zz$variante == v, ], k); d <- m$bt - m0$bt
    data.frame(site = st, label = k, variante = v, F1_V0 = m0$pt, F1 = m$pt, ecart = m$pt - m0$pt,
               ic_bas = quantile(d, 0.025), ic_haut = quantile(d, 0.975), row.names = NULL)
  }))
}))))
write.csv(ic, file.path(dir_res15, "ic_ecarts_F1.csv"), row.names = FALSE)

# Courbes agrégées (Mbalmayo) : labels, compte des classes prédites, moyenne des probabilités
mb <- pred[pred$site == "Mbalmayo" & !is.na(pred$PPfoliar) & pred$PPfoliar != "", ]
mb$temperament <- ifelse(mb$espece %in% names(temp), temp[mb$espece], "non classée")
courbe <- function(z, groupe) z %>% group_by(variante, date) %>%
  summarise(groupe = groupe, n = n(), ref_D = 100 * mean(PPfoliar == "D"), ref_F = 100 * mean(PPfoliar == "F"),
            cpt_D = 100 * mean(predit == "D"), cpt_F = 100 * mean(predit == "F"),
            prob_D = 100 * mean(pD), prob_F = 100 * mean(pF), .groups = "drop")
cv <- bind_rows(courbe(mb, "Communauté"),
                bind_rows(lapply(c("Decidue", "Sempervirent", "unclear"), function(g) courbe(mb[mb$temperament == g, ], g))))
write.csv(cv, file.path(dir_res15, "courbes_variantes.csv"), row.names = FALSE)
mesure <- function(r, p) c(r = cor(r, p), EAM = mean(abs(p - r)), rapport = mean(p) / mean(r))
mc <- bind_rows(lapply(split(cv, list(cv$variante, cv$groupe), drop = TRUE), function(z) bind_rows(lapply(c("D", "F"), function(k)
  bind_rows(lapply(c("cpt", "prob"), function(a) {
    m <- mesure(z[[paste0("ref_", k)]], z[[paste0(a, "_", k)]])
    data.frame(variante = z$variante[1], groupe = z$groupe[1], phase = k, agregation = ifelse(a == "cpt", "compte", "probabilites"),
               r = m[["r"]], EAM = m[["EAM"]], rapport = m[["rapport"]])
  }))))))
write.csv(mc, file.path(dir_res15, "mesures_courbes.csv"), row.names = FALSE)

print(met %>% filter(label %in% c("D", "F")) %>% mutate(across(where(is.numeric), ~ round(.x, 3))))
print(mc %>% filter(phase == "F") %>% mutate(across(where(is.numeric), ~ round(.x, 3))))
cat("Fait. Résultats dans", dir_res15, "\n")
