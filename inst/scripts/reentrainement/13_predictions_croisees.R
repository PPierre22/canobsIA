###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 13 : prédictions croisées sur tous les arbres (modèle « tout combiné »)
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio, quand l'extraction (07b) est finie :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("13_predictions_croisees.R")
#   Durée : environ 2 h 30 avec 1 cœur (30 régressions ridge + 2 lectures des
#   features). Les étapes longues sont mises en cache : une relance reprend
#   là où le calcul s'était arrêté.
#
#   But : une prédiction pour CHAQUE couronne x date des deux sites (toutes
#   les années, labels purs, transitions et couples non retenus pour
#   l'apprentissage), faite par un modèle qui n'a jamais vu l'arbre. C'est ce
#   qu'il faut pour comparer les dynamiques agrégées (14_dynamiques_agregees.R)
#   aux labels sur toute la communauté.
#
#   Modèle « tout combiné » (retenu après les tests de 15_tests_flush.R) :
#     - niveau A (ridge) : 384 features DINOv3 + 6 indices de couleur de la
#       cellule (GCC = G/(R+G+B), RCC = R/(R+G+B), luminosité, bruts et
#       centrés-réduits par mosaïque) ;
#     - niveau B (effet espèce + site) : pour chaque étage, moyenne,
#       écart-type, quantiles 10 % et 90 % des scores de TOUS les points de la
#       couronne, plus la couleur de la couronne (GCC et RCC moyens, RCC 90 %,
#       luminosité, écart-type du RCC). Prédicteurs centrés-réduits.
#   Les dates ne sont jamais des prédicteurs.
#
#   Validation croisée sur les 5 plis spatiaux (damier de 100 m) : pour
#   chaque pli k, niveaux A et B appris sur les 4 autres plis (toutes
#   années), appliqués au pli k. Seuils qui maximisent le F1 sur ces 4 plis.
#   L'effet individu n'est pas utilisé : chaque arbre est prédit comme un
#   arbre jamais vu.
#
#   Deux découpages en classes :
#     LDF_DL     L / D / F / D-L            modèle principal (lu par 14)
#     LDF_DL_FL  L / D / F / D-L / F-L      test : ajoute la transition F-L
#   Pour F-L, on garde tous les labels F-L sans incertitude, même ceux
#   marqués « désynchronisés » (c'est le cas de presque tous les F-L : une
#   partie de la couronne en flush, l'autre non).
#
#   Sorties : D:/IA_train/modele_13/
#     predictions_croisees.csv     une ligne par couronne x date (LDF_DL)
#     predictions_croisees_FL.csv  idem, découpage avec F-L
#     metriques_croisees.csv       rappel, précision, F1 par label, site et découpage
#     passe1.rds, coefs_A.rds, resumes_couronnes.rds   caches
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

if (!exists("dir_res13")) dir_res13 <- file.path(base, "modele_13")
dir_res        <- dir_res13
modele         <- "dinov3_vits16"
labels_DL      <- c("D-L", "L-D")
labels_FL      <- c("F-L", "L-F")
min_valid_frac <- 1
min_points     <- 3
max_points     <- 5
ratio_L        <- 3
graine         <- 1
if (!exists("n_coeurs")) n_coeurs <- if (.Platform$OS.type == "windows") 1 else 2   # 2 au plus : chaque régression prend 3 à 4 Go
dir.create(dir_res, showWarnings = FALSE, recursive = TRUE)
vars_couleur <- c("gcc", "rcc", "bri", "z_gcc", "z_rcc", "z_bri")
vars_coul_B  <- c("c_gcc", "c_rcc", "c_rcc90", "c_bri", "c_rcc_sd")
resumes      <- c("m", "sd", "q10", "q90")

# ── 1. Tous les couples couronne x date ──────────────────────────────────────

couples <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                    stringsAsFactors = FALSE) %>%
  mutate(ok = PPuncertainty %in% 0 & desynchr %in% 0,
         label = case_when(!is.na(label_pur)                              ~ label_pur,
                           ok & PPfoliar %in% labels_DL                   ~ "DL",
                           PPuncertainty %in% 0 & PPfoliar %in% labels_FL ~ "FL",
                           TRUE                                           ~ NA_character_),   # NA : prédit, jamais appris
         date = as.character(as.Date(date)), arbre = paste(site, id, sep = "_"),
         espece = ifelse(is.na(espece) | espece == "", "inconnue", espece))
cat("Couples :", nrow(couples), "dont", sum(!is.na(couples$label)), "avec un label L, D, F, D-L ou F-L\n")

# Étages de chaque découpage. Le label FL n'est vu que par le découpage LDF_DL_FL.
etages <- list(
  LDF_DL_D  = list(garde = function(l) l %in% c("L", "D", "F", "DL"),       y = function(l) l == "D"),
  LDF_DL_F  = list(garde = function(l) l %in% c("L", "F", "DL"),            y = function(l) l == "F"),
  T         = list(garde = function(l) l %in% c("L", "DL"),                 y = function(l) l == "DL"),
  FL_D      = list(garde = function(l) l %in% c("L", "D", "F", "DL", "FL"), y = function(l) l == "D"),
  FL_F      = list(garde = function(l) l %in% c("L", "F", "DL", "FL"),      y = function(l) l == "F"),
  FL_R      = list(garde = function(l) l %in% c("L", "FL"),                 y = function(l) l == "FL"))
decoupages <- list(
  LDF_DL    = c(D = "LDF_DL_D", F = "LDF_DL_F", T = "T"),
  LDF_DL_FL = c(D = "FL_D", F = "FL_F", T = "T", R = "FL_R"))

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
meilleur_seuil <- function(y, p) {        # seuil qui maximise le F1
  if (!any(y) || all(y)) return(0.5)
  cand <- unique(quantile(p, seq(0.01, 0.999, by = 0.0025), names = FALSE))
  f <- sapply(cand, function(t) { pr <- p > t; tp <- sum(pr & y); 2 * tp / max(2 * tp + (sum(y) - tp) + (sum(pr) - tp), 1) })
  cand[which.max(f)]
}
ajuster_B <- function(d, x) {
  fx <- paste(x, collapse = " + ")
  f <- as.formula(paste("y ~", fx, if (length(unique(d$site)) > 1) "+ site", "+ (1 | espece)"))
  ctl <- glmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
  # nAGQ = 0 : approximation rapide (secondes au lieu de dizaines de minutes avec 9 prédicteurs),
  # la même que dans les tests de 15_tests_flush.R
  m <- tryCatch(glmer(f, binomial, data = d, control = ctl, nAGQ = 0), error = function(e) NULL)
  if (is.null(m)) { message("   effet espèce impossible à ajuster : modèle sans effet aléatoire")
                    m <- glm(as.formula(paste("y ~", fx, if (length(unique(d$site)) > 1) "+ site")), binomial, data = d) }
  m
}
predire_B <- function(m, nd) if (inherits(m, "glmerMod")) predict(m, nd, type = "response", allow.new.levels = TRUE) else predict(m, nd, type = "response")

fichiers <- list.files(file.path(dir_feat, unique(couples$site), modele, "crowns"), "\\.parquet$", full.names = TRUE)
if (exists("max_fichiers")) fichiers <- fichiers[round(seq(1, length(fichiers), length.out = max_fichiers))]   # essai rapide
cat(length(fichiers), "mosaïques\n")

# ── 3. Passe 1 : points d'apprentissage et couleur des couronnes ─────────────

cache1 <- file.path(dir_res, "passe1.rds")
if (file.exists(cache1) && identical(readRDS(cache1)$fichiers, sort(basename(fichiers)))) {
  p1 <- readRDS(cache1)
} else {
  t0 <- Sys.time(); set.seed(graine)
  morceaux <- lapply(seq_along(fichiers), function(i) {
    t <- lire(fichiers[i])
    vars <- grep("^f\\d+$", names(t), value = TRUE)
    coul <- t %>% group_by(site, id, date) %>%
      summarise(c_gcc = mean(z_gcc), c_rcc = mean(z_rcc), c_rcc90 = quantile(z_rcc, 0.9, names = FALSE),
                c_bri = mean(z_bri), c_rcc_sd = sd(z_rcc), .groups = "drop")
    app <- t[!is.na(t$label), ] %>% group_by(site, id, date) %>% slice_sample(n = max_points) %>% ungroup() %>% as.data.frame()
    if (i %% 20 == 0) message("passe 1 : ", i, " / ", length(fichiers), " (", round(difftime(Sys.time(), t0, units = "mins")), " min)")
    list(meta = app[, c("site", "id", "date", "label", "bloc", "pli_spatial")],
         X = as.matrix(app[, c(vars, vars_couleur)]), coul = coul)
  })
  p1 <- list(fichiers = sort(basename(fichiers)),
             meta = bind_rows(lapply(morceaux, `[[`, "meta")),
             X = do.call(rbind, lapply(morceaux, `[[`, "X")),
             coul = bind_rows(lapply(morceaux, `[[`, "coul")))
  rm(morceaux); gc()
  saveRDS(p1, cache1)
}
cat("Apprentissage :", nrow(p1$X), "points de", n_distinct(paste(p1$meta$site, p1$meta$id, p1$meta$date)),
    "couronnes x dates labellisées\n")
print(table(label = p1$meta$label[!duplicated(paste(p1$meta$site, p1$meta$id, p1$meta$date))]))

# ── 4. Niveau A : 5 plis x 6 étages (features + couleur) ─────────────────────

cache2 <- file.path(dir_res, "coefs_A.rds")
if (file.exists(cache2) && identical(readRDS(cache2)$fichiers, p1$fichiers)) {
  coefs <- readRDS(cache2)$coefs
} else {
  t0 <- Sys.time()
  grille <- expand.grid(k = sort(unique(p1$meta$pli_spatial)), e = names(etages), stringsAsFactors = FALSE)
  un_fit <- function(r) {
    k <- grille$k[r]; e <- grille$e[r]
    set.seed(graine * 100 + k)
    lab <- p1$meta$label
    tr <- which(p1$meta$pli_spatial != k)
    lignes <- sous_ech(tr[etages[[e]]$garde(lab[tr])], lab)
    y <- factor(etages[[e]]$y(lab[lignes]))
    g <- unique(p1$meta$bloc[lignes]); fid <- sample(rep_len(1:5, length(g)))[match(p1$meta$bloc[lignes], g)]
    fit <- cv.glmnet(p1$X[lignes, , drop = FALSE], y, family = "binomial", alpha = 0, standardize = TRUE,
                     weights = poids_equilibres(y), foldid = fid, type.measure = "deviance", nlambda = 30)
    b <- as.matrix(coef(fit, s = "lambda.1se"))[, 1]
    message("niveau A : pli ", k, ", étage ", e, " fait (", round(difftime(Sys.time(), t0, units = "mins")), " min)")
    b
  }
  res <- if (n_coeurs > 1) mclapply(seq_len(nrow(grille)), un_fit, mc.cores = n_coeurs, mc.preschedule = FALSE)
         else lapply(seq_len(nrow(grille)), un_fit)
  if (any(sapply(res, function(b) !is.numeric(b)))) stop("une régression du niveau A a échoué (mémoire ?) : relancer avec n_coeurs <- 1", call. = FALSE)
  coefs <- setNames(res, paste(grille$k, grille$e, sep = "|"))
  saveRDS(list(fichiers = p1$fichiers, coefs = coefs), cache2)
}
vars_A <- names(coefs[[1]])[-1]          # features + couleur, dans l'ordre des coefficients

# ── 5. Passe 2 : scores de tous les points, résumés par couronne x date ──────

cache3 <- file.path(dir_res, "resumes_couronnes.rds")
if (file.exists(cache3) && identical(readRDS(cache3)$fichiers, p1$fichiers)) {
  cd <- readRDS(cache3)$cd
} else {
  t0 <- Sys.time()
  cd <- bind_rows(lapply(seq_along(fichiers), function(i) {
    t <- lire(fichiers[i])
    t$cle <- paste(t$site, t$id, t$date)
    out <- t[!duplicated(t$cle), c("site", "id", "date", "pli_spatial")]
    X <- cbind(1, as.matrix(t[, vars_A]))
    for (e in names(etages)) {
      s <- numeric(nrow(t))
      for (k in unique(t$pli_spatial)) {
        w <- t$pli_spatial == k
        s[w] <- X[w, , drop = FALSE] %*% coefs[[paste(k, e, sep = "|")]]
      }
      z <- data.frame(cle = t$cle, s = s) %>% group_by(cle) %>%
        summarise(m = mean(s), sd = sd(s), q10 = quantile(s, 0.1, names = FALSE),
                  q90 = quantile(s, 0.9, names = FALSE), .groups = "drop")
      z <- z[match(paste(out$site, out$id, out$date), z$cle), -1]
      names(z) <- paste(e, names(z), sep = "_")
      out <- cbind(out, z)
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
cd$c_rcc_sd[is.na(cd$c_rcc_sd)] <- 0
cat("Couronnes x dates à prédire :", nrow(cd), "\n")

# ── 6. Niveau B (effet espèce) et décision, pli par pli ──────────────────────

pred <- list(LDF_DL = list(), LDF_DL_FL = list())
for (dec in names(decoupages)) {
  et <- decoupages[[dec]]
  for (k in sort(unique(cd$pli_spatial))) {
    tr <- cd[cd$pli_spatial != k & !is.na(cd$label), ]; ap <- cd[cd$pli_spatial == k, ]
    if (dec == "LDF_DL") tr <- tr[tr$label != "FL", ]
    pc_tr <- matrix(NA_real_, nrow(tr), length(et), dimnames = list(NULL, names(et)))
    pc_ap <- matrix(NA_real_, nrow(ap), length(et), dimnames = list(NULL, names(et)))
    for (r in names(et)) {
      e <- et[[r]]
      src <- c(paste(e, resumes, sep = "_"), vars_coul_B); x <- paste0("x", seq_along(src))
      mu <- sapply(src, function(s) mean(tr[[s]], na.rm = TRUE)); sg <- sapply(src, function(s) sd(tr[[s]], na.rm = TRUE))
      prep <- function(d) { for (i in seq_along(src)) d[[x[i]]] <- (d[[src[i]]] - mu[i]) / sg[i]; d }
      trp <- prep(tr); app <- prep(ap)
      g <- etages[[e]]$garde(trp$label); z <- trp[g, ]; z$y <- as.integer(etages[[e]]$y(z$label))
      m <- ajuster_B(z, x)
      pc_tr[, r] <- predire_B(m, trp); pc_ap[, r] <- predire_B(m, app)
    }
    # Seuils F1 (sur les 4 plis d'apprentissage), puis décision : D, sinon F, sinon D-L, sinon F-L, sinon L
    s <- c(D = meilleur_seuil(tr$label == "D", pc_tr[, "D"]))
    g <- tr$label != "D";            s[["F"]] <- meilleur_seuil(tr$label[g] == "F", pc_tr[g, "F"])
    g <- tr$label %in% c("L", "DL"); s[["T"]] <- meilleur_seuil(tr$label[g] == "DL", pc_tr[g, "T"])
    if ("R" %in% names(et)) { g <- tr$label %in% c("L", "FL"); s[["R"]] <- meilleur_seuil(tr$label[g] == "FL", pc_tr[g, "R"]) }
    predit <- rep("L", nrow(ap))
    if ("R" %in% names(et)) predit[pc_ap[, "R"] > s[["R"]]] <- "FL"
    predit[pc_ap[, "T"] > s[["T"]]] <- "DL"
    predit[pc_ap[, "F"] > s[["F"]]] <- "F"
    predit[pc_ap[, "D"] > s[["D"]]] <- "D"
    nD <- 1 - pc_ap[, "D"]; nF <- 1 - pc_ap[, "F"]; reste <- nD * nF
    pR <- if ("R" %in% names(et)) pc_ap[, "R"] else 0
    pred[[dec]][[length(pred[[dec]]) + 1]] <- data.frame(
      features = modele, version = dec, modele_B = "M2_espece", variante = "tout_combine",
      ap[, c("site", "id", "date", "espece", "annee", "pli_spatial", "PPfoliar")], label5 = ap$label,
      L = round(reste * (1 - pc_ap[, "T"]) * (1 - pR), 4), D = round(pc_ap[, "D"], 4), F = round(nD * pc_ap[, "F"], 4),
      DL = round(reste * pc_ap[, "T"], 4), FL = round(reste * (1 - pc_ap[, "T"]) * pR, 4), DF = 0, predit = predit)
    message(dec, ", pli ", k, " : niveau B fait (seuils ", paste(names(s), round(s, 3), collapse = ", "), ")")
  }
}
pred <- lapply(pred, bind_rows)
p_main <- pred$LDF_DL; p_main$FL <- NULL
p_main$label5[p_main$label5 %in% "FL"] <- NA          # comme avant : F-L non appris dans le modèle principal
write.csv(p_main, file.path(dir_res, "predictions_croisees.csv"), row.names = FALSE)
write.csv(pred$LDF_DL_FL, file.path(dir_res, "predictions_croisees_FL.csv"), row.names = FALSE)

# ── 7. Contrôle : rappel, précision, F1 par label et par découpage ───────────
#   Les deux découpages sont mesurés sur les MÊMES couronnes x dates : toutes
#   celles qui ont un label L, D, F, D-L ou F-L. Le découpage sans F-L se
#   trompe forcément sur les F-L ; on donne aussi la mesure sans les F-L.

f1_tab <- function(z, k) {
  tp <- sum(z$label5 == k & z$predit == k); fp <- sum(z$label5 != k & z$predit == k); fn <- sum(z$label5 == k & z$predit != k)
  data.frame(label = k, n = tp + fn, rappel = tp / max(tp + fn, 1), precision = tp / max(tp + fp, 1),
             f1 = 2 * tp / max(2 * tp + fp + fn, 1))
}
evalue <- bind_rows(pred$LDF_DL, pred$LDF_DL_FL)
evalue <- evalue[!is.na(evalue$label5), ]
met <- bind_rows(lapply(c("avec_FL", "sans_FL"), function(jeu) {
  z0 <- if (jeu == "sans_FL") evalue[evalue$label5 != "FL", ] else evalue
  bind_rows(lapply(split(z0, list(z0$version, z0$site), drop = TRUE), function(z)
    cbind(couronnes = jeu, version = z$version[1], site = z$site[1],
          bind_rows(lapply(c("L", "D", "F", "DL", "FL"), function(k) f1_tab(z, k))))))
}))
write.csv(met, file.path(dir_res, "metriques_croisees.csv"), row.names = FALSE)
print(met %>% filter(label != "L") %>% mutate(across(where(is.numeric), ~ round(.x, 3))))
cat("Fait :", nrow(p_main), "couronnes x dates prédites. Lancer ensuite 14_dynamiques_agregees.R\n")
