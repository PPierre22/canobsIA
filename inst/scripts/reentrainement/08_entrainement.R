###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 8 : entraînement, test, et intérêt des effets site / espèce / individu
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("08_entrainement.R")
#   Peut tourner pendant le grand calcul (07b) : il prend les mosaïques déjà
#   finies. Les chiffres définitifs : le relancer quand 07b est terminé.
#
#   ── Découpage des données (couronne x date) ───────────────────────────────
#     - test spatial         : un pli du damier de blocs de 100 m (20 % des
#                              blocs), années avant 2025 -> arbres jamais vus ;
#     - test temporel        : l'année 2025, autres blocs -> dates jamais vues
#                              d'arbres vus ;
#     - test spatio-temporel : ce pli en 2025 -> ni l'arbre ni l'année vus ;
#     - entraînement         : tout le reste. Les réglages s'y font par
#                              validation croisée sur les 4 autres plis.
#     Le pli de test est choisi une fois pour toutes (proportions de D et de F
#     les plus proches de l'ensemble) et écrit dans plan_test.csv.
#     Le test n'est regardé qu'à la fin : on choisit le modèle sur la validation
#     croisée, pas sur le test.
#
#   ── Deux tâches, toujours ─────────────────────────────────────────────────
#     - D contre le reste (L + F) ;
#     - L / D / F, en deux étages : D contre le reste, puis F contre L parmi les
#       non-D. P(D), P(F) = (1 - P(D)) x P(F | non-D), P(L) = le reste.
#
#   ── Deux niveaux de modèle ────────────────────────────────────────────────
#     A. Features -> score : régression logistique ridge (glmnet) sur toutes les
#        features, poids équilibrés entre classes. Pas de sélection de
#        variables (au pilote, lasso et elastic net ne faisaient pas mieux) :
#        la pénalité ridge s'en charge. Appris sur les points, puis moyenné par
#        couronne x date. Scores de l'entraînement : hors pli (le modèle n'a
#        jamais vu le bloc), pour que le niveau B ne soit pas trop optimiste.
#     B. Score -> label, avec ou sans effets (glm / glmer, par couronne x date) :
#          M0  score seul
#          M1  + site
#          M2  + espèce (effet aléatoire)
#          M3  + espèce + individu (effets aléatoires)
#          M4  + espèce avec sa propre pente sur le score + individu
#        On compare leur ajustement (AIC, variance des effets) et leurs
#        prédictions sur les trois tests. Un arbre ou une espèce jamais vu
#        reçoit l'effet moyen (0) : c'est le cas du test spatial pour
#        l'individu. Le test temporel dit ce qu'apporte le suivi d'un arbre
#        déjà connu.
#     Décision : D si P(D) dépasse un seuil ; sinon F si P(F | non-D) dépasse
#     un second seuil ; sinon L. Deux règles, comparées côte à côte :
#       - « frequence » : seuils = fréquences des D et des F à l'entraînement
#         (0,5 pour le ridge seul, appris avec des poids équilibrés) ;
#       - « regle_cv » : seuils qui maximisent le F1 des D puis des F sur les
#         prédictions hors pli de l'entraînement (jamais sur le test).
#     Les aires sous les courbes ne dépendent pas du seuil : ce sont elles qui
#     disent si un modèle trie mieux les observations.
#
#   ── Autres mesures ────────────────────────────────────────────────────────
#     - inter-site : niveau A appris sur un site, appliqué à l'autre ;
#     - espèce jamais vue : pour chaque espèce assez fréquente, M2 appris avec
#       ou sans elle, comparé sur ses arbres du test spatial ;
#     - intervalles de confiance à 95 % par bootstrap des arbres.
#
#   Sorties (D:/IA_train/modele_08) :
#     plan_test.csv            découpage de chaque couronne x date
#     scores_A_<modèle>.rds    scores du niveau A (repris si les données n'ont pas changé)
#     metriques_cv.csv         validation croisée (choix du modèle de features)
#     metriques_test.csv       les tests, avec intervalles de confiance
#     effets.csv               AIC et variances des effets (niveau B)
#     espece_non_vue.csv, intersite.csv, predictions_test.csv
#     modeles_<modèle>.rds     modèles finaux (A et B), pour cartographier ensuite
#
###############################################################################

library(arrow)
library(dplyr)
library(glmnet)
library(lme4)

ici <- c(tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) NULL),
         tryCatch(dirname(rstudioapi::getSourceEditorContext()$path), error = function(e) NULL),
         getwd(), "C:/R_projects/canobsIA_trainData")
ici <- ici[nzchar(ici) & file.exists(file.path(ici, "07_parametres.R"))][1]
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")   # base, dir_feat, modeles

# ── 0. Réglages ──────────────────────────────────────────────────────────────

dir_res        <- file.path(base, "modele_08")
annee_test     <- 2025
min_valid_frac <- 1      # cellule entièrement dans la mosaïque
min_points     <- 3      # couronne x date gardée si au moins 3 points valides
max_points     <- 5      # au plus 5 points tirés par couronne x date (mémoire)
ratio_L        <- 3      # entraînement du niveau A : au plus 3 points L pour 1 point D ou F
min_couronnes_espece <- 15   # espèces testées « jamais vues »
n_boot         <- 200    # bootstrap des arbres (intervalles de confiance)
graine         <- 1
beta_seuil     <- 1      # réglage des seuils : 1 = F1 (précision et rappel à égalité) ;
                         # 0,5 = la précision compte deux fois plus que le rappel (moins de faux D)
modeles_feat   <- modeles    # les 3 modèles de 07_parametres.R
if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])
dir.create(dir_res, showWarnings = FALSE, recursive = TRUE)

# ── 1. Labels et découpage train / test ──────────────────────────────────────

couples <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                    stringsAsFactors = FALSE) %>%
  filter(!is.na(label_pur)) %>%
  mutate(date = as.character(as.Date(date)), arbre = paste(site, id, sep = "_"),
         espece = ifelse(is.na(espece) | espece == "", "inconnue", espece))

avant <- couples$annee != annee_test
glob <- c(D = mean(couples$label_pur[avant] == "D"), F = mean(couples$label_pur[avant] == "F"))
ecart <- sapply(sort(unique(couples$pli_spatial)), function(k) {
  sel <- avant & couples$pli_spatial == k
  sum(abs(c(mean(couples$label_pur[sel] == "D"), mean(couples$label_pur[sel] == "F")) - glob) / glob)
})
pli_test <- sort(unique(couples$pli_spatial))[which.min(ecart)]

couples <- couples %>% mutate(jeu = case_when(
  pli_spatial == pli_test & annee == annee_test ~ "test_spatiotemporel",
  pli_spatial == pli_test                       ~ "test_spatial",
  annee == annee_test                           ~ "test_temporel",
  TRUE                                          ~ "entrainement"))
cat("Pli de test spatial :", pli_test, "\n")
print(table(couples$jeu, couples$label_pur))
write.csv(select(couples, site, id, date, label_pur, espece, bloc, pli_spatial, annee, jeu),
          file.path(dir_res, "plan_test.csv"), row.names = FALSE)

# ── 2. Outils ────────────────────────────────────────────────────────────────

poids_equilibres <- function(y) { w <- 1 / table(y)[as.character(y)]; as.numeric(w / mean(w)) }

# Lecture des features d'un modèle : points complets, au plus max_points par couronne x date
lire_features <- function(modele, fichiers) {
  set.seed(graine)
  bind_rows(lapply(fichiers, function(x) {
    t <- as.data.frame(read_parquet(x))
    vars <- grep("^f\\d+$", names(t), value = TRUE)
    t$id <- as.character(t$id); t$date <- as.character(t$date); t$site <- as.character(t$site)
    t <- t[t$valid_frac >= min_valid_frac, c("site", "id", "date", vars)]
    t %>% inner_join(select(couples, site, id, date, arbre, label_pur, espece, bloc, pli_spatial, annee, jeu),
                     by = c("site", "id", "date")) %>%
      group_by(site, id, date) %>% filter(n() >= min_points) %>% slice_sample(n = max_points) %>% ungroup()
  }))
}

# Garde tous les points D et F, et au plus ratio_L fois plus de points L
sous_ech <- function(lignes, lab) {
  l <- lignes[lab[lignes] == "L"]; autres <- lignes[lab[lignes] != "L"]
  sort(c(autres, if (length(l) > ratio_L * length(autres)) sample(l, ratio_L * length(autres)) else l))
}

# Niveau A : une régression ridge binaire ; lambda choisi par validation croisée groupée par bloc
ajuster_A <- function(X, y, groupe) {
  g <- unique(groupe); fid <- sample(rep_len(1:5, length(g)))[match(groupe, g)]
  cv.glmnet(X, y, family = "binomial", alpha = 0, standardize = TRUE, weights = poids_equilibres(y),
            foldid = fid, type.measure = "deviance", nlambda = 30)
}
lien <- function(fit, X) as.numeric(predict(fit, X, s = "lambda.1se", type = "link"))

# Les deux scores (D contre reste ; F contre L parmi les non-D) appris sur `tr`, calculés sur `ap`
scores_A <- function(X, d, tr, ap, garder = FALSE) {
  out <- matrix(NA_real_, length(ap), 2, dimnames = list(NULL, c("sD", "sF")))
  fits <- list()
  for (tache in c("sD", "sF")) {
    lignes <- if (tache == "sD") tr else tr[d$label_pur[tr] != "D"]
    lignes <- sous_ech(lignes, d$label_pur)
    y <- if (tache == "sD") factor(d$label_pur[lignes] == "D") else factor(d$label_pur[lignes] == "F")
    fit <- ajuster_A(X[lignes, , drop = FALSE], y, d$bloc[lignes])
    out[, tache] <- lien(fit, X[ap, , drop = FALSE])
    if (garder) fits[[tache]] <- fit
  }
  list(s = out, fits = fits)
}

# Probabilités des 3 classes à partir de P(D) et P(F | non-D)
proba3 <- function(pD, pF) cbind(L = (1 - pD) * (1 - pF), D = pD, F = (1 - pD) * pF)

auc_rang <- function(y, p) {
  n1 <- sum(y); n0 <- sum(!y); if (!n1 || !n0) return(NA)
  (sum(rank(p)[y]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
pr_auc <- function(y, p) {           # précision moyenne (aire sous la courbe précision-rappel)
  if (!any(y)) return(NA)
  o <- order(-p); y <- y[o]; tp <- cumsum(y); mean((tp / seq_along(y))[y])
}

# Scores d'une couronne x date : obs (L/D/F), P (matrice L, D, F), seuils de décision
# c(D = seuil sur P(D), F = seuil sur P(F | non-D))
metriques <- function(obs, P, seuils) {
  yD <- obs == "D"; predD <- P[, "D"] > seuils[["D"]]
  pFc <- P[, "F"] / pmax(1 - P[, "D"], 1e-12)
  pred3 <- ifelse(predD, "D", ifelse(pFc > seuils[["F"]], "F", "L"))
  tp <- sum(predD & yD); fp <- sum(predD & !yD); fn <- sum(!predD & yD)
  rec <- sapply(c("L", "D", "F"), function(k) if (any(obs == k)) mean(pred3[obs == k] == k) else NA)
  pre <- sapply(c("L", "D", "F"), function(k) if (any(pred3 == k)) mean(obs[pred3 == k] == k) else NA)
  f1 <- ifelse(is.na(rec) | is.na(pre) | rec + pre == 0, 0, 2 * rec * pre / (rec + pre))
  c(n = length(obs), n_D = sum(yD), n_F = sum(obs == "F"),
    DvR_auc = auc_rang(yD, P[, "D"]), DvR_pr_auc = pr_auc(yD, P[, "D"]),
    DvR_f1_D = 2 * tp / max(2 * tp + fp + fn, 1), DvR_rappel_D = tp / max(sum(yD), 1),
    DvR_precision_D = tp / max(tp + fp, 1),
    DvR_exact_equil = mean(c(tp / max(sum(yD), 1), sum(!predD & !yD) / max(sum(!yD), 1))),
    LDF_rappel_L = rec[["L"]], LDF_rappel_D = rec[["D"]], LDF_rappel_F = rec[["F"]],
    LDF_exact_equil = mean(rec, na.rm = TRUE), LDF_f1_macro = mean(f1))
}

# Seuils qui maximisent le F-bêta des D (sur tous), puis celui des F (parmi les non-D observés)
regler_seuils <- function(obs, P) {
  meilleur <- function(y, p) {
    cand <- unique(quantile(p, seq(0.5, 0.999, by = 0.0025), names = FALSE))
    b2 <- beta_seuil^2       # F-bêta : bêta < 1 favorise la précision, bêta > 1 le rappel
    f1 <- sapply(cand, function(t) { pr <- p > t; tp <- sum(pr & y)
                                     (1 + b2) * tp / max((1 + b2) * tp + b2 * (sum(y) - tp) + (sum(pr) - tp), 1) })
    cand[which.max(f1)]
  }
  nonD <- obs != "D"
  c(D = meilleur(obs == "D", P[, "D"]),
    F = meilleur(obs[nonD] == "F", P[nonD, "F"] / pmax(1 - P[nonD, "D"], 1e-12)))
}

# Bootstrap des arbres : intervalle de confiance à 95 % de chaque mesure
avec_ic <- function(obs, P, prev, arbre) {
  est <- metriques(obs, P, prev)
  a <- unique(arbre); idx <- split(seq_along(arbre), arbre)
  b <- replicate(n_boot, { tir <- unlist(idx[sample(a, replace = TRUE)], use.names = FALSE)
                           metriques(obs[tir], P[tir, , drop = FALSE], prev) })
  data.frame(mesure = names(est), valeur = as.numeric(est),
             ic_bas = apply(b, 1, quantile, 0.025, na.rm = TRUE), ic_haut = apply(b, 1, quantile, 0.975, na.rm = TRUE))
}

# Niveau B
formules <- list(
  M0_score            = y ~ s,
  M1_site             = y ~ s + site,
  M2_espece           = y ~ s + site + (1 | espece),
  M3_espece_individu  = y ~ s + site + (1 | espece) + (1 | arbre),
  M4_pente_espece     = y ~ s + site + (1 + s | espece) + (1 | arbre))

ajuster_B <- function(f, d) {
  if (length(unique(d$site)) < 2) f <- update(f, . ~ . - site)
  if (!grepl("|", paste(deparse(f), collapse = ""), fixed = TRUE)) glm(f, binomial, data = d)
  else glmer(f, binomial, data = d, control = glmerControl(optimizer = "bobyqa", calc.derivs = FALSE))
}
predire_B <- function(m, nd) {
  if (inherits(m, "glmerMod")) predict(m, nd, type = "response", allow.new.levels = TRUE)
  else predict(m, nd, type = "response")
}
# Les deux étages d'un modèle B : D contre reste (tous), F contre L (non-D)
ajuster_B2 <- function(f, d) {
  dD <- transform(d, y = as.integer(label_pur == "D"), s = sD)
  dF <- transform(d[d$label_pur != "D", ], y = as.integer(label_pur == "F"), s = sF)
  list(D = ajuster_B(f, dD), F = ajuster_B(f, dF))
}
proba_B2 <- function(m2, nd) proba3(predire_B(m2$D, transform(nd, s = sD)), predire_B(m2$F, transform(nd, s = sF)))

resume_effets <- function(m, nom, etage) {
  vc <- if (inherits(m, "glmerMod")) as.data.frame(VarCorr(m)) else NULL
  base_ <- data.frame(modele_B = nom, etage = etage, AIC = AIC(m), BIC = BIC(m), n = nobs(m),
                      singulier = inherits(m, "glmerMod") && isSingular(m))
  if (is.null(vc) || !nrow(vc)) return(cbind(base_, effet = NA, variance = NA, icc_latent = NA))
  vc <- vc[is.na(vc$var2), ]
  cbind(base_, effet = paste(vc$grp, vc$var1), variance = vc$vcov, icc_latent = vc$vcov / (sum(vc$vcov) + pi^2 / 3))
}

# ── 3. Boucle sur les modèles de features ────────────────────────────────────

res_cv <- list(); res_test <- list(); res_eff <- list(); res_esp <- list(); res_is <- list(); pred_test <- list()

for (modele in modeles_feat) {
  fichiers <- list.files(file.path(dir_feat, unique(couples$site), modele, "crowns"), "\\.parquet$", full.names = TRUE)
  if (!length(fichiers)) { message(modele, " : pas encore de features, sauté"); next }
  cache <- file.path(dir_res, paste0("scores_A_", modele, ".rds"))
  ca <- if (file.exists(cache)) readRDS(cache) else NULL

  if (is.null(ca) || !identical(ca$fichiers, sort(basename(fichiers)))) {
    t0 <- Sys.time()
    d <- lire_features(modele, fichiers)
    vars <- grep("^f\\d+$", names(d), value = TRUE)
    X <- as.matrix(d[, vars]); d <- as.data.frame(d[, setdiff(names(d), vars)])
    cat(modele, ":", length(fichiers), "mosaïques,", nrow(d), "points,",
        n_distinct(paste(d$arbre, d$date)), "couronnes x dates\n")
    set.seed(graine)
    tr <- which(d$jeu == "entrainement"); te <- which(d$jeu != "entrainement")
    sc <- matrix(NA_real_, nrow(d), 2, dimnames = list(NULL, c("sD", "sF")))
    # scores hors pli de l'entraînement (4 plis spatiaux restants)
    for (k in sort(unique(d$pli_spatial[tr]))) {
      ap <- tr[d$pli_spatial[tr] == k]
      sc[ap, ] <- scores_A(X, d, setdiff(tr, ap), ap)$s
      message(modele, " : pli ", k, " fait")
    }
    # modèle final du niveau A : tout l'entraînement, appliqué aux tests
    fin <- scores_A(X, d, tr, te, garder = TRUE)
    sc[te, ] <- fin$s
    # inter-site : niveau A appris sur un site (entraînement), appliqué à l'autre (avant 2025)
    is_sc <- list()
    if (length(unique(d$site)) == 2) for (s in unique(d$site)) {
      tr_s <- tr[d$site[tr] == s]; ap <- which(d$site != s & d$annee != annee_test)
      is_sc[[s]] <- data.frame(d[ap, c("site", "id", "arbre", "date", "label_pur")], scores_A(X, d, tr_s, ap)$s,
                               appris_sur = s)
    }
    # moyenne par couronne x date
    cd <- data.frame(d[, c("site", "id", "arbre", "date", "label_pur", "espece", "pli_spatial", "annee", "jeu")], sc) %>%
      group_by(site, id, arbre, date, label_pur, espece, pli_spatial, annee, jeu) %>%
      summarise(sD = mean(sD), sF = mean(sF), n_points = n(), .groups = "drop") %>% as.data.frame()
    is_cd <- lapply(is_sc, function(z) z %>% group_by(appris_sur, site, arbre, date, label_pur) %>%
                      summarise(sD = mean(sD), sF = mean(sF), .groups = "drop"))
    ca <- list(fichiers = sort(basename(fichiers)), cd = cd, intersite = is_cd, fits_A = fin$fits, vars = vars,
               secondes = as.numeric(difftime(Sys.time(), t0, units = "secs")))
    saveRDS(ca, cache)
    rm(X, d); gc()
    message(modele, " : niveau A en ", round(ca$secondes / 60), " min")
  } else message(modele, " : niveau A repris de ", basename(cache))

  cd <- ca$cd
  cd$site <- factor(cd$site); cd$espece <- factor(cd$espece); cd$arbre <- factor(cd$arbre)
  tr <- cd[cd$jeu == "entrainement", ]
  prev <- c(D = mean(tr$label_pur == "D"), F = mean(tr$label_pur[tr$label_pur != "D"] == "F"))   # seuils du niveau B

  # Pour chaque modèle : prédictions hors pli de l'entraînement (validation croisée par blocs),
  # seuils réglés dessus, puis tests. Deux règles de décision, côte à côte :
  #   "frequence"  : seuil = fréquence des D (et des F parmi les non-D) à l'entraînement
  #                  (0,5 pour le ridge seul, appris avec des poids équilibrés) ;
  #   "regle_cv"   : seuil qui maximise le F1 des D, puis celui des F parmi les non-D,
  #                  sur les prédictions hors pli. Le test n'intervient jamais.
  P_A <- function(z) proba3(plogis(z$sD), plogis(z$sF))
  prevA <- c(D = 0.5, F = 0.5)
  noter <- function(nom, P_cv, ok, predire_test, seuil_freq) {
    seuils <- list(frequence = seuil_freq,
                   regle_cv = regler_seuils(tr$label_pur[ok], P_cv[ok, , drop = FALSE]))
    seuils_B[[nom]] <<- seuils
    for (r in names(seuils)) {
      res_cv[[length(res_cv) + 1]] <<- data.frame(features = modele, modele_B = nom, seuil = r,
                                                  seuil_D = seuils[[r]][["D"]], seuil_F = seuils[[r]][["F"]],
                                                  avec_ic(tr$label_pur[ok], P_cv[ok, , drop = FALSE], seuils[[r]], tr$arbre[ok]))
    }
    for (j in setdiff(unique(cd$jeu), "entrainement")) {
      z <- cd[cd$jeu == j, ]; P <- predire_test(z)
      for (r in names(seuils))
        res_test[[length(res_test) + 1]] <<- data.frame(features = modele, modele_B = nom, test = j, seuil = r,
                                                        avec_ic(z$label_pur, P, seuils[[r]], z$arbre))
      pred_test[[length(pred_test) + 1]] <<- data.frame(features = modele, modele_B = nom,
                                                        z[, c("site", "id", "date", "espece", "jeu", "label_pur")], P)
    }
  }
  seuils_B <- list()

  # Ridge seul (niveau A, comme au pilote) : ses scores d'entraînement sont déjà hors pli
  noter("A_ridge_seul", P_A(tr), rep(TRUE, nrow(tr)), P_A, c(D = 0.5, F = 0.5))

  # Niveau B : M0 ... M4
  mods <- list()
  for (nom in names(formules)) {
    t0 <- Sys.time()
    m <- tryCatch(ajuster_B2(formules[[nom]], tr), error = function(e) { message(nom, " : ", conditionMessage(e)); NULL })
    if (is.null(m)) next
    mods[[nom]] <- m
    res_eff[[length(res_eff) + 1]] <- rbind(cbind(features = modele, resume_effets(m$D, nom, "D_contre_reste")),
                                            cbind(features = modele, resume_effets(m$F, nom, "F_contre_L")))
    # validation croisée par blocs du niveau B (sur l'entraînement)
    P_cv <- matrix(NA_real_, nrow(tr), 3, dimnames = list(NULL, c("L", "D", "F")))
    for (k in sort(unique(tr$pli_spatial))) {
      a <- tr$pli_spatial == k
      mk <- tryCatch(ajuster_B2(formules[[nom]], tr[!a, ]), error = function(e) NULL)
      if (!is.null(mk)) P_cv[a, ] <- proba_B2(mk, tr[a, ])
    }
    noter(nom, P_cv, complete.cases(P_cv), function(z) proba_B2(m, z), prev)
    message(modele, " | ", nom, " : ", round(difftime(Sys.time(), t0, units = "secs")), " s")
  }
  saveRDS(list(fits_A = ca$fits_A, vars = ca$vars, modeles_B = mods, prev = prev, seuils = seuils_B,
               pli_test = pli_test), file.path(dir_res, paste0("modeles_", modele, ".rds")))

  # Espèce jamais vue : M2 avec ou sans l'espèce, sur ses arbres du test spatial
  ts <- cd[cd$jeu == "test_spatial", ]
  freq <- tapply(as.character(tr$arbre), as.character(tr$espece), function(a) length(unique(a)))
  for (e in names(freq)[freq >= min_couronnes_espece & names(freq) != "inconnue"]) {
    z <- ts[as.character(ts$espece) %in% e, ]
    if (nrow(z) < 20 || !any(z$label_pur %in% "D")) next
    m_avec <- mods[["M2_espece"]]
    m_sans <- tryCatch(ajuster_B2(formules[["M2_espece"]], droplevels(tr[tr$espece != e, ])), error = function(e) NULL)
    if (is.null(m_avec) || is.null(m_sans)) next
    for (v in c("vue", "jamais_vue")) {
      P <- proba_B2(if (v == "vue") m_avec else m_sans, z)
      for (r in c("frequence", "regle_cv")) {
        met <- metriques(z$label_pur, P, seuils_B[["M2_espece"]][[r]])
        res_esp[[length(res_esp) + 1]] <- data.frame(features = modele, espece = e, couronnes_entrainement = freq[[e]],
                                                     espece_a_l_entrainement = v, seuil = r, t(met))
      }
    }
  }

  # Inter-site
  for (z in ca$intersite) {
    for (r in c("frequence", "regle_cv"))
      res_is[[length(res_is) + 1]] <- data.frame(features = modele, appris_sur = z$appris_sur[1], applique_a = z$site[1],
                                                 seuil = r, t(metriques(z$label_pur, P_A(z), seuils_B[["A_ridge_seul"]][[r]])))
  }
}

# ── 4. Tableaux de résultats ─────────────────────────────────────────────────

en_large <- function(df, id) {         # une colonne par mesure
  w <- reshape(df[, c(id, "mesure", "v")], idvar = id, timevar = "mesure", direction = "wide")
  names(w) <- sub("^v\\.", "", names(w)); rownames(w) <- NULL; w
}
cv   <- bind_rows(res_cv);   write.csv(cv,   file.path(dir_res, "metriques_cv.csv"),   row.names = FALSE)
test <- bind_rows(res_test); write.csv(test, file.path(dir_res, "metriques_test.csv"), row.names = FALSE)
write.csv(bind_rows(res_eff), file.path(dir_res, "effets.csv"), row.names = FALSE)
if (length(res_esp)) write.csv(bind_rows(res_esp), file.path(dir_res, "espece_non_vue.csv"), row.names = FALSE)
if (length(res_is))  write.csv(bind_rows(res_is),  file.path(dir_res, "intersite.csv"), row.names = FALSE)
if (length(pred_test)) write.csv(bind_rows(pred_test), file.path(dir_res, "predictions_test.csv"), row.names = FALSE)

# Résumé à l'écran : les mesures principales
principales <- c("DvR_pr_auc", "DvR_f1_D", "DvR_precision_D", "DvR_rappel_D", "LDF_exact_equil", "LDF_f1_macro")
cat("\n=== Validation croisée par blocs (entraînement) : pour choisir ===\n")
print(en_large(cv %>% filter(mesure %in% principales) %>% mutate(v = round(valeur, 3)), c("features", "modele_B", "seuil")))
cat("\n=== Tests (valeur [IC 95 %]) ===\n")
print(en_large(test %>% filter(mesure %in% principales) %>% arrange(test, features, modele_B, seuil) %>%
                 mutate(v = sprintf("%.3f [%.2f-%.2f]", valeur, ic_bas, ic_haut)), c("test", "features", "modele_B", "seuil")))
cat("\n=== Effets (niveau B) ===\n")
print(bind_rows(res_eff) %>% mutate(across(c(AIC, variance, icc_latent), ~ round(.x, 3))) %>% as.data.frame())
cat("\nTableaux complets dans", dir_res, "\n")
