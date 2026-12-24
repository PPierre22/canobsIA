###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 8b : essai d'une classe « transition » D-L
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio (08_entrainement.R n'est pas nécessaire avant) :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("08b_transition.R")
#   Durée : environ 15 min par modèle de features (DINOv3 seul par défaut).
#
#   Question : garder les labels mixtes D-L (couronne en cours de
#   défeuillaison ou de refeuillaison) comme une 4e classe améliore-t-il la
#   prédiction de L, D et F ?
#
#   Deux versions, apprises sur les mêmes couronnes, testées sur les mêmes :
#     - « 3_classes » : comme 08. Appris sur les labels purs L, D, F seulement.
#     - « 4_classes » : appris aussi sur les D-L, en trois étages :
#           D contre le reste (L, D-L, F)
#           F contre le reste, parmi les non-D (L, D-L)
#           D-L contre L, parmi les L et D-L
#       P(D), P(F) = (1 - P(D)) x P(F | non-D),
#       P(D-L) = (1 - P(D)) x (1 - P(F | non-D)) x P(D-L | L ou D-L), P(L) = le reste.
#   Chaque étage : ridge sur les features (niveau A, comme 08), puis
#   M2 = score + site + effet aléatoire espèce (niveau B, le meilleur de 08).
#   Seuils : chacun maximise le F1 de sa classe sur les prédictions hors pli
#   de l'entraînement (validation croisée par blocs). Le test n'y sert jamais.
#
#   Les autres mélanges (D-F, L-F...) restent écartés, comme dans 08.
#
#   Mesures, sur chaque jeu de test, deux fois :
#     - « purs »       : seulement les couronnes x dates à label pur (L, D, F).
#                        Les chiffres comparables à 08. Une prédiction D-L sur
#                        un label pur compte comme une erreur.
#     - « avec_DL »    : purs + D-L. Ce que verra le modèle en carte, puisque
#                        les couronnes en transition existent. La version
#                        3 classes se trompe forcément sur les D-L.
#     Par classe : rappel, précision, F1. Puis F1 moyen sur L, D, F, et sur
#     les 4 classes ; D contre le reste : F1 et aire précision-rappel.
#
#   Sorties : D:/IA_train/modele_08b_transition/
#     metriques_cv.csv, metriques_test.csv (avec IC 95 %), confusions.csv,
#     predictions_test.csv, scores_A_<modèle>.rds (cache)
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

dir_res        <- file.path(base, "modele_08b_transition")
modeles_feat   <- "dinov3_vits16"        # le meilleur de 08 ; c(modeles) pour les 3
labels_DL      <- c("D-L", "L-D")        # valeurs de PPfoliar retenues comme transition
annee_test     <- 2025
min_valid_frac <- 1
min_points     <- 3
max_points     <- 5
ratio_L        <- 3
n_boot         <- 200
graine         <- 1
beta_seuil     <- 1                      # 1 = F1
if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])
dir.create(dir_res, showWarnings = FALSE, recursive = TRUE)

classes4 <- c("L", "DL", "D", "F")

# ── 1. Labels (purs + D-L) et découpage, identique à 08 ─────────────────────

couples <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                    stringsAsFactors = FALSE) %>%
  mutate(label4 = case_when(!is.na(label_pur) ~ label_pur,
                            PPfoliar %in% labels_DL & PPuncertainty == 0 & desynchr == 0 ~ "DL",
                            TRUE ~ NA_character_)) %>%
  filter(!is.na(label4)) %>%
  mutate(date = as.character(as.Date(date)), arbre = paste(site, id, sep = "_"),
         espece = ifelse(is.na(espece) | espece == "", "inconnue", espece))

# même pli de test que 08 : calculé sur les seuls labels purs
pur <- !is.na(couples$label_pur)
avant <- couples$annee != annee_test & pur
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
cat("Pli de test spatial :", pli_test, "(doit être le même que dans 08)\n")
print(table(couples$jeu, couples$label4))

# ── 2. Outils ────────────────────────────────────────────────────────────────

poids_equilibres <- function(y) { w <- 1 / table(y)[as.character(y)]; as.numeric(w / mean(w)) }

lire_features <- function(fichiers) {
  set.seed(graine)
  bind_rows(lapply(fichiers, function(x) {
    t <- as.data.frame(read_parquet(x))
    vars <- grep("^f\\d+$", names(t), value = TRUE)
    t$id <- as.character(t$id); t$date <- as.character(t$date); t$site <- as.character(t$site)
    t <- t[t$valid_frac >= min_valid_frac, c("site", "id", "date", vars)]
    t %>% inner_join(select(couples, site, id, date, arbre, label4, espece, bloc, pli_spatial, annee, jeu),
                     by = c("site", "id", "date")) %>%
      group_by(site, id, date) %>% filter(n() >= min_points) %>% slice_sample(n = max_points) %>% ungroup()
  }))
}

sous_ech <- function(lignes, lab) {   # tous les points non L, au plus ratio_L fois plus de L
  l <- lignes[lab[lignes] == "L"]; autres <- lignes[lab[lignes] != "L"]
  sort(c(autres, if (length(l) > ratio_L * length(autres)) sample(l, ratio_L * length(autres)) else l))
}

ajuster_A <- function(X, y, groupe) {
  g <- unique(groupe); fid <- sample(rep_len(1:5, length(g)))[match(groupe, g)]
  cv.glmnet(X, y, family = "binomial", alpha = 0, standardize = TRUE, weights = poids_equilibres(y),
            foldid = fid, type.measure = "deviance", nlambda = 30)
}
lien <- function(fit, X) as.numeric(predict(fit, X, s = "lambda.1se", type = "link"))

# Les étages de chaque version : quelles lignes, quelle classe positive
#   lab : label4 des lignes ; renvoie un vecteur logique (lignes gardées) et y
etages <- list(
  "3_classes" = list(
    sD = function(lab) list(garde = lab != "DL",                 y = lab == "D"),
    sF = function(lab) list(garde = lab %in% c("L", "F"),        y = lab == "F")),
  "4_classes" = list(
    sD = function(lab) list(garde = rep(TRUE, length(lab)),      y = lab == "D"),
    sF = function(lab) list(garde = lab != "D",                  y = lab == "F"),
    sT = function(lab) list(garde = lab %in% c("L", "DL"),       y = lab == "DL")))
noms_scores <- c("3_sD", "3_sF", "4_sD", "4_sF", "4_sT")

# Tous les scores du niveau A, appris sur `tr`, calculés sur `ap`
scores_A <- function(X, d, tr, ap) {
  out <- matrix(NA_real_, length(ap), length(noms_scores), dimnames = list(NULL, noms_scores))
  for (v in names(etages)) for (tache in names(etages[[v]])) {
    e <- etages[[v]][[tache]](d$label4[tr])
    lignes <- tr[e$garde]
    lignes <- sous_ech(lignes, d$label4)
    y <- factor(etages[[v]][[tache]](d$label4[lignes])$y)
    fit <- ajuster_A(X[lignes, , drop = FALSE], y, d$bloc[lignes])
    out[, paste0(substr(v, 1, 1), "_", tache)] <- lien(fit, X[ap, , drop = FALSE])
  }
  out
}

# Niveau B : M2 = score + site + (1 | espèce), un modèle par étage
f_M2 <- y ~ s + site + (1 | espece)
ajuster_B <- function(d) {
  f <- if (length(unique(d$site)) < 2) update(f_M2, . ~ . - site) else f_M2
  glmer(f, binomial, data = d, control = glmerControl(optimizer = "bobyqa", calc.derivs = FALSE))
}
predire_B <- function(m, nd) predict(m, nd, type = "response", allow.new.levels = TRUE)

ajuster_version <- function(v, d) {
  lapply(setNames(names(etages[[v]]), names(etages[[v]])), function(tache) {
    e <- etages[[v]][[tache]](d$label4)
    z <- d[e$garde, ]; z$y <- as.integer(e$y[e$garde]); z$s <- z[[paste0(substr(v, 1, 1), "_", tache)]]
    ajuster_B(z)
  })
}
# Probabilités conditionnelles de chaque étage : colonnes D, Fc, Tc
proba_cond <- function(v, m, nd) {
  p <- sapply(names(m), function(tache) predire_B(m[[tache]], transform(nd, s = nd[[paste0(substr(v, 1, 1), "_", tache)]])))
  p <- matrix(p, nrow = nrow(nd))
  cbind(D = p[, 1], Fc = p[, 2], Tc = if (ncol(p) == 3) p[, 3] else 0)
}
proba4 <- function(pc) cbind(L = (1 - pc[, "D"]) * (1 - pc[, "Fc"]) * (1 - pc[, "Tc"]), DL = (1 - pc[, "D"]) * (1 - pc[, "Fc"]) * pc[, "Tc"],
                             D = pc[, "D"], F = (1 - pc[, "D"]) * pc[, "Fc"])

decider <- function(pc, s) ifelse(pc[, "D"] > s[["D"]], "D", ifelse(pc[, "Fc"] > s[["F"]], "F",
                                  ifelse(pc[, "Tc"] > s[["T"]], "DL", "L")))

regler_seuils <- function(obs, pc, v) {
  meilleur <- function(y, p) {
    cand <- unique(quantile(p, seq(0.5, 0.999, by = 0.0025), names = FALSE)); b2 <- beta_seuil^2
    f <- sapply(cand, function(t) { pr <- p > t; tp <- sum(pr & y)
                                    (1 + b2) * tp / max((1 + b2) * tp + b2 * (sum(y) - tp) + (sum(pr) - tp), 1) })
    cand[which.max(f)]
  }
  nonD <- obs != "D"; LT <- obs %in% c("L", "DL")
  c(D = meilleur(obs == "D", pc[, "D"]),
    F = meilleur(obs[nonD] == "F", pc[nonD, "Fc"]),
    T = if (v == "4_classes") meilleur(obs[LT] == "DL", pc[LT, "Tc"]) else 2)   # 2 : jamais D-L
}

auc_pr <- function(y, p) { if (!any(y)) return(NA); o <- order(-p); y <- y[o]; mean((cumsum(y) / seq_along(y))[y]) }

metriques <- function(obs, pred, pD) {
  m <- c(n = length(obs))
  f1 <- c()
  for (k in classes4) {
    rec <- if (any(obs == k)) mean(pred[obs == k] == k) else NA
    pre <- if (any(pred == k)) mean(obs[pred == k] == k) else if (any(obs == k)) 0 else NA
    f <- if (is.na(rec) || is.na(pre)) NA else if (rec + pre == 0) 0 else 2 * rec * pre / (rec + pre)
    m[paste0("n_", k)] <- sum(obs == k)
    m[paste0("rappel_", k)] <- rec; m[paste0("precision_", k)] <- pre; m[paste0("f1_", k)] <- f
    f1[k] <- f
  }
  yD <- obs == "D"; pr <- pred == "D"; tp <- sum(pr & yD)
  c(m, f1_moyen_LDF = mean(f1[c("L", "D", "F")], na.rm = TRUE), f1_moyen_4 = mean(f1, na.rm = TRUE),
    DvR_f1_D = 2 * tp / max(sum(pr) + sum(yD), 1), DvR_pr_auc = auc_pr(yD, pD))
}

avec_ic <- function(obs, pc, s, arbre) {
  pred <- decider(pc, s)
  est <- metriques(obs, pred, pc[, "D"])
  a <- unique(arbre); idx <- split(seq_along(arbre), arbre)
  b <- replicate(n_boot, { t <- unlist(idx[sample(a, replace = TRUE)], use.names = FALSE)
                           metriques(obs[t], pred[t], pc[t, "D"]) })
  data.frame(mesure = names(est), valeur = as.numeric(est),
             ic_bas = apply(b, 1, quantile, 0.025, na.rm = TRUE), ic_haut = apply(b, 1, quantile, 0.975, na.rm = TRUE))
}

# ── 3. Calcul ────────────────────────────────────────────────────────────────

res_cv <- list(); res_test <- list(); res_conf <- list(); pred_test <- list()

for (modele in modeles_feat) {
  fichiers <- list.files(file.path(dir_feat, unique(couples$site), modele, "crowns"), "\\.parquet$", full.names = TRUE)
  if (!length(fichiers)) { message(modele, " : pas de features, sauté"); next }
  cache <- file.path(dir_res, paste0("scores_A_", modele, ".rds"))
  ca <- if (file.exists(cache)) readRDS(cache) else NULL

  if (is.null(ca) || !identical(ca$fichiers, sort(basename(fichiers)))) {
    t0 <- Sys.time()
    d <- lire_features(fichiers)
    vars <- grep("^f\\d+$", names(d), value = TRUE)
    X <- as.matrix(d[, vars]); d <- as.data.frame(d[, setdiff(names(d), vars)])
    cat(modele, ":", length(fichiers), "mosaïques,", nrow(d), "points,",
        n_distinct(paste(d$arbre, d$date)), "couronnes x dates\n")
    set.seed(graine)
    tr <- which(d$jeu == "entrainement"); te <- which(d$jeu != "entrainement")
    sc <- matrix(NA_real_, nrow(d), length(noms_scores), dimnames = list(NULL, noms_scores))
    for (k in sort(unique(d$pli_spatial[tr]))) {
      ap <- tr[d$pli_spatial[tr] == k]
      sc[ap, ] <- scores_A(X, d, setdiff(tr, ap), ap)
      message(modele, " : pli ", k, " fait")
    }
    sc[te, ] <- scores_A(X, d, tr, te)
    cd <- data.frame(d[, c("site", "id", "arbre", "date", "label4", "espece", "pli_spatial", "annee", "jeu")], sc,
                     check.names = FALSE) %>%
      group_by(site, id, arbre, date, label4, espece, pli_spatial, annee, jeu) %>%
      summarise(across(all_of(noms_scores), mean), n_points = n(), .groups = "drop") %>% as.data.frame()
    ca <- list(fichiers = sort(basename(fichiers)), cd = cd, secondes = as.numeric(difftime(Sys.time(), t0, units = "secs")))
    saveRDS(ca, cache)
    rm(X, d); gc()
    message(modele, " : niveau A en ", round(ca$secondes / 60), " min")
  } else message(modele, " : niveau A repris de ", basename(cache))

  cd <- ca$cd
  cd$site <- factor(cd$site); cd$espece <- factor(cd$espece)
  tr <- cd[cd$jeu == "entrainement", ]

  for (v in names(etages)) {
    t0 <- Sys.time()
    # lignes d'apprentissage et de réglage des seuils de cette version
    tr_v <- if (v == "3_classes") tr[tr$label4 != "DL", ] else tr
    m <- ajuster_version(v, tr_v)
    # validation croisée par blocs du niveau B -> seuils
    pc_cv <- matrix(NA_real_, nrow(tr_v), 3, dimnames = list(NULL, c("D", "Fc", "Tc")))
    for (k in sort(unique(tr_v$pli_spatial))) {
      a <- tr_v$pli_spatial == k
      mk <- tryCatch(ajuster_version(v, tr_v[!a, ]), error = function(e) NULL)
      if (!is.null(mk)) pc_cv[a, ] <- proba_cond(v, mk, tr_v[a, ])
    }
    ok <- complete.cases(pc_cv)
    s <- regler_seuils(tr_v$label4[ok], pc_cv[ok, , drop = FALSE], v)
    res_cv[[length(res_cv) + 1]] <- data.frame(features = modele, version = v, seuil_D = s[["D"]], seuil_F = s[["F"]],
                                               seuil_DL = s[["T"]], avec_ic(tr_v$label4[ok], pc_cv[ok, , drop = FALSE], s, tr_v$arbre[ok]))
    # tests
    for (j in setdiff(unique(cd$jeu), "entrainement")) {
      z <- cd[cd$jeu == j, ]; pc <- proba_cond(v, m, z); pred <- decider(pc, s)
      for (lignes in c("purs", "avec_DL")) {
        g <- if (lignes == "purs") z$label4 != "DL" else rep(TRUE, nrow(z))
        res_test[[length(res_test) + 1]] <- data.frame(features = modele, version = v, test = j, lignes = lignes,
                                                       avec_ic(z$label4[g], pc[g, , drop = FALSE], s, z$arbre[g]))
      }
      tb <- as.data.frame(table(observe = factor(z$label4, classes4), predit = factor(pred, classes4)))
      res_conf[[length(res_conf) + 1]] <- data.frame(features = modele, version = v, test = j, tb)
      pred_test[[length(pred_test) + 1]] <- data.frame(features = modele, version = v,
                                                       z[, c("site", "id", "date", "espece", "jeu", "label4")],
                                                       round(proba4(pc), 4), predit = pred)
    }
    message(modele, " | ", v, " : ", round(difftime(Sys.time(), t0, units = "secs")), " s")
  }
}

# ── 4. Résultats ─────────────────────────────────────────────────────────────

cv <- bind_rows(res_cv);     write.csv(cv,   file.path(dir_res, "metriques_cv.csv"),   row.names = FALSE)
test <- bind_rows(res_test); write.csv(test, file.path(dir_res, "metriques_test.csv"), row.names = FALSE)
conf <- bind_rows(res_conf); write.csv(conf, file.path(dir_res, "confusions.csv"),     row.names = FALSE)
write.csv(bind_rows(pred_test), file.path(dir_res, "predictions_test.csv"), row.names = FALSE)

en_large <- function(df, id) {
  w <- reshape(df[, c(id, "mesure", "v")], idvar = id, timevar = "mesure", direction = "wide")
  names(w) <- sub("^v\\.", "", names(w)); rownames(w) <- NULL; w
}
principales <- c("f1_L", "f1_DL", "f1_D", "f1_F", "f1_moyen_LDF", "f1_moyen_4", "precision_D", "rappel_D", "DvR_pr_auc")
cat("\n=== Validation croisée (entraînement) ===\n")
print(en_large(cv %>% filter(mesure %in% principales) %>% mutate(v = round(valeur, 3)), c("features", "version")))
cat("\n=== Tests, F1 par classe ===\n")
print(en_large(test %>% filter(mesure %in% principales) %>% arrange(test, lignes, version) %>%
                 mutate(v = round(valeur, 3)), c("test", "lignes", "version")))
cat("\n=== Confusions, test spatial (lignes : observé, colonnes : prédit) ===\n")
for (v in unique(conf$version)) {
  cat("\n", v, "\n")
  z <- conf[conf$version == v & conf$test == "test_spatial", ]
  print(xtabs(Freq ~ observe + predit, z))
}
cat("\nTableaux complets dans", dir_res, "\n")
