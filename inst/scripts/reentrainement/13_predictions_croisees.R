###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 13 : prédictions croisées sur tous les arbres
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio, quand l'extraction (07b) est finie :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("13_predictions_croisees.R")
#   Durée : environ 30 à 45 min (DINOv3 seul).
#
#   But : une prédiction pour CHAQUE couronne x date des deux sites (toutes
#   les années, labels purs, transitions et même les couples non retenus pour
#   l'apprentissage), faite par un modèle qui n'a jamais vu l'arbre. C'est ce
#   qu'il faut pour comparer les dynamiques agrégées (14_dynamiques_agregees.R)
#   aux labels sur toute la communauté.
#
#   Méthode : validation croisée sur les 5 plis spatiaux (damier de 100 m) :
#     - niveau A (ridge, mêmes réglages que 08c) : pour chaque pli k, appris
#       sur les 4 autres plis (toutes années), appliqué au pli k -> scores
#       hors pli de tous les points, moyennés par couronne x date ;
#     - niveau B (effet espèce, M2) : pour chaque pli k, appris sur les scores
#       hors pli des 4 autres plis, appliqué au pli k ; seuils maximisant le F1
#       sur ces 4 plis.
#   Découpage : L / D / F / D-L (le meilleur du rapport). L'effet individu
#   n'est pas utilisé : chaque arbre est prédit comme un arbre jamais vu.
#
#   Sorties : D:/IA_train/modele_13/
#     predictions_croisees.csv  une ligne par couronne x date
#     scores_A_croises.rds      scores du niveau A (repris si rien n'a changé)
#     metriques_croisees.csv    rappel, précision, F1 par label (labels connus)
#
###############################################################################

library(dplyr)
library(arrow)
library(glmnet)
library(lme4)

ici <- if (file.exists("07_parametres.R")) "." else NA
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")   # base, dir_feat

# ── 0. Réglages (identiques à 08c) ───────────────────────────────────────────

dir_res        <- file.path(base, "modele_13")
modele         <- "dinov3_vits16"
labels_DL      <- c("D-L", "L-D")
min_valid_frac <- 1
min_points     <- 3
max_points     <- 5
ratio_L        <- 3
graine         <- 1
dir.create(dir_res, showWarnings = FALSE, recursive = TRUE)

# ── 1. Tous les couples couronne x date ──────────────────────────────────────

couples <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                    stringsAsFactors = FALSE) %>%
  mutate(ok = PPuncertainty %in% 0 & desynchr %in% 0,
         label = case_when(!is.na(label_pur)            ~ label_pur,
                           ok & PPfoliar %in% labels_DL ~ "DL",
                           TRUE                         ~ NA_character_),   # NA : prédit, jamais appris
         date = as.character(as.Date(date)), arbre = paste(site, id, sep = "_"),
         espece = ifelse(is.na(espece) | espece == "", "inconnue", espece))
cat("Couples :", nrow(couples), "dont", sum(!is.na(couples$label)), "avec un label L, D, F ou D-L\n")

# Étages du découpage L / D / F / D-L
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
ajuster_A <- function(X, y, groupe) {
  g <- unique(groupe); fid <- sample(rep_len(1:5, length(g)))[match(groupe, g)]
  cv.glmnet(X, y, family = "binomial", alpha = 0, standardize = TRUE, weights = poids_equilibres(y),
            foldid = fid, type.measure = "deviance", nlambda = 30)
}
ajuster_B <- function(d) {
  f <- if (length(unique(d$site)) > 1) y ~ s + site + (1 | espece) else y ~ s + (1 | espece)
  ctl <- glmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
  m <- tryCatch(glmer(f, binomial, data = d, control = ctl), error = function(e) NULL)
  if (is.null(m)) m <- tryCatch(glmer(f, binomial, data = d, control = ctl, nAGQ = 0), error = function(e) NULL)
  if (is.null(m)) { message("   effet espèce impossible à ajuster : modèle sans effet aléatoire")
                    m <- glm(if (length(unique(d$site)) > 1) y ~ s + site else y ~ s, binomial, data = d) }
  m
}
predire_B <- function(m, nd) {
  if (inherits(m, "glmerMod")) predict(m, nd, type = "response", allow.new.levels = TRUE)
  else predict(m, nd, type = "response")
}
meilleur_seuil <- function(y, p) {        # seuil qui maximise le F1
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

# ── 3. Niveau A : scores hors pli de tous les points ─────────────────────────

fichiers <- list.files(file.path(dir_feat, unique(couples$site), modele, "crowns"), "\\.parquet$", full.names = TRUE)
cache <- file.path(dir_res, "scores_A_croises.rds")
ca <- if (file.exists(cache)) readRDS(cache) else NULL

if (is.null(ca) || !identical(ca$fichiers, sort(basename(fichiers)))) {
  t0 <- Sys.time(); set.seed(graine)
  d <- bind_rows(lapply(fichiers, function(x) {
    t <- as.data.frame(read_parquet(x))
    vars <- grep("^f\\d+$", names(t), value = TRUE)
    t$id <- as.character(t$id); t$date <- as.character(t$date); t$site <- as.character(t$site)
    t <- t[t$valid_frac >= min_valid_frac, c("site", "id", "date", vars)]
    t %>% inner_join(select(couples, site, id, date, label, bloc, pli_spatial), by = c("site", "id", "date")) %>%
      group_by(site, id, date) %>% filter(n() >= min_points) %>% slice_sample(n = max_points) %>% ungroup()
  }))
  vars <- grep("^f\\d+$", names(d), value = TRUE)
  X <- as.matrix(d[, vars]); d <- as.data.frame(d[, setdiff(names(d), vars)])
  cat(length(fichiers), "mosaïques,", nrow(d), "points,", n_distinct(paste(d$site, d$id, d$date)), "couronnes x dates\n")
  sc <- matrix(NA_real_, nrow(d), length(taches), dimnames = list(NULL, names(taches)))
  for (k in sort(unique(d$pli_spatial))) {
    ap <- which(d$pli_spatial == k); tr <- which(d$pli_spatial != k & !is.na(d$label))
    for (e in names(taches)) {
      lignes <- sous_ech(tr[taches[[e]]$garde(d$label[tr])], d$label)
      fit <- ajuster_A(X[lignes, , drop = FALSE], factor(taches[[e]]$y(d$label[lignes])), d$bloc[lignes])
      sc[ap, e] <- as.numeric(predict(fit, X[ap, , drop = FALSE], s = "lambda.1se", type = "link"))
    }
    message("pli ", k, " fait (", round(difftime(Sys.time(), t0, units = "mins")), " min)")
  }
  rm(X); gc()
  cd <- cbind(d[, c("site", "id", "date")], sc) %>% group_by(site, id, date) %>%
    summarise(across(all_of(names(taches)), mean), n_points = n(), .groups = "drop")
  ca <- list(fichiers = sort(basename(fichiers)), cd = cd)
  saveRDS(ca, cache)
}
cd <- ca$cd %>% inner_join(select(couples, site, id, date, arbre, espece, label, PPfoliar, pli_spatial, annee),
                           by = c("site", "id", "date")) %>% as.data.frame()

# ── 4. Niveau B (effet espèce) et décision, pli par pli ──────────────────────

pred <- list()
for (k in sort(unique(cd$pli_spatial))) {
  tr <- cd[cd$pli_spatial != k & !is.na(cd$label), ]; ap <- cd[cd$pli_spatial == k, ]
  pc_tr <- matrix(NA_real_, nrow(tr), 3, dimnames = list(NULL, names(taches)))
  pc_ap <- matrix(NA_real_, nrow(ap), 3, dimnames = list(NULL, names(taches)))
  for (e in names(taches)) {
    g <- taches[[e]]$garde(tr$label)
    z <- tr[g, ]; z$y <- as.integer(taches[[e]]$y(z$label)); z$s <- z[[e]]
    m <- ajuster_B(z)
    pc_tr[, e] <- predire_B(m, transform(tr, s = tr[[e]]))
    pc_ap[, e] <- predire_B(m, transform(ap, s = ap[[e]]))
  }
  s <- c(D = meilleur_seuil(tr$label == "D", pc_tr[, "D"]))
  g <- tr$label != "D";                s[["F"]] <- meilleur_seuil(tr$label[g] == "F", pc_tr[g, "F"])
  g <- tr$label %in% c("L", "DL");     s[["T"]] <- meilleur_seuil(tr$label[g] == "DL", pc_tr[g, "T"])
  nD <- 1 - pc_ap[, "D"]; nF <- 1 - pc_ap[, "F"]
  pred[[length(pred) + 1]] <- data.frame(
    features = modele, version = "LDF_DL", modele_B = "M2_espece",
    ap[, c("site", "id", "date", "espece", "annee", "pli_spatial", "PPfoliar")], label5 = ap$label,
    L = round(nD * nF * (1 - pc_ap[, "T"]), 4), D = round(pc_ap[, "D"], 4), F = round(nD * pc_ap[, "F"], 4),
    DL = round(nD * nF * pc_ap[, "T"], 4), DF = 0, predit = decider(pc_ap, s))
  message("pli ", k, " : niveau B fait (seuils D ", round(s[["D"]], 3), ", F ", round(s[["F"]], 3),
          ", D-L ", round(s[["T"]], 3), ")")
}
pred <- bind_rows(pred)
write.csv(pred, file.path(dir_res, "predictions_croisees.csv"), row.names = FALSE)

# ── 5. Contrôle : rappel, précision, F1 par label ────────────────────────────

ok <- !is.na(pred$label5)
met <- bind_rows(lapply(split(pred[ok, ], pred$site[ok]), function(z) bind_rows(lapply(c("L", "D", "F", "DL"), function(k) {
  rec <- mean(z$predit[z$label5 == k] == k); pre <- mean(z$label5[z$predit == k] == k)
  data.frame(site = z$site[1], label = k, n = sum(z$label5 == k), rappel = rec, precision = pre,
             f1 = 2 * rec * pre / (rec + pre))
}))))
write.csv(met, file.path(dir_res, "metriques_croisees.csv"), row.names = FALSE)
print(met %>% mutate(across(where(is.numeric), ~ round(.x, 3))))
cat("Fait :", nrow(pred), "couronnes x dates prédites. Lancer ensuite 14_dynamiques_agregees.R\n")
