###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 6 : compilation features x labels, entraînement et validation
#
#   Auteur : PPierre22
#
#   Entrées :
#     - les features extraites par cia_extract(), rangées ainsi :
#         <dir_feat>/<site>/<modèle>/crowns/<mosaïque>.parquet
#       (une ligne par point x mosaïque : point_id, id, date, R, G, B, valid_frac,
#        f000 ... f383)
#     - couples_couronne_date.csv (étape 3) : labels et plis par couronne x date.
#   Sorties : (dans dir_res)
#     - base_<modèle>.parquet  : la base compilée (point x date, labels, plis, features)
#     - metriques.csv          : scores par modèle de features, tâche, validation, pli
#     - resume_metriques.csv   : moyenne des plis
#     - predictions_<...>.csv  : prédictions hors pli (une ligne par couronne x date)
#
#   Le principe :
#     - unité d'apprentissage : le point (pixel de 0,7-0,8 m) ; le label est celui
#       de sa couronne à cette date ;
#     - unité d'évaluation : la couronne x date (moyenne des probabilités de ses
#       points), comme on l'utilisera ensuite, et aussi le point ;
#     - modèle : régression logistique L2 (glmnet, alpha = 0), variables
#       standardisées, poids équilibrés entre classes, pénalité choisie par
#       validation croisée interne groupée par bloc spatial ;
#     - deux tâches : D contre le reste (L + F), et L / D / F (3 classes) ;
#     - validations : spatiale (5 plis du damier), temporelle (une année par pli),
#       spatio-temporelle (bloc x année) et inter-site. Celles qui ne sont pas
#       possibles avec les données présentes sont sautées (ex. le pilote n'a
#       qu'une date par site : pas de validation temporelle).
#     - référence : le même modèle sur la seule couleur (R, G, B), pour vérifier
#       que les features apportent quelque chose.
#
###############################################################################

library(arrow)
library(dplyr)
library(glmnet)
library(pROC)

# ── 0. Chemins et réglages à adapter ─────────────────────────────────────────

dir_feat <- "D:/IA_train/features"               # <site>/<modèle>/crowns/*.parquet
file_couples <- "D:/IA_train/couples_couronne_date.csv"
dir_res  <- "D:/IA_train/modele"

modeles <- c("dinov2_vits14", "dinov2_vits14_reg4", "dinov3_vits16", "dinov3_vitl16_plantnet")
min_valid_frac <- 1        # cellule entièrement dans la mosaïque
min_points     <- 3        # couronne x date retenue si au moins 3 points valides
graine         <- 1

if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])
dir.create(dir_res, showWarnings = FALSE, recursive = TRUE)
set.seed(graine)

# ── 1. Compilation : features x labels x plis ────────────────────────────────

couples <- read.csv(file_couples, colClasses = c(id = "character"))
couples$date <- as.character(as.Date(couples$date))

lire_features <- function(modele) {
  f <- list.files(dir_feat, pattern = "\\.parquet$", recursive = TRUE, full.names = TRUE)
  f <- f[basename(dirname(dirname(f))) == modele]
  if (!length(f)) stop("Aucune feature pour ", modele, " sous ", dir_feat, call. = FALSE)
  d <- bind_rows(lapply(f, function(x) {
    t <- read_parquet(x)
    t$site <- as.character(t$site)
    t$id <- as.character(t$id)
    t$date <- as.character(t$date)
    t
  }))
  d
}

compiler <- function(modele) {
  d <- lire_features(modele)
  n0 <- nrow(d)
  d <- d %>%
    select(-any_of(c("tx_sp_lvl", "pli_spatial"))) %>%          # repris de la table des couples
    inner_join(select(couples, site, id, date, espece, label_raw, PPfoliar, label_pur,
                      bloc, pli_spatial, annee, pli_temporel),
               by = c("site", "id", "date"))
  # Contrôles de cohérence
  ctrl <- data.frame(modele = modele, lignes_features = n0, lignes_avec_label = nrow(d),
                     points = n_distinct(d$point_id), couronnes = n_distinct(paste(d$site, d$id)),
                     dates = n_distinct(paste(d$site, d$date)),
                     doublons = sum(duplicated(paste(d$site, d$point_id, d$date))),
                     na_features = sum(is.na(as.matrix(d[, grep("^f\\d+$", names(d))]))))
  print(ctrl)
  stopifnot(ctrl$doublons == 0, ctrl$na_features == 0)
  # Filtre qualité : cellules complètes, couronne x date avec assez de points
  d <- d %>% filter(valid_frac >= min_valid_frac) %>%
    group_by(site, id, date) %>% filter(n() >= min_points) %>% ungroup()
  write_parquet(d, file.path(dir_res, paste0("base_", modele, ".parquet")))
  d
}

# ── 2. Outils : ajustement et scores ─────────────────────────────────────────

poids_equilibres <- function(y) { w <- 1 / table(y)[as.character(y)]; as.numeric(w / mean(w)) }

ajuster <- function(X, y, groupe, famille) {
  # validation croisée interne groupée par bloc spatial (5 plis), pour choisir lambda
  g <- unique(groupe); fid <- sample(rep_len(1:5, length(g)))[match(groupe, g)]
  cv.glmnet(X, y, family = famille, alpha = 0, standardize = TRUE, weights = poids_equilibres(y),
            foldid = fid, type.measure = "deviance", nlambda = 30)
}

predire <- function(fit, X, famille) {
  p <- predict(fit, X, s = "lambda.1se", type = "response")
  if (famille == "binomial") as.numeric(p) else p[, , 1]
}

scores <- function(obs, prob, famille) {
  if (famille == "binomial") {
    pred <- ifelse(prob >= 0.5, "D", "nonD")
    tp <- sum(pred == "D" & obs == "D"); fp <- sum(pred == "D" & obs != "D"); fn <- sum(pred != "D" & obs == "D")
    rec <- c(D = tp / sum(obs == "D"), nonD = sum(pred == "nonD" & obs == "nonD") / sum(obs == "nonD"))
    data.frame(n = length(obs), n_D = sum(obs == "D"),
               auc = if (length(unique(obs)) == 2) as.numeric(auc(roc(obs, prob, levels = c("nonD", "D"), direction = "<", quiet = TRUE))) else NA,
               rappel_D = rec[["D"]], precision_D = tp / max(tp + fp, 1),
               f1_D = 2 * tp / max(2 * tp + fp + fn, 1), exactitude_equilibree = mean(rec))
  } else {
    pred <- colnames(prob)[max.col(prob)]
    rec <- sapply(c("L", "D", "F"), function(k) if (any(obs == k)) mean(pred[obs == k] == k) else NA)
    data.frame(n = length(obs), n_D = sum(obs == "D"),
               rappel_L = rec[["L"]], rappel_D = rec[["D"]], rappel_F = rec[["F"]],
               exactitude_equilibree = mean(rec, na.rm = TRUE))
  }
}

# ── 3. Validation : une fonction pour tous les découpages ────────────────────
# test : vecteur logique (lignes de test) ; exclu : lignes retirées de l'entraînement
# (ex. pour le spatio-temporel : mêmes blocs aux autres années).

evaluer <- function(d, vars, tache, test, exclu = rep(FALSE, nrow(d))) {
  famille <- if (tache == "D_vs_reste") "binomial" else "multinomial"
  y <- if (tache == "D_vs_reste") factor(ifelse(d$label_pur == "D", "D", "nonD"), levels = c("nonD", "D"))
       else factor(d$label_pur, levels = c("L", "D", "F"))
  tr <- !test & !exclu
  X <- as.matrix(d[, vars])
  fit <- ajuster(X[tr, , drop = FALSE], y[tr], d$bloc[tr], famille)
  p <- predire(fit, X[test, , drop = FALSE], famille)
  # point
  s_pt <- scores(as.character(y[test]), p, famille)
  # couronne x date : moyenne des probabilités des points
  cle <- paste(d$site, d$id, d$date)[test]
  if (famille == "binomial") {
    pc <- tapply(p, cle, mean); oc <- tapply(as.character(y[test]), cle, `[`, 1)
  } else {
    pc <- apply(p, 2, function(v) tapply(v, cle, mean)); oc <- tapply(as.character(y[test]), cle, `[`, 1)
    oc <- oc[rownames(pc)]
  }
  s_cr <- scores(as.character(oc), pc, famille)
  list(scores = bind_rows(cbind(unite = "point", s_pt), cbind(unite = "couronne_date", s_cr)),
       pred = data.frame(cle = names(oc), obs = as.character(oc),
                         if (famille == "binomial") data.frame(p_D = as.numeric(pc)) else as.data.frame(pc)))
}

decoupages <- function(d) {
  out <- list()
  for (k in sort(unique(d$pli_spatial))) out[[paste0("spatial_", k)]] <- list(test = d$pli_spatial == k)
  annees <- sort(unique(na.omit(d$pli_temporel)))
  if (length(unique(d$annee)) > 1) {
    for (a in annees) out[[paste0("temporel_", a)]] <- list(test = d$annee == a)
    for (a in annees) for (k in sort(unique(d$pli_spatial)))
      out[[paste0("spatiotemporel_", a, "_", k)]] <-
        list(test = d$annee == a & d$pli_spatial == k, exclu = d$annee == a | d$pli_spatial == k)
  }
  if (length(unique(d$site)) > 1)
    for (s in unique(d$site)) out[[paste0("intersite_test_", s)]] <- list(test = d$site == s)
  out
}

# ── 4. Boucle : modèles de features x tâches x validations ───────────────────

resultats <- list(); predictions <- list()
for (modele in modeles) {
  if (!any(grepl(paste0("/", modele, "/"), list.files(dir_feat, "\\.parquet$", recursive = TRUE, full.names = TRUE),
                 fixed = TRUE))) {
    message(modele, " : pas encore de features, modèle sauté"); next
  }
  d <- compiler(modele) %>% filter(!is.na(label_pur))
  jeux <- list(features = grep("^f\\d+$", names(d), value = TRUE))
  if (modele == modeles[1]) jeux$couleur_RGB <- c("R", "G", "B")   # référence, une seule fois
  for (jeu in names(jeux)) {
    nom <- if (jeu == "features") modele else "couleur_RGB"
    for (tache in c("D_vs_reste", "L_D_F")) {
      for (v in names(dec <- decoupages(d))) {
        t0 <- Sys.time()
        r <- evaluer(d, jeux[[jeu]], tache, dec[[v]]$test,
                     if (is.null(dec[[v]]$exclu)) rep(FALSE, nrow(d)) else dec[[v]]$exclu & !dec[[v]]$test)
        resultats[[length(resultats) + 1]] <- cbind(features = nom, tache = tache,
                                                    validation = sub("_[^_]+$", "", v), pli = v, r$scores)
        predictions[[paste(nom, tache, v)]] <- cbind(features = nom, tache = tache, pli = v, r$pred)
        message(nom, " | ", tache, " | ", v, " : ", round(difftime(Sys.time(), t0, units = "secs")), " s")
      }
    }
  }
}

metriques <- bind_rows(resultats)
write.csv(metriques, file.path(dir_res, "metriques.csv"), row.names = FALSE)

resume <- metriques %>%
  group_by(features, tache, validation, unite) %>%
  summarise(across(c(auc, rappel_D, precision_D, f1_D, rappel_L, rappel_F, exactitude_equilibree),
                   ~ round(mean(.x, na.rm = TRUE), 3)), plis = n(), .groups = "drop") %>%
  arrange(tache, validation, unite, desc(exactitude_equilibree))
write.csv(resume, file.path(dir_res, "resume_metriques.csv"), row.names = FALSE)

pred <- bind_rows(predictions)
for (tache in unique(pred$tache))
  write.csv(pred[pred$tache == tache, ], file.path(dir_res, paste0("predictions_", tache, ".csv")), row.names = FALSE)

print(as.data.frame(resume))
