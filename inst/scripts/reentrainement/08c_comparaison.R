###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 8c : comparaison des découpages en classes et des effets
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("08c_comparaison.R")
#   Durée : environ 1 h 30 avec DINOv3 seul (niveau A ~45 min, mis en cache).
#
#   Quatre découpages en classes (« versions ») :
#     D_nonD      D contre le reste (L + F), labels purs
#     LDF         L / D / F, labels purs
#     LDF_DL      L / D / F / D-L (transition défeuillaison-refeuillaison)
#     LDF_DL_DF   L / D / F / D-L / D-F (refeuillaison avec flush)
#   Prédiction en étages, comme 08 :
#     1. D contre le reste
#     2. F contre le reste, parmi les non-D
#     3. transition (D-L ou D-F) contre L, parmi L et transitions
#     4. D-F contre D-L, parmi les transitions
#   Chaque version n'a que les étages dont elle a besoin.
#
#   Cinq modèles d'effets (niveau B), pour chaque étage :
#     M0  score seul               M1  + site
#     M2  + espèce                 M3  + espèce + individu
#     M4  + espèce avec sa propre pente sur le score + individu
#   Seuils : chacun maximise le F1 de sa classe sur les prédictions hors pli
#   de l'entraînement (validation croisée par blocs). Le test n'y sert jamais.
#
#   Mesures sur chaque jeu de test, deux fois :
#     - « purs »   : couronnes x dates à label L, D ou F seulement ;
#     - « toutes » : purs + D-L + D-F, ce que verra une carte. Une version
#                    qui ne connaît pas une classe se trompe forcément dessus.
#   Pour chaque label : rappel, précision, F1 (NA si la version ne prédit
#   pas ce label). Le F1 du D est comparable entre toutes les versions.
#
#   Sorties : D:/IA_train/modele_08c/
#     metriques_cv.csv, metriques_test.csv (IC 95 % par bootstrap des arbres),
#     confusions.csv, effets.csv, predictions_test.csv (tous les modèles d'effets)
#     fig_versions_toutes.png   F1 par label et par version (M2), test « toutes »
#     fig_versions_purs.png     idem, labels purs seulement
#     fig_effets.png            F1 par label et par modèle d'effets, pour chaque version
#     fig_D_precision_rappel.png précision, rappel et F1 des D par version
#
###############################################################################

library(arrow)
library(dplyr)
library(glmnet)
library(lme4)
if (!requireNamespace("ggplot2", quietly = TRUE)) stop("Installer ggplot2 : install.packages(\"ggplot2\")", call. = FALSE)
library(ggplot2)

ici <- c(tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) NULL),
         tryCatch(dirname(rstudioapi::getSourceEditorContext()$path), error = function(e) NULL),
         getwd(), "C:/R_projects/canobsIA_trainData")
ici <- ici[nzchar(ici) & file.exists(file.path(ici, "07_parametres.R"))][1]
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")   # base, dir_feat, modeles

# ── 0. Réglages ──────────────────────────────────────────────────────────────

dir_res        <- file.path(base, "modele_08c")
modeles_feat   <- "dinov3_vits16"        # le meilleur de 08
labels_DL      <- c("D-L", "L-D")        # valeurs de PPfoliar : transition D-L
labels_DF      <- c("D-F", "F-D")        # valeurs de PPfoliar : transition D-F
modeles_B      <- c("M0_score", "M1_site", "M2_espece", "M3_espece_individu", "M4_pente_espece")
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

labels5 <- c("L", "D", "F", "DL", "DF")
purs    <- c("L", "D", "F")
TR      <- c("DL", "DF")

# ── 1. Labels et découpage, identique à 08 ───────────────────────────────────

couples <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                    stringsAsFactors = FALSE) %>%
  mutate(ok = PPuncertainty %in% 0 & desynchr %in% 0,
         label5 = case_when(!is.na(label_pur)                ~ label_pur,
                            ok & PPfoliar %in% labels_DL     ~ "DL",
                            ok & PPfoliar %in% labels_DF     ~ "DF",
                            TRUE                             ~ NA_character_)) %>%
  filter(!is.na(label5)) %>%
  mutate(date = as.character(as.Date(date)), arbre = paste(site, id, sep = "_"),
         espece = ifelse(is.na(espece) | espece == "", "inconnue", espece))

pur <- couples$label5 %in% purs
avant <- couples$annee != annee_test & pur
glob <- c(D = mean(couples$label5[avant] == "D"), F = mean(couples$label5[avant] == "F"))
ecart <- sapply(sort(unique(couples$pli_spatial)), function(k) {
  sel <- avant & couples$pli_spatial == k
  sum(abs(c(mean(couples$label5[sel] == "D"), mean(couples$label5[sel] == "F")) - glob) / glob)
})
pli_test <- sort(unique(couples$pli_spatial))[which.min(ecart)]
couples <- couples %>% mutate(jeu = case_when(
  pli_spatial == pli_test & annee == annee_test ~ "test_spatiotemporel",
  pli_spatial == pli_test                       ~ "test_spatial",
  annee == annee_test                           ~ "test_temporel",
  TRUE                                          ~ "entrainement"))
cat("Pli de test spatial :", pli_test, "(doit être le même que dans 08)\n")
print(table(couples$jeu, factor(couples$label5, labels5)))

# ── 2. Versions, étages et tâches du niveau A ────────────────────────────────

# Une tâche du niveau A = (lignes d'apprentissage, classe positive)
taches <- list(
  pur_D   = list(garde = function(l) l %in% purs,                   y = function(l) l == "D"),
  pur_F   = list(garde = function(l) l %in% c("L", "F"),            y = function(l) l == "F"),
  dl_D    = list(garde = function(l) l %in% c(purs, "DL"),          y = function(l) l == "D"),
  dl_F    = list(garde = function(l) l %in% c("L", "F", "DL"),      y = function(l) l == "F"),
  dl_T    = list(garde = function(l) l %in% c("L", "DL"),           y = function(l) l == "DL"),
  tout_D  = list(garde = function(l) rep(TRUE, length(l)),          y = function(l) l == "D"),
  tout_F  = list(garde = function(l) l != "D",                      y = function(l) l == "F"),
  tout_T  = list(garde = function(l) l %in% c("L", TR),             y = function(l) l %in% TR),
  tout_DF = list(garde = function(l) l %in% TR,                     y = function(l) l == "DF"))

# Une version = ses lignes, ses classes prédites, et la tâche de chaque étage
versions <- list(
  D_nonD    = list(lignes = purs,               classes = "D",               etages = c(D = "pur_D")),
  LDF       = list(lignes = purs,               classes = purs,              etages = c(D = "pur_D", F = "pur_F")),
  LDF_DL    = list(lignes = c(purs, "DL"),      classes = c(purs, "DL"),     etages = c(D = "dl_D", F = "dl_F", T = "dl_T")),
  LDF_DL_DF = list(lignes = labels5,            classes = labels5,           etages = c(D = "tout_D", F = "tout_F", T = "tout_T", DF = "tout_DF")))

# ── 3. Outils ────────────────────────────────────────────────────────────────

poids_equilibres <- function(y) { w <- 1 / table(y)[as.character(y)]; as.numeric(w / mean(w)) }

lire_features <- function(fichiers) {
  set.seed(graine)
  bind_rows(lapply(fichiers, function(x) {
    t <- as.data.frame(read_parquet(x))
    vars <- grep("^f\\d+$", names(t), value = TRUE)
    t$id <- as.character(t$id); t$date <- as.character(t$date); t$site <- as.character(t$site)
    t <- t[t$valid_frac >= min_valid_frac, c("site", "id", "date", vars)]
    t %>% inner_join(select(couples, site, id, date, arbre, label5, espece, bloc, pli_spatial, annee, jeu),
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

scores_A <- function(X, d, tr, ap) {
  out <- matrix(NA_real_, length(ap), length(taches), dimnames = list(NULL, names(taches)))
  for (k in names(taches)) {
    lignes <- tr[taches[[k]]$garde(d$label5[tr])]
    lignes <- sous_ech(lignes, d$label5)
    y <- factor(taches[[k]]$y(d$label5[lignes]))
    if (nlevels(y) < 2) next
    out[, k] <- lien(ajuster_A(X[lignes, , drop = FALSE], y, d$bloc[lignes]), X[ap, , drop = FALSE])
  }
  out
}

# Niveau B
formules <- list(
  M0_score            = y ~ s,
  M1_site             = y ~ s + site,
  M2_espece           = y ~ s + site + (1 | espece),
  M3_espece_individu  = y ~ s + site + (1 | espece) + (1 | arbre),
  M4_pente_espece     = y ~ s + site + (1 + s | espece) + (1 | arbre))[modeles_B]

ajuster_B <- function(f, d) {
  if (length(unique(d$site)) < 2) f <- update(f, . ~ . - site)
  if (!grepl("|", paste(deparse(f), collapse = ""), fixed = TRUE)) return(glm(f, binomial, data = d))
  ctl <- glmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
  m <- tryCatch(glmer(f, binomial, data = d, control = ctl), error = function(e) NULL)
  if (is.null(m)) m <- tryCatch(glmer(f, binomial, data = d, control = ctl, nAGQ = 0), error = function(e) NULL)
  if (is.null(m)) {            # étage trop petit ou trop facile : sans effet aléatoire, signalé
    message("   effets aléatoires impossibles à ajuster sur cet étage : modèle sans effet aléatoire")
    fixes <- grep("|", attr(terms(f), "term.labels"), fixed = TRUE, invert = TRUE, value = TRUE)
    m <- glm(reformulate(fixes, response = "y"), binomial, data = d)
  }
  m
}
predire_B <- function(m, nd) {
  if (inherits(m, "glmerMod")) predict(m, nd, type = "response", allow.new.levels = TRUE)
  else predict(m, nd, type = "response")
}

ajuster_version <- function(v, f, d) {
  lapply(versions[[v]]$etages, function(k) {
    g <- taches[[k]]$garde(d$label5)
    z <- d[g, ]; z$y <- as.integer(taches[[k]]$y(z$label5)); z$s <- z[[k]]
    ajuster_B(f, z)
  })
}
# Probabilités conditionnelles des étages : colonnes D, F, T, DF (0 si l'étage n'existe pas)
proba_cond <- function(v, m, nd) {
  pc <- matrix(0, nrow(nd), 4, dimnames = list(NULL, c("D", "F", "T", "DF")))
  for (e in names(m)) pc[, e] <- predire_B(m[[e]], transform(nd, s = nd[[versions[[v]]$etages[[e]]]]))
  pc
}
proba5 <- function(pc) {
  nD <- 1 - pc[, "D"]; nF <- 1 - pc[, "F"]
  cbind(L = nD * nF * (1 - pc[, "T"]), D = pc[, "D"], F = nD * pc[, "F"],
        DL = nD * nF * pc[, "T"] * (1 - pc[, "DF"]), DF = nD * nF * pc[, "T"] * pc[, "DF"])
}

decider <- function(v, pc, s) {
  et <- names(versions[[v]]$etages)
  reste <- if (v == "D_nonD") "nonD" else "L"
  out <- rep(reste, nrow(pc))
  if ("T" %in% et) { t <- pc[, "T"] > s[["T"]]
                     out[t] <- if ("DF" %in% et) ifelse(pc[t, "DF"] > s[["DF"]], "DF", "DL") else "DL" }
  if ("F" %in% et) out[pc[, "F"] > s[["F"]]] <- "F"
  out[pc[, "D"] > s[["D"]]] <- "D"
  out
}

# Seuils : F-bêta maximal de chaque étage, sur ses propres lignes
regler_seuils <- function(v, obs, pc) {
  meilleur <- function(y, p) {
    if (!any(y) || all(y)) return(0.5)
    cand <- unique(quantile(p, seq(0.01, 0.999, by = 0.0025), names = FALSE)); b2 <- beta_seuil^2
    f <- sapply(cand, function(t) { pr <- p > t; tp <- sum(pr & y)
                                    (1 + b2) * tp / max((1 + b2) * tp + b2 * (sum(y) - tp) + (sum(pr) - tp), 1) })
    cand[which.max(f)]
  }
  et <- names(versions[[v]]$etages)
  s <- c(D = meilleur(obs == "D", pc[, "D"]), F = 2, T = 2, DF = 2)
  if ("F" %in% et) { g <- obs != "D"; s[["F"]] <- meilleur(obs[g] == "F", pc[g, "F"]) }
  if ("T" %in% et) { g <- obs %in% c("L", TR); s[["T"]] <- meilleur(obs[g] %in% TR, pc[g, "T"]) }
  if ("DF" %in% et) { g <- obs %in% TR; s[["DF"]] <- meilleur(obs[g] == "DF", pc[g, "DF"]) }
  s
}

auc_pr <- function(y, p) { if (!any(y)) return(NA); o <- order(-p); y <- y[o]; mean((cumsum(y) / seq_along(y))[y]) }

metriques <- function(v, obs, pred, pD) {
  cl <- versions[[v]]$classes
  m <- c(n = length(obs)); f1 <- c()
  for (k in labels5) {
    m[paste0("n_", k)] <- sum(obs == k)
    if (k %in% cl && any(obs == k)) {
      rec <- mean(pred[obs == k] == k)
      pre <- if (any(pred == k)) mean(obs[pred == k] == k) else 0
      f <- if (rec + pre == 0) 0 else 2 * rec * pre / (rec + pre)
    } else rec <- pre <- f <- NA
    m[paste0("rappel_", k)] <- rec; m[paste0("precision_", k)] <- pre; m[paste0("f1_", k)] <- f
    f1[k] <- f
  }
  c(m, f1_moyen = mean(f1, na.rm = TRUE), DvR_pr_auc = auc_pr(obs == "D", pD))
}

avec_ic <- function(v, obs, pred, pD, arbre) {
  est <- metriques(v, obs, pred, pD)
  a <- unique(arbre); idx <- split(seq_along(arbre), arbre)
  b <- replicate(n_boot, { t <- unlist(idx[sample(a, replace = TRUE)], use.names = FALSE)
                           metriques(v, obs[t], pred[t], pD[t]) })
  data.frame(mesure = names(est), valeur = as.numeric(est),
             ic_bas = apply(b, 1, quantile, 0.025, na.rm = TRUE), ic_haut = apply(b, 1, quantile, 0.975, na.rm = TRUE))
}

resume_effets <- function(m, nom, etage) {
  vc <- if (inherits(m, "glmerMod")) as.data.frame(VarCorr(m)) else NULL
  b <- data.frame(modele_B = nom, etage = etage, AIC = AIC(m), n = nobs(m),
                  singulier = inherits(m, "glmerMod") && isSingular(m))
  if (is.null(vc) || !nrow(vc)) return(cbind(b, effet = NA, variance = NA, icc_latent = NA))
  vc <- vc[is.na(vc$var2), ]
  cbind(b, effet = paste(vc$grp, vc$var1), variance = vc$vcov, icc_latent = vc$vcov / (sum(vc$vcov) + pi^2 / 3))
}

# ── 4. Calcul ────────────────────────────────────────────────────────────────

res_cv <- list(); res_test <- list(); res_conf <- list(); res_eff <- list(); pred_test <- list()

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
    sc <- matrix(NA_real_, nrow(d), length(taches), dimnames = list(NULL, names(taches)))
    for (k in sort(unique(d$pli_spatial[tr]))) {
      ap <- tr[d$pli_spatial[tr] == k]
      sc[ap, ] <- scores_A(X, d, setdiff(tr, ap), ap)
      message(modele, " : pli ", k, " fait (", round(difftime(Sys.time(), t0, units = "mins")), " min)")
    }
    sc[te, ] <- scores_A(X, d, tr, te)
    cd <- data.frame(d[, c("site", "id", "arbre", "date", "label5", "espece", "pli_spatial", "annee", "jeu")], sc) %>%
      group_by(site, id, arbre, date, label5, espece, pli_spatial, annee, jeu) %>%
      summarise(across(all_of(names(taches)), mean), n_points = n(), .groups = "drop") %>% as.data.frame()
    ca <- list(fichiers = sort(basename(fichiers)), cd = cd, secondes = as.numeric(difftime(Sys.time(), t0, units = "secs")))
    saveRDS(ca, cache)
    rm(X, d); gc()
    message(modele, " : niveau A en ", round(ca$secondes / 60), " min")
  } else message(modele, " : niveau A repris de ", basename(cache))

  cd <- ca$cd
  cd$site <- factor(cd$site); cd$espece <- factor(cd$espece); cd$arbre <- factor(cd$arbre)

  for (v in names(versions)) for (nom in names(formules)) {
    t0 <- Sys.time()
    tr_v <- cd[cd$jeu == "entrainement" & cd$label5 %in% versions[[v]]$lignes, ]
    m <- tryCatch(ajuster_version(v, formules[[nom]], tr_v), error = function(e) { message(v, " | ", nom, " : ", conditionMessage(e)); NULL })
    if (is.null(m)) next
    for (e in names(m)) res_eff[[length(res_eff) + 1]] <- cbind(features = modele, version = v,
                                                                resume_effets(m[[e]], nom, e))
    # validation croisée par blocs du niveau B -> seuils
    pc_cv <- matrix(NA_real_, nrow(tr_v), 4, dimnames = list(NULL, c("D", "F", "T", "DF")))
    for (k in sort(unique(tr_v$pli_spatial))) {
      a <- tr_v$pli_spatial == k
      mk <- tryCatch(ajuster_version(v, formules[[nom]], droplevels(tr_v[!a, ])), error = function(e) NULL)
      if (!is.null(mk)) pc_cv[a, ] <- proba_cond(v, mk, tr_v[a, ])
    }
    ok <- complete.cases(pc_cv)
    s <- regler_seuils(v, tr_v$label5[ok], pc_cv[ok, , drop = FALSE])
    pred_cv <- decider(v, pc_cv[ok, , drop = FALSE], s)
    res_cv[[length(res_cv) + 1]] <- data.frame(features = modele, version = v, modele_B = nom,
                                               seuil_D = s[["D"]], seuil_F = s[["F"]], seuil_T = s[["T"]], seuil_DF = s[["DF"]],
                                               avec_ic(v, tr_v$label5[ok], pred_cv, pc_cv[ok, "D"], tr_v$arbre[ok]))
    # tests
    for (j in setdiff(unique(cd$jeu), "entrainement")) {
      z <- cd[cd$jeu == j, ]; pc <- proba_cond(v, m, z); pred <- decider(v, pc, s)
      for (lignes in c("purs", "toutes")) {
        g <- if (lignes == "purs") z$label5 %in% purs else rep(TRUE, nrow(z))
        res_test[[length(res_test) + 1]] <- data.frame(features = modele, version = v, modele_B = nom, test = j, lignes = lignes,
                                                       avec_ic(v, z$label5[g], pred[g], pc[g, "D"], z$arbre[g]))
      }
      niv <- c(labels5, "nonD")
      res_conf[[length(res_conf) + 1]] <- data.frame(features = modele, version = v, modele_B = nom, test = j,
        as.data.frame(table(observe = factor(z$label5, labels5), predit = factor(pred, niv))))
      # prédictions de tous les modèles d'effets (figure par espèce : 12_figure_especes.R)
      pred_test[[length(pred_test) + 1]] <- data.frame(features = modele, version = v, modele_B = nom,
                                                         z[, c("site", "id", "date", "espece", "jeu", "label5")],
                                                         round(proba5(pc), 4), predit = pred)
    }
    message(modele, " | ", v, " | ", nom, " : ", round(difftime(Sys.time(), t0, units = "secs")), " s")
  }
}

# ── 5. Tableaux ──────────────────────────────────────────────────────────────

cv   <- bind_rows(res_cv);   write.csv(cv,   file.path(dir_res, "metriques_cv.csv"),   row.names = FALSE)
test <- bind_rows(res_test); write.csv(test, file.path(dir_res, "metriques_test.csv"), row.names = FALSE)
write.csv(bind_rows(res_conf), file.path(dir_res, "confusions.csv"), row.names = FALSE)
write.csv(bind_rows(res_eff),  file.path(dir_res, "effets.csv"),     row.names = FALSE)
write.csv(bind_rows(pred_test), file.path(dir_res, "predictions_test.csv"), row.names = FALSE)

en_large <- function(df, id) {
  w <- reshape(df[, c(id, "mesure", "v")], idvar = id, timevar = "mesure", direction = "wide")
  names(w) <- sub("^v\\.", "", names(w)); rownames(w) <- NULL; w
}
f1s <- c(paste0("f1_", labels5), "precision_D", "rappel_D", "DvR_pr_auc")
options(width = 200)
cat("\n=== Validation croisée (entraînement) : F1 par label ===\n")
print(en_large(cv %>% filter(mesure %in% f1s) %>% mutate(v = round(valeur, 3)), c("version", "modele_B")))
for (lg in c("toutes", "purs")) {
  cat("\n=== Tests, lignes", lg, ": F1 par label ===\n")
  print(en_large(test %>% filter(lignes == lg, mesure %in% f1s) %>% arrange(test, version, modele_B) %>%
                   mutate(v = round(valeur, 3)), c("test", "version", "modele_B")))
}

# ── 6. Figures ───────────────────────────────────────────────────────────────

okabe <- c("#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#000000")
noms_tests <- c(test_spatial = "Arbres jamais vus", test_temporel = "Année 2025 (arbres vus)",
                test_spatiotemporel = "Arbres jamais vus, en 2025")
noms_labels <- c(L = "L", D = "D", F = "F", DL = "D-L", DF = "D-F")
prep <- function(df) {
  df %>% filter(mesure %in% paste0("f1_", labels5), !is.na(valeur)) %>%
    mutate(label = factor(noms_labels[sub("^f1_", "", mesure)], noms_labels),
           test = factor(noms_tests[test], noms_tests),
           version = factor(version, names(versions)), modele_B = factor(modele_B, names(formules)))
}
theme_fig <- theme_minimal(base_size = 13) +
  theme(panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(),
        legend.position = "bottom", strip.text = element_text(face = "bold"))

fig_versions <- function(lg, fichier) {
  z <- prep(test %>% filter(lignes == lg, modele_B == "M2_espece"))
  p <- ggplot(z, aes(label, valeur, fill = version)) +
    geom_col(position = position_dodge(0.85, preserve = "single"), width = 0.8) +
    geom_errorbar(aes(ymin = ic_bas, ymax = ic_haut), position = position_dodge(0.85, preserve = "single"), width = 0.25, linewidth = 0.4) +
    facet_wrap(~ test, nrow = 1) + scale_fill_manual(values = okabe, name = "Découpage") +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
    labs(x = "Label observé", y = "F1 (barre : IC 95 %)",
         title = paste0("F1 par label selon le découpage en classes (effet espèce, M2) — ",
                        if (lg == "toutes") "toutes les couronnes, transitions comprises" else "labels purs seulement")) +
    theme_fig
  ggsave(file.path(dir_res, fichier), p, width = 13, height = 5.5, dpi = 200, bg = "white")
}
fig_versions("toutes", "fig_versions_toutes.png")
fig_versions("purs", "fig_versions_purs.png")

z <- prep(test %>% filter(lignes == "toutes"))
p <- ggplot(z, aes(label, valeur, fill = modele_B)) +
  geom_col(position = position_dodge(0.85, preserve = "single"), width = 0.8) +
  geom_errorbar(aes(ymin = ic_bas, ymax = ic_haut), position = position_dodge(0.85, preserve = "single"), width = 0.25, linewidth = 0.3) +
  facet_grid(version ~ test) + scale_fill_manual(values = okabe, name = "Effets") +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  labs(x = "Label observé", y = "F1 (barre : IC 95 %)",
       title = "F1 par label selon les effets (site, espèce, individu), pour chaque découpage — toutes les couronnes") +
  theme_fig
ggsave(file.path(dir_res, "fig_effets.png"), p, width = 14, height = 12, dpi = 200, bg = "white")

z <- test %>% filter(lignes == "toutes", modele_B == "M2_espece", mesure %in% c("precision_D", "rappel_D", "f1_D")) %>%
  mutate(mesure = factor(c(precision_D = "Précision", rappel_D = "Rappel", f1_D = "F1")[mesure], c("Précision", "Rappel", "F1")),
         test = factor(noms_tests[test], noms_tests), version = factor(version, names(versions)))
p <- ggplot(z, aes(version, valeur, fill = mesure)) +
  geom_col(position = position_dodge(0.85, preserve = "single"), width = 0.8) +
  geom_errorbar(aes(ymin = ic_bas, ymax = ic_haut), position = position_dodge(0.85, preserve = "single"), width = 0.25, linewidth = 0.4) +
  facet_wrap(~ test, nrow = 1) + scale_fill_manual(values = okabe[c(2, 1, 3)], name = NULL) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  labs(x = "Découpage en classes", y = "Valeur (barre : IC 95 %)",
       title = "Détection des D selon le découpage (effet espèce, M2) — toutes les couronnes") +
  theme_fig + theme(axis.text.x = element_text(angle = 20, hjust = 1))
ggsave(file.path(dir_res, "fig_D_precision_rappel.png"), p, width = 13, height = 5.5, dpi = 200, bg = "white")

cat("\nTableaux et figures dans", dir_res, "\n")
