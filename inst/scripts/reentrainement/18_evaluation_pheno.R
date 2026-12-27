###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 18 : fiabilité des prédictions jugée sur les résultats de
#              Pheno_diversity (Mbalmayo), pour une ou plusieurs approches
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("18_evaluation_pheno.R")
#
#   Pour chaque approche (une colonne de classes prédites L / D / F / DL), on
#   refait les résultats phares de Pheno_diversity deux fois, sur exactement
#   les mêmes couronnes x dates : avec les labels de référence (Full.rds) et
#   avec les prédictions. Trois questions :
#     (i)   tempéraments foliaires : chaque espèce (au moins 5 arbres)
#           reçoit-elle le même tempérament (règle classify_phenology) ?
#     (ii)  patrons saisonniers : % de couronnes D et F par date, à l'échelle
#           de la communauté et de chaque tempérament (r, EAM, rapport) ;
#           part des arbres avec au moins un D ou un F dans l'année ;
#     (iii) fréquence des événements : temps de cycle de F et de D par
#           autocorrélation (fonction Autocor du script 1), classes
#           biannuel (< 200 j), annuel (200-399 j), supra-annuel (>= 400 j),
#           comparées à l'échelle de l'arbre, de l'espèce et du tempérament.
#
#   Entrée : un CSV de prédictions avec les colonnes site, id, date et une
#   colonne par approche (par défaut modele_13/predictions_croisees.csv,
#   colonne predit).
#   Sorties : D:/IA_train/modele_18/
#     courbes_mesures.csv, arbres_avec_evenement.csv, temperaments.csv,
#     temperaments_accord.csv, cycles_arbres.csv, cycles_temperaments.csv,
#     cycles_especes.csv, cycles_accord.csv
#
###############################################################################

suppressPackageStartupMessages({ library(data.table) })

# ── 0. Réglages (modifiables avant source()) ─────────────────────────────────

if (!exists("base"))       base       <- "D:/IA_train"
if (!exists("dir_pheno"))  dir_pheno  <- "C:/R_projects/Pheno_diversty/2026_pp"
if (!exists("f_pred"))     f_pred     <- file.path(base, "modele_13", "predictions_croisees.csv")
if (!exists("approches"))  approches  <- c(Regression = "predit")   # nom affiché = colonne du CSV
if (!exists("dir_out18"))  dir_out18  <- file.path(base, "modele_18")
annees       <- 2023:2025     # années complètes, comme Pheno_diversity
n_min_arbres <- 5
dir.create(dir_out18, recursive = TRUE, showWarnings = FALSE)

# ── 1. Données ───────────────────────────────────────────────────────────────

Full <- as.data.table(readRDS(file.path(dir_pheno, "Full.rds")))
cl <- as.data.table(readRDS(file.path(dir_pheno, "species_classification.rds")))
ref <- Full[site == "Mbalmayo", .(id = as.character(id), date = as.Date(date), espece = species,
                                   Genus_Spec, label_ref = PPfoliar)]
ref <- merge(ref, cl[, .(Genus_Spec = species, temperament = Pheno_sp)], by = "Genus_Spec", all.x = TRUE)
ref[is.na(temperament), temperament := "non classée"]
noms_temp <- c(Decidue = "Décidu", Sempervirent = "Sempervirent", unclear = "Incertain",
               `Semi-decidue` = "Semi-décidu", `non classée` = "Non classée")
ref[, temperament := noms_temp[temperament]]

P <- fread(f_pred, colClasses = c(id = "character"))
P <- P[site == "Mbalmayo"]; P[, date := as.Date(date)]
manq <- setdiff(approches, names(P)); if (length(manq)) stop("Colonnes absentes : ", paste(manq, collapse = ", "))
P <- P[, c("id", "date", approches), with = FALSE]
for (a in approches) set(P, j = a, value = fifelse(P[[a]] == "DL", "D-L", fifelse(P[[a]] == "DF", "D-F", P[[a]])))
d <- merge(ref, P, by = c("id", "date"))
d[, annee := as.integer(format(date, "%Y"))]
cat(sprintf("Couronnes x dates comparées : %d (%d arbres, %d dates)\n", nrow(d), uniqueN(d$id), uniqueN(d$date)))

# ── 2. Outils ────────────────────────────────────────────────────────────────

cor_ok <- function(a, b, m = "pearson") if (length(a) > 2 && sd(a) > 0 && sd(b) > 0) cor(a, b, method = m) else NA_real_
mesures_courbe <- function(ref, pred) list(r = cor_ok(ref, pred), EAM = mean(abs(pred - ref)),
                                           rapport = if (mean(ref) > 0) mean(pred) / mean(ref) else NA_real_)

classer_temp <- function(x, col, seuil = 0.7) {          # classify_phenology de Pheno_diversity
  a <- x[annee %in% annees, .(cl = { l <- get(col)
                                     if (!any(grepl("D", l))) "SEMP" else if (!any(l %in% "D")) "SemiCAD" else "CAD" }),
         by = .(Genus_Spec, id)]
  a[, .(n = .N, CAD = mean(cl == "CAD"), SemiCAD = mean(cl == "SemiCAD"), SEMP = mean(cl == "SEMP")), by = Genus_Spec][
    , temp := fcase(CAD > seuil & SemiCAD < 1 - seuil, "Décidu", SemiCAD > seuil & SEMP < 1 - seuil, "Semi-décidu",
                    SEMP > seuil & CAD < 1 - seuil, "Sempervirent", default = "Incertain")][]
}

cycle_len <- function(dates, x, lagmax = 730) {          # temps de cycle (Autocor, script 1 de Pheno_diversity)
  o <- order(dates); dates <- as.Date(dates[o]); x <- as.numeric(x[o])
  ok <- !duplicated(dates); dates <- dates[ok]; x <- x[ok]
  if (length(x) < 4 || sum(x, na.rm = TRUE) == 0) return(NA_real_)
  dd <- seq(min(dates), max(dates), by = "day")
  y <- approx(as.numeric(dates), x, xout = as.numeric(dd))$y
  a <- acf(y, lag.max = lagmax, plot = FALSE, na.action = na.pass)
  A <- data.table(Lag = as.vector(a$lag), r = as.vector(a$acf))
  sig <- qnorm(0.975) / sqrt(sum(!is.na(y)))
  A[, S := abs(r) > sig]
  if (!any(!A$S, na.rm = TRUE)) return(NA_real_)
  fns <- A[S == FALSE, min(Lag)]
  ls <- A[Lag > fns & S == TRUE & r > 0]
  if (nrow(ls) == 0) return(NA_real_)
  lsl <- if (any(diff(ls$Lag) > 1)) ls$Lag[which(diff(ls$Lag) > 1)[1]] else max(ls$Lag)
  cand <- A[Lag > fns & Lag <= lsl & S == TRUE & r > 0]
  if (nrow(cand) == 0) return(NA_real_)
  as.numeric(cand$Lag[which.max(cand$r)])
}
cls <- function(x) fcase(is.na(x), NA_character_, x < 200, "biannuel", x <= 399, "annuel", default = "supra-annuel")

# ── 3. Calculs par approche ──────────────────────────────────────────────────

courbes_all <- ev_all <- temp_all <- tacc_all <- cyc_all <- ctemp_all <- cesp_all <- cacc_all <- list()
tref <- classer_temp(d, "label_ref")
cyc_ref <- d[, .(F_ref = cycle_len(date, label_ref == "F"), D_ref = cycle_len(date, label_ref == "D")),
             by = .(id, espece, temperament)]

for (nom in names(approches)) {
  col <- approches[[nom]]; cat("\n==", nom, "(", col, ") ==\n")
  # (ii) patrons saisonniers
  cb <- rbind(d[, .(echelle = "Communauté", ref_D = 100 * mean(label_ref == "D"), pred_D = 100 * mean(get(col) == "D"),
                    ref_F = 100 * mean(label_ref == "F"), pred_F = 100 * mean(get(col) == "F")), by = date],
              d[temperament %in% c("Décidu", "Sempervirent", "Incertain"),
                .(ref_D = 100 * mean(label_ref == "D"), pred_D = 100 * mean(get(col) == "D"),
                  ref_F = 100 * mean(label_ref == "F"), pred_F = 100 * mean(get(col) == "F")), by = .(echelle = temperament, date)])
  m <- rbind(cb[, c(phase = "D", mesures_courbe(ref_D, pred_D)), by = echelle], cb[, c(phase = "F", mesures_courbe(ref_F, pred_F)), by = echelle])
  courbes_all[[nom]] <- m[, approche := nom]
  ev_all[[nom]] <- d[annee %in% annees, .(D_ref = any(label_ref %in% "D"), D_pred = any(get(col) == "D"),
                                          F_ref = any(label_ref %in% "F"), F_pred = any(get(col) == "F")), by = .(annee, id)][
    , .(arbres = .N, D_ref = 100 * mean(D_ref), D_pred = 100 * mean(D_pred), F_ref = 100 * mean(F_ref), F_pred = 100 * mean(F_pred)), by = annee][
    , approche := nom]
  # (i) tempéraments
  tp <- merge(tref[, .(Genus_Spec, n, temp_ref = temp)], classer_temp(d, col)[, .(Genus_Spec, temp_pred = temp)], by = "Genus_Spec")[n >= n_min_arbres]
  temp_all[[nom]] <- tp[, approche := nom]
  tacc_all[[nom]] <- tp[, .(especes = .N, meme_temperament = sum(temp_ref == temp_pred)), by = temp_ref][, approche := nom]
  # (iii) temps de cycle
  cp <- d[, .(F_pred = cycle_len(date, get(col) == "F"), D_pred = cycle_len(date, get(col) == "D")), by = id]
  cy <- merge(cyc_ref, cp, by = "id")
  cy[, `:=`(cF_ref = cls(F_ref), cF_pred = cls(F_pred), cD_ref = cls(D_ref), cD_pred = cls(D_pred))]
  cyc_all[[nom]] <- copy(cy)[, approche := nom]
  ctemp_all[[nom]] <- cy[temperament %in% c("Décidu", "Sempervirent", "Incertain"),
    .(arbres = .N, n_F_ref = sum(!is.na(F_ref)), n_F_pred = sum(!is.na(F_pred)),
      F_med_ref = median(F_ref, na.rm = TRUE), F_med_pred = median(F_pred, na.rm = TRUE),
      pct_biannuel_ref = 100 * mean(cF_ref == "biannuel", na.rm = TRUE), pct_biannuel_pred = 100 * mean(cF_pred == "biannuel", na.rm = TRUE),
      pct_annuel_ref = 100 * mean(cF_ref == "annuel", na.rm = TRUE), pct_annuel_pred = 100 * mean(cF_pred == "annuel", na.rm = TRUE),
      n_D_ref = sum(!is.na(D_ref)), n_D_pred = sum(!is.na(D_pred)),
      D_med_ref = median(D_ref, na.rm = TRUE), D_med_pred = median(D_pred, na.rm = TRUE)), by = temperament][, approche := nom]
  sp <- cy[, .(temperament = temperament[1], arbres = .N, nref = sum(!is.na(F_ref)), npred = sum(!is.na(F_pred)),
               F_ref = median(F_ref, na.rm = TRUE), F_pred = median(F_pred, na.rm = TRUE)), by = espece][nref >= 3 & npred >= 3]
  sp[, `:=`(c_ref = cls(F_ref), c_pred = cls(F_pred))]
  cesp_all[[nom]] <- sp[, approche := nom]
  bF <- cy[!is.na(F_ref) & !is.na(F_pred)]; bD <- cy[!is.na(D_ref) & !is.na(D_pred)]
  cacc_all[[nom]] <- data.table(approche = nom,
    arbres_F_les_deux = nrow(bF), meme_classe_F_arbre = 100 * mean(bF$cF_ref == bF$cF_pred),
    rho_F_arbre = cor_ok(bF$F_ref, bF$F_pred, "spearman"),
    arbres_F_ref_seul = cy[!is.na(F_ref) & is.na(F_pred), .N], arbres_F_pred_seul = cy[is.na(F_ref) & !is.na(F_pred), .N],
    arbres_D_les_deux = nrow(bD), meme_classe_D_arbre = 100 * mean(bD$cD_ref == bD$cD_pred),
    ecart_med_D_jours = median(abs(bD$D_ref - bD$D_pred)),
    especes_F = nrow(sp), meme_classe_F_espece = sum(sp$c_ref == sp$c_pred))
  print(m[order(phase, echelle)]); print(tacc_all[[nom]]); print(cacc_all[[nom]])
}

ecrire <- function(x, f) fwrite(rbindlist(x, fill = TRUE), file.path(dir_out18, f))
ecrire(courbes_all, "courbes_mesures.csv"); ecrire(ev_all, "arbres_avec_evenement.csv")
ecrire(temp_all, "temperaments.csv"); ecrire(tacc_all, "temperaments_accord.csv")
ecrire(cyc_all, "cycles_arbres.csv"); ecrire(ctemp_all, "cycles_temperaments.csv")
ecrire(cesp_all, "cycles_especes.csv"); ecrire(cacc_all, "cycles_accord.csv")
cat("\nFait. Résultats dans", dir_out18, "\n")
