###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 9 : illustrations des erreurs du modèle pour une espèce
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio (après 08_entrainement.R) :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("09_illustrations_espece.R")
#
#   Ce que fait le script :
#     1. Lit les prédictions de 08 (predictions_test.csv) pour une espèce,
#        un modèle de features et un modèle B (par défaut : Irvingia
#        grandifolia, DINOv3, effet espèce).
#     2. Fait un bilan arbre par arbre : nombre de dates D, D ratés
#        (P(D) < seuil_D), faux D (P(D) > seuil_D sur une date non D).
#        -> bilan_<espece>.csv
#     3. Pour chaque arbre retenu (ceux qui ont une erreur, plus quelques
#        arbres bien prédits pour comparer), une planche PNG : la couronne
#        découpée dans chaque mosaïque labellisée, avec la date, le label de
#        Ninon et, si la date est dans un jeu de test, la probabilité P(D).
#        Cadre rouge = D raté, cadre orange = faux D, cadre vert = D trouvé.
#        -> une image par arbre
#
#   Sorties : D:/IA_train/illustrations/<espece>/
#
#   Remarque : seules les couronnes des jeux de test ont une prédiction.
#   Les dates d'entraînement apparaissent sur les planches, sans P(D).
#
###############################################################################

# ── Réglages ─────────────────────────────────────────────────────────────────

espece_cible  <- "Irvingia grandifolia"
features_cib  <- "dinov3_vits16"
modele_B_cib  <- "M2_espece"
seuil_D       <- 0.5     # seuil pour repérer les erreurs sur les planches
n_temoins     <- 2       # arbres bien prédits ajoutés pour comparer
marge_m       <- 4       # marge autour de la couronne (m)
n_colonnes    <- 8       # vignettes par ligne sur une planche
arbres_force  <- NULL    # ex. c("Mbalmayo_2601", "Bouamir_1409") pour choisir soi-même

# ── Chemins (même fichier que 07 et 08) ──────────────────────────────────────

ici <- c(tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) NULL),
         tryCatch(dirname(rstudioapi::getSourceEditorContext()$path), error = function(e) NULL),
         getwd(), "C:/R_projects/canobsIA_trainData")
ici <- ici[nzchar(ici) & file.exists(file.path(ici, "07_parametres.R"))][1]
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")   # base, dir_mosa, chemin_mosaique

for (p in c("terra", "sf")) if (!requireNamespace(p, quietly = TRUE))
  stop("Installer le package ", p, " : install.packages(\"", p, "\")", call. = FALSE)
library(terra)
library(sf)

dir_res <- file.path(base, "modele_08")
dir_ill <- file.path(base, "illustrations", gsub(" ", "_", espece_cible))
dir.create(dir_ill, recursive = TRUE, showWarnings = FALSE)

# ── 1. Prédictions de l'espèce ───────────────────────────────────────────────

pred <- read.csv(file.path(dir_res, "predictions_test.csv"), colClasses = c(id = "character"),
                 stringsAsFactors = FALSE)
pred <- pred[pred$features == features_cib & pred$modele_B == modele_B_cib &
             pred$espece == espece_cible, ]
if (nrow(pred) == 0) stop("Aucune prédiction pour ", espece_cible, " / ", features_cib, " / ", modele_B_cib, call. = FALSE)
pred$arbre <- paste(pred$site, pred$id, sep = "_")

# ── 2. Bilan arbre par arbre ─────────────────────────────────────────────────

bilan <- do.call(rbind, lapply(split(pred, pred$arbre), function(d) {
  estD <- d$label_pur == "D"
  data.frame(arbre = d$arbre[1], site = d$site[1], id = d$id[1], jeu = paste(unique(d$jeu), collapse = "+"),
             n_dates = nrow(d), n_D = sum(estD), n_F = sum(d$label_pur == "F"),
             D_trouves = sum(estD & d$D > seuil_D), D_rates = sum(estD & d$D <= seuil_D),
             faux_D = sum(!estD & d$D > seuil_D),
             PD_moyen_sur_D = if (any(estD)) round(mean(d$D[estD]), 2) else NA,
             PD_max_hors_D = if (any(!estD)) round(max(d$D[!estD]), 2) else NA)
}))
bilan$erreurs <- bilan$D_rates + bilan$faux_D
bilan <- bilan[order(-bilan$erreurs, -bilan$n_D), ]
write.csv(bilan, file.path(dir_ill, paste0("bilan_", gsub(" ", "_", espece_cible), ".csv")), row.names = FALSE)

cat("\n", espece_cible, ":", nrow(bilan), "arbres dans les jeux de test,",
    sum(bilan$n_D), "dates D,", sum(bilan$D_rates), "D ratés,", sum(bilan$faux_D), "faux D\n")
cat("Arbres avec au moins une erreur :\n")
print(bilan[bilan$erreurs > 0, c("arbre", "jeu", "n_dates", "n_D", "D_rates", "faux_D", "PD_moyen_sur_D", "PD_max_hors_D")],
      row.names = FALSE)

# Arbres illustrés : ceux qui ont une erreur + quelques témoins bien prédits avec des D
if (is.null(arbres_force)) {
  temoins <- head(bilan$arbre[bilan$erreurs == 0 & bilan$n_D > 0], n_temoins)
  arbres  <- c(bilan$arbre[bilan$erreurs > 0], temoins)
} else arbres <- arbres_force

# ── 3. Planches ──────────────────────────────────────────────────────────────

couples <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                    stringsAsFactors = FALSE)
couples$arbre <- paste(couples$site, couples$id, sep = "_")

couronnes <- list()
lire_couronne <- function(site, id) {
  if (is.null(couronnes[[site]]))
    couronnes[[site]] <<- st_read(file.path(base, paste0("couronnes_", site, ".gpkg")), quiet = TRUE)
  g <- couronnes[[site]]
  g[as.character(g$id) == id, ]
}

vignette <- function(fichier_tif, cour, titre, couleur_cadre) {
  r <- rast(fichier_tif)
  cv <- vect(st_transform(cour, crs(r)))
  zone <- ext(cv) + marge_m
  rc <- tryCatch(crop(r, zone), error = function(e) NULL)
  if (is.null(rc) || nlyr(rc) < 3) { plot.new(); title(titre, cex.main = 0.8); return(invisible()) }
  plotRGB(rc, 1, 2, 3, stretch = "lin", mar = c(0, 0, 1.6, 0), axes = FALSE)
  lines(cv, col = "yellow", lwd = 1.5)
  box(col = couleur_cadre, lwd = if (couleur_cadre == "grey60") 1 else 4)
  title(titre, cex.main = 0.75, line = 0.3)
}

for (a in arbres) {
  cp <- couples[couples$arbre == a, ]
  cp <- cp[order(cp$date), ]
  cp <- cp[file.exists(chemin_mosaique(cp$site, cp$fichier)), ]
  if (nrow(cp) == 0) { cat(a, ": aucune mosaïque trouvée, ignoré\n"); next }
  cour <- lire_couronne(cp$site[1], cp$id[1])
  if (nrow(cour) == 0) { cat(a, ": couronne introuvable dans le gpkg, ignoré\n"); next }

  pa <- pred[pred$arbre == a, ]
  n_lignes <- ceiling(nrow(cp) / n_colonnes)
  png(file.path(dir_ill, paste0(a, ".png")), width = n_colonnes * 260, height = n_lignes * 290 + 60, res = 110)
  par(mfrow = c(n_lignes, n_colonnes), oma = c(0, 0, 3, 0))
  for (i in seq_len(nrow(cp))) {
    lab <- ifelse(is.na(cp$label_pur[i]), cp$label_raw[i], cp$label_pur[i])
    k <- match(as.character(cp$date[i]), as.character(pa$date))
    if (is.na(k)) {
      titre <- paste0(cp$date[i], "  ", lab); cadre <- "grey60"
    } else {
      pd <- pa$D[k]
      titre <- sprintf("%s  %s  P(D)=%.2f", cp$date[i], lab, pd)
      cadre <- if (lab == "D" && pd <= seuil_D) "red" else if (lab != "D" && pd > seuil_D) "orange" else
               if (lab == "D") "darkgreen" else "grey60"
    }
    vignette(chemin_mosaique(cp$site[i], cp$fichier[i]), cour, titre, cadre)
  }
  mtext(sprintf("%s  %s  (%s, %s)  —  rouge : D raté, orange : faux D, vert : D trouvé ; sans P(D) : date d'entraînement",
                espece_cible, a, features_cib, modele_B_cib), outer = TRUE, cex = 0.9, line = 1)
  dev.off()
  cat(a, ":", nrow(cp), "dates illustrées\n")
}

cat("\nImages et bilan dans", dir_ill, "\n")
