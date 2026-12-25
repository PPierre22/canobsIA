###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 10 : labels probablement faux, à revérifier
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio (après 08_entrainement.R) :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("10_labels_suspects.R")
#
#   Principe :
#     08 donne, pour chaque couronne x date, un score D « hors pli » : calculé
#     par un modèle qui n'a jamais vu cette couronne (validation croisée par
#     blocs pour l'entraînement, modèle final pour les tests). On le traduit
#     en probabilité P(D) avec une régression logistique simple, pour chacun
#     des 3 modèles de features (DINOv3, DINOv2, DINOv2-reg4).
#     Un label est jugé suspect quand les 3 modèles sont d'accord contre lui :
#       - label D, mais P(D) < seuil_D_faux pour les 3 modèles
#       - label L ou F, mais P(D) > seuil_nonD_faux pour les 3 modèles
#
#   Sorties : D:/IA_train/labels_suspects/
#     - labels_suspects.csv : une ligne par couronne x date suspecte, avec le
#       label brut, la mosaïque, et deux colonnes vides (label_corrige,
#       commentaire) à remplir lors de la vérification
#     - une image par cas : la couronne à la date suspecte (cadre rouge) et
#       aux dates voisines, avec le label et P(D) moyen sous chaque vignette
#
###############################################################################

# ── Réglages ─────────────────────────────────────────────────────────────────

seuil_D_faux    <- 0.02   # label D jugé suspect si P(D) < 2 % pour les 3 modèles
seuil_nonD_faux <- 0.50   # label L/F jugé suspect si P(D) > 50 % pour les 3 modèles
n_voisines      <- 2      # dates montrées avant et après la date suspecte
marge_m         <- 4      # marge autour de la couronne (m)
modeles_feat    <- c("dinov3_vits16", "dinov2_vits14", "dinov2_vits14_reg4")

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
dir_out <- file.path(base, "labels_suspects")
dir.create(dir_out, recursive = TRUE, showWarnings = FALSE)

# ── 1. P(D) hors pli pour chaque modèle de features ─────────────────────────

cles <- c("site", "id", "arbre", "date", "espece", "label_pur", "jeu")
tab <- NULL
for (m in modeles_feat) {
  f <- file.path(dir_res, paste0("scores_A_", m, ".rds"))
  if (!file.exists(f)) { cat("absent, ignoré :", f, "\n"); next }
  d <- readRDS(f)$cd
  d$y <- as.integer(d$label_pur == "D")
  cal <- glm(y ~ sD, family = binomial, data = d)          # score -> probabilité
  d[[paste0("PD_", m)]] <- predict(cal, d, type = "response")
  d <- d[, c(cles, paste0("PD_", m))]
  tab <- if (is.null(tab)) d else merge(tab, d, by = cles)
}
if (is.null(tab)) stop("Aucun fichier scores_A_*.rds : lancer 08_entrainement.R d'abord.", call. = FALSE)

pd <- as.matrix(tab[, grep("^PD_", names(tab)), drop = FALSE])
tab$PD_moy <- round(rowMeans(pd), 3)
tab$PD_min <- round(apply(pd, 1, min), 3)
tab$PD_max <- round(apply(pd, 1, max), 3)

s1 <- tab[tab$label_pur == "D" & tab$PD_max < seuil_D_faux, ]
s2 <- tab[tab$label_pur != "D" & tab$PD_min > seuil_nonD_faux, ]
s1$type <- rep("label D, modeles : pas D", nrow(s1))
s2$type <- if (nrow(s2)) paste0("label ", s2$label_pur, ", modeles : D") else character(0)
sus <- rbind(s1[order(s1$PD_moy), ], s2[order(-s2$PD_moy), ])
sus <- sus[, c("type", "site", "id", "espece", "date", "label_pur", "jeu", "PD_moy", "PD_min", "PD_max")]
sus$image <- paste0(sprintf("%03d", seq_len(nrow(sus))), "_", sus$site, "_", sus$id, "_", sus$date, ".png")

# Colonnes pour la vérification : label brut, mosaïque, et deux colonnes vides à remplir
brut <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                 stringsAsFactors = FALSE)[, c("site", "id", "date", "label_raw", "fichier")]
brut$date <- as.character(as.Date(brut$date))
sus <- merge(sus, brut, by = c("site", "id", "date"), all.x = TRUE, sort = FALSE)
sus <- sus[order(sus$image), c("image", "type", "site", "id", "espece", "date", "fichier", "label_raw", "label_pur",
                               "jeu", "PD_moy", "PD_min", "PD_max")]
sus$label_corrige <- ""      # à remplir : label après vérification (vide = label confirmé)
sus$commentaire   <- ""
write.csv(sus, file.path(dir_out, "labels_suspects.csv"), row.names = FALSE, na = "")

cat("\n", nrow(s1), "labels D suspects (modèles : pas D),", nrow(s2), "labels L/F suspects (modèles : D)\n")

# ── 2. Images ────────────────────────────────────────────────────────────────

couples <- read.csv(file.path(base, "couples_couronne_date.csv"), colClasses = c(id = "character"),
                    stringsAsFactors = FALSE)
couples$date <- as.character(couples$date)

couronnes <- list()
lire_couronne <- function(site, id) {
  if (is.null(couronnes[[site]]))
    couronnes[[site]] <<- st_read(file.path(base, paste0("couronnes_", site, ".gpkg")), quiet = TRUE)
  g <- couronnes[[site]]
  g[as.character(g$id) == id, ]
}

vignette <- function(fichier_tif, cour, titre, rouge) {
  r <- rast(fichier_tif)
  cv <- vect(st_transform(cour, crs(r)))
  rc <- tryCatch(crop(r, ext(cv) + marge_m), error = function(e) NULL)
  if (is.null(rc) || nlyr(rc) < 3) { plot.new(); title(titre, cex.main = 0.8); return(invisible()) }
  plotRGB(rc, 1, 2, 3, stretch = "lin", mar = c(0, 0, 2.2, 0), axes = FALSE)
  lines(cv, col = "yellow", lwd = 1.5)
  if (rouge) box(col = "red", lwd = 5)
  title(titre, cex.main = 0.8, line = 0.3)
}

for (i in seq_len(nrow(sus))) {
  s <- sus[i, ]
  cp <- couples[couples$site == s$site & couples$id == s$id, ]
  cp <- cp[order(cp$date), ]
  j <- match(s$date, cp$date)
  if (is.na(j)) next
  cp <- cp[max(1, j - n_voisines):min(nrow(cp), j + n_voisines), ]
  cp <- cp[file.exists(chemin_mosaique(cp$site, cp$fichier)), ]
  cour <- lire_couronne(s$site, s$id)
  if (nrow(cour) == 0 || nrow(cp) == 0) next

  png(file.path(dir_out, s$image), width = nrow(cp) * 300, height = 380, res = 110)
  par(mfrow = c(1, nrow(cp)), oma = c(0, 0, 2.5, 0))
  for (k in seq_len(nrow(cp))) {
    lab <- ifelse(is.na(cp$label_pur[k]), cp$label_raw[k], cp$label_pur[k])
    t <- tab[tab$site == s$site & tab$id == s$id & tab$date == cp$date[k], ]
    titre <- paste0(cp$date[k], "  ", lab, if (nrow(t)) sprintf("\nP(D)=%.2f", t$PD_moy[1]) else "\n(pas de features)")
    vignette(chemin_mosaique(cp$site[k], cp$fichier[k]), cour, titre, cp$date[k] == s$date)
  }
  mtext(sprintf("%s  %s %s (%s)  —  %s", sub("\\.png$", "", s$image), s$site, s$id, s$espece, s$type),
        outer = TRUE, cex = 0.85, line = 0.8)
  dev.off()
}

cat("Liste et images dans", dir_out, "\n")
