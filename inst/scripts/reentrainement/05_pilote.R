###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 5 : pilote d'extraction sur une mosaïque par site
#
#   Auteur : PPierre22
#
#   À lancer sur le laptop à GPU, avec les deux mosaïques copiées en local :
#     - Mbalmayo : 20230312_Mbalmayo_ORTHO_aligned_local.tif (113 couronnes D)
#     - Bouamir  : 20230120_Bouamir_ORTHO_aligned_local.tif  (61 couronnes D)
#   Ce sont les dates labellisées qui ont le plus de couronnes défeuillées : on
#   pourra vérifier à l'œil, dans QGIS, que les points tombent bien sur les
#   couronnes et que les D se distinguent.
#
#   Paramètres identiques à ceux du grand calcul : ne pas les changer entre le
#   pilote et le grand calcul (ils sont figés dans run.json par cia_extract).
#
#   Ce que le pilote doit donner :
#     - la durée réelle par mosaïque (pour les trois modèles) ;
#     - le volume disque par mosaïque ;
#     - le nombre de points réellement extraits (points hors mosaïque, trous) ;
#     - un contrôle visuel de l'alignement couronnes / mosaïque.
#
###############################################################################

library(canobsIA)

# ── 0. Chemins à adapter ─────────────────────────────────────────────────────

base     <- "D:/IA_train"                                # mosaïques et sorties des étapes 1 à 4
dir_feat <- file.path(base, "features_pilote")           # sorties du pilote

pilote <- c(Mbalmayo = "20230312_Mbalmayo_ORTHO_aligned_local.tif",
            Bouamir  = "20230120_Bouamir_ORTHO_aligned_local.tif")

# Retrouve un fichier n'importe où sous `base` (évite d'avoir à donner les sous-dossiers)
tous <- list.files(base, recursive = TRUE, full.names = TRUE)
trouver <- function(nom) {
  f <- tous[basename(tous) == nom]
  if (length(f) == 0) stop("Fichier introuvable sous ", base, " : ", nom, call. = FALSE)
  f[1]
}
chemin_mosa   <- sapply(pilote, trouver)
chemin_points <- sapply(names(pilote), function(s) trouver(paste0("points_", s, ".gpkg")))
chemin_couples <- trouver("couples_couronne_date.csv")
print(c(chemin_mosa, chemin_points, chemin_couples))

modeles <- c("dinov2_vits14", "dinov2_vits14_reg4", "dinov3_vits16")

# ── 1. Extraction, un site à la fois (chaque site a son fichier de points) ───

duree <- list()
for (site in names(pilote)) {
  t0 <- Sys.time()
  res <- cia_extract(mosaics    = chemin_mosa[[site]],
                     crowns     = chemin_points[[site]],
                     out_dir    = file.path(dir_feat, site),
                     id_col     = "point_id",
                     keep_cols  = c("id", "site", "tx_sp_lvl", "pli_spatial"),
                     backbones  = modeles,
                     stride     = NULL,       # défaut de chaque modèle : 126 px (DINOv2), 128 px (DINOv3)
                     resolution = 0.05,
                     precision  = "fp16",
                     dtype      = "float32")  # DINOv3 a de petites valeurs : float32 plutôt que int16
  duree[[site]] <- difftime(Sys.time(), t0, units = "hours")
  print(res)
}

# ── 2. Bilan : durée, volume, points extraits ────────────────────────────────

for (site in names(pilote)) {
  st <- cia_extract_status(file.path(dir_feat, site))
  print(st)
  taille <- sum(file.size(list.files(file.path(dir_feat, site), recursive = TRUE, full.names = TRUE)))
  cat(site, ": ", round(as.numeric(duree[[site]]), 2), " h, ", round(taille / 1e9, 2), " Go\n", sep = "")
}

# Projection au grand calcul (149 mosaïques : 78 à Mbalmayo, 71 à Bouamir)
h <- sapply(duree, as.numeric)
cat("Durée estimée du grand calcul :", round(78 * h[["Mbalmayo"]] + 71 * h[["Bouamir"]]), "h\n")

# ── 3. Contrôle rapide des valeurs : D contre L à la date du pilote ──────────

couples <- read.csv(chemin_couples, colClasses = c(id = "character"))
for (site in names(pilote)) {
  d <- cia_read_crowns(file.path(dir_feat, site, "dinov2_vits14"))
  d$id <- as.character(d$id)
  lab <- couples[couples$site == site & couples$fichier == pilote[[site]], c("id", "label_pur")]
  d <- merge(d, lab, by = "id")
  cat("\n", site, ": points extraits par label pur\n", sep = "")
  print(table(d$label_pur, useNA = "ifany"))
  cat("Luminosité moyenne (R+G+B)/3 par label pur :\n")
  print(round(tapply((d$R + d$G + d$B) / 3, d$label_pur, mean), 1))
}

# Contrôle visuel : ouvrir dans QGIS la mosaïque, points_<site>.gpkg et
# couronnes_<site>.gpkg ; les points doivent tomber à l'intérieur des couronnes.
