###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 5 bis : pilote du modèle de fondation Pl@ntNet (DINOv3 ViT-L/16)
#
#   Auteur : PPierre22
#
#   Même pilote que 05_pilote.R (une mosaïque par site, mêmes points, mêmes
#   paramètres), pour le seul backbone « dinov3_vitl16_plantnet ». Les sorties
#   vont dans le même dossier features_pilote, pour que 06_modele.R compare les
#   quatre modèles.
#
#   Ce que ce pilote doit donner :
#     - la durée par mosaïque : c'est un ViT-L (environ 300 M de paramètres,
#       14 fois plus que les ViT-S du pilote), le calcul sera nettement plus long ;
#     - le volume disque : 1024 features par point au lieu de 384.
#
#   Prérequis :
#     - canobsIA à jour (version 0.2.1 ou plus, qui connaît ce backbone) ;
#     - les deux fichiers de Pl@ntNet dans le même dossier :
#       plantnet_dinov3_290m_timm.pth (poids) et plantnet_dinov3_models.py (architecture).
#
###############################################################################

library(canobsIA)
stopifnot(packageVersion("canobsIA") >= "0.2.1")

# ── 0. Chemins à adapter ─────────────────────────────────────────────────────

base     <- "D:/IA_train"
dir_feat <- file.path(base, "features_pilote")
poids_plantnet <- "C:/R_projects/canobsIA_tmp/model_fondation/plantnet_dinov3_290m_timm.pth"

pilote <- c(Mbalmayo = "20230312_Mbalmayo_ORTHO_aligned_local.tif",
            Bouamir  = "20230120_Bouamir_ORTHO_aligned_local.tif")

tous <- list.files(base, recursive = TRUE, full.names = TRUE)
trouver <- function(nom) {
  f <- tous[basename(tous) == nom]
  if (length(f) == 0) stop("Fichier introuvable sous ", base, " : ", nom, call. = FALSE)
  f[1]
}
chemin_mosa   <- sapply(pilote, trouver)
chemin_points <- sapply(names(pilote), function(s) trouver(paste0("points_", s, ".gpkg")))
stopifnot(file.exists(poids_plantnet),
          file.exists(file.path(dirname(poids_plantnet), "plantnet_dinov3_models.py")))

# Le backbone doit apparaître dans la liste
print(subset(cia_backbones(), backbone == "dinov3_vitl16_plantnet"))

# ── 1. Extraction, un site à la fois ─────────────────────────────────────────

duree <- list()
for (site in names(pilote)) {
  t0 <- Sys.time()
  res <- cia_extract(mosaics    = chemin_mosa[[site]],
                     crowns     = chemin_points[[site]],
                     out_dir    = file.path(dir_feat, site),
                     id_col     = "point_id",
                     keep_cols  = c("id", "site", "tx_sp_lvl", "pli_spatial"),
                     backbones  = "dinov3_vitl16_plantnet",
                     weights    = list(dinov3_vitl16_plantnet = poids_plantnet),
                     stride     = NULL,       # 128 px, comme DINOv3
                     resolution = 0.05,
                     precision  = "fp16",
                     dtype      = "float32")
  duree[[site]] <- difftime(Sys.time(), t0, units = "hours")
  print(res)
}

# ── 2. Bilan : durée, volume, projection au grand calcul ─────────────────────

for (site in names(pilote)) {
  f <- list.files(file.path(dir_feat, site, "dinov3_vitl16_plantnet"), recursive = TRUE, full.names = TRUE)
  cat(site, ": ", round(as.numeric(duree[[site]]), 2), " h, ", round(sum(file.size(f)) / 1e6), " Mo\n", sep = "")
}
h <- sapply(duree, as.numeric)
cat("Durée estimée pour les 149 mosaïques (Pl@ntNet seul) :", round(78 * h[["Mbalmayo"]] + 71 * h[["Bouamir"]]), "h\n")
