###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 7b : grand calcul des features, sur les mosaïques du disque externe
#
#   Auteur : PPierre22
#
#   À lancer dans une autre session R que 07a_copie_mosaiques.R. Le script
#   traite les mosaïques au fur et à mesure qu'elles arrivent sur le disque, dans
#   l'ordre étalé de 07a, puis attend les suivantes. Il s'arrête quand toutes les
#   mosaïques de la liste sont faites.
#
#   - Pas besoin du réseau CIRAD : une fois les mosaïques copiées, le calcul peut
#     continuer ailleurs (pendant les vacances), il suffit de relancer le script.
#   - Reprise automatique : ce qui est fait est sauté (cia_extract).
#   - Paramètres identiques au pilote (figés dans run.json : une relance avec
#     d'autres paramètres est refusée).
#   - Ordre des modèles : `modeles` est traité mosaïque par mosaïque, tous les
#     modèles pour une mosaïque avant de passer à la suivante.
#
###############################################################################

library(canobsIA)

# ── 0. Chemins et réglages à adapter ─────────────────────────────────────────

base       <- "D:/IA_train"                      # sorties des étapes 1 à 4 (points, couples)
dir_disque <- "E:/mosaiques"                     # mosaïques copiées par 07a
dir_feat   <- "E:/features"                      # features : <site>/<modèle>/crowns/*.parquet
modeles    <- c("dinov3_vits16", "dinov2_vits14", "dinov2_vits14_reg4", "dinov3_vitl16_plantnet")
# Poids des modèles locaux (non publiés) : le fichier .py de l'architecture doit être dans le même dossier
poids      <- list(dinov3_vitl16_plantnet = "C:/R_projects/canobsIA_tmp/model_fondation/plantnet_dinov3_290m_timm.pth")

if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])

mosa <- read.csv(file.path(base, "mosaiques_a_traiter.csv"))   # écrit par 07a, dans l'ordre étalé

# Fichiers de points de l'étape 4 (cherchés dans base et ses sous-dossiers)
tous <- list.files(base, pattern = "^points_.*\\.gpkg$", recursive = TRUE, full.names = TRUE)
chemin_points <- sapply(unique(mosa$site), function(s) tous[basename(tous) == paste0("points_", s, ".gpkg")][1])
print(chemin_points); stopifnot(!anyNA(chemin_points))

# Astuce : copier le dossier features_pilote dans dir_feat avant de lancer
# évite de refaire les 2 mosaïques du pilote (mêmes paramètres).

fait <- function(site, fichier, modele) {
  file.exists(file.path(dir_feat, site, modele, "crowns", sub("\\.tif$", ".parquet", fichier)))
}

# ── 1. Boucle : traiter ce qui est copié, attendre le reste ──────────────────

repeat {
  reste <- mosa[!mapply(function(s, f) all(sapply(modeles, function(m) fait(s, f, m))), mosa$site, mosa$fichier), ]
  if (nrow(reste) == 0) break
  dispo <- reste[file.exists(file.path(dir_disque, reste$site, reste$fichier)), ]
  if (nrow(dispo) == 0) { cat(format(Sys.time(), "%H:%M"), ": en attente de mosaïques copiées...\n"); Sys.sleep(120); next }
  i <- 1
  for (m in modeles) {
    if (fait(dispo$site[i], dispo$fichier[i], m)) next
    cia_extract(mosaics    = file.path(dir_disque, dispo$site[i], dispo$fichier[i]),
                crowns     = chemin_points[[dispo$site[i]]],
                out_dir    = file.path(dir_feat, dispo$site[i]),
                id_col     = "point_id",
                keep_cols  = c("id", "site", "tx_sp_lvl", "pli_spatial"),
                backbones  = m,
                weights    = if (m %in% names(poids)) poids[m] else NULL,
                stride     = NULL, resolution = 0.05, precision = "fp16", dtype = "float32")
  }
  n_fait <- sum(mapply(function(s, f) all(sapply(modeles, function(m) fait(s, f, m))), mosa$site, mosa$fichier))
  cat(format(Sys.time(), "%d/%m %H:%M"), ":", n_fait, "/", nrow(mosa), "mosaïques terminées\n")
}
cat("Grand calcul terminé.\n")
for (s in unique(mosa$site)) print(cia_extract_status(file.path(dir_feat, s)))
