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
#   - Grille de points labellisés de Bouamir (07c) : extraite dans le même
#     passage, pour les 24 dates de 2023, dans dir_feat_grille (séparé).
#   - Ordre des modèles : `modeles` est traité mosaïque par mosaïque, tous les
#     modèles pour une mosaïque avant de passer à la suivante.
#
###############################################################################

library(canobsIA)

# ── 0. Chemins et réglages à adapter ─────────────────────────────────────────

base       <- "D:/IA_train"                      # sorties des étapes 1 à 4 (points, couples)
dir_disque <- "E:/mosaiques"                     # mosaïques copiées par 07a
dir_feat   <- "E:/features"                      # features : <site>/<modèle>/crowns/*.parquet
modeles    <- c("dinov3_vits16", "dinov2_vits14", "dinov2_vits14_reg4")
# Pl@ntNet (environ 1 h 10 par mosaïque, 170 h au total) : à ajouter seulement si on le décide
# modeles  <- c(modeles, "dinov3_vitl16_plantnet")
# Poids des modèles locaux (non publiés) : le fichier .py de l'architecture doit être dans le même dossier
poids      <- list(dinov3_vitl16_plantnet = "C:/R_projects/canobsIA_tmp/model_fondation/plantnet_dinov3_290m_timm.pth")

# Deuxième échantillonnage (grille de points labellisés, Bouamir seulement), préparé par 07c partie A.
# Extrait dans le même passage que les points du premier échantillonnage, pour les 24 dates de la grille.
dir_grille      <- file.path(base, "grille_Bouamir")       # points_grille_Bouamir.gpkg, dates_grille_Bouamir.txt
dir_feat_grille <- "E:/features_grille"                    # features : Bouamir/<modèle>/crowns/*.parquet

if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])

points_grille <- file.path(dir_grille, "points_grille_Bouamir.gpkg")
dates_grille  <- readLines(file.path(dir_grille, "dates_grille_Bouamir.txt"))
stopifnot(file.exists(points_grille), length(dates_grille) == 24)
date_de <- function(fichier) as.character(as.Date(substr(fichier, 1, 8), "%Y%m%d"))
avec_grille <- function(site, fichier) site == "Bouamir" && date_de(fichier) %in% dates_grille

mosa <- read.csv(file.path(base, "mosaiques_a_traiter.csv"))   # écrit par 07a, dans l'ordre étalé

# Fichiers de points de l'étape 4 (cherchés dans base et ses sous-dossiers)
tous <- list.files(base, pattern = "^points_.*\\.gpkg$", recursive = TRUE, full.names = TRUE)
chemin_points <- sapply(unique(mosa$site), function(s) tous[basename(tous) == paste0("points_", s, ".gpkg")][1])
print(chemin_points); stopifnot(!anyNA(chemin_points))

# Astuce : copier le dossier features_pilote dans dir_feat avant de lancer
# évite de refaire les 2 mosaïques du pilote (mêmes paramètres).

fait <- function(site, fichier, modele) {
  pq <- sub("\\.tif$", ".parquet", fichier)
  file.exists(file.path(dir_feat, site, modele, "crowns", pq)) &&
    (!avec_grille(site, fichier) || file.exists(file.path(dir_feat_grille, "Bouamir", modele, "crowns", pq)))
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
                stride     = NULL, resolution = 0.05, precision = "fp16", dtype = "float32",
                extra      = if (avec_grille(dispo$site[i], dispo$fichier[i]))
                               list(list(crowns = points_grille, out_dir = file.path(dir_feat_grille, "Bouamir"),
                                         id_col = "pt_uid", keep_cols = c("id", "id_pt"), dates = dates_grille)))
  }
  n_fait <- sum(mapply(function(s, f) all(sapply(modeles, function(m) fait(s, f, m))), mosa$site, mosa$fichier))
  cat(format(Sys.time(), "%d/%m %H:%M"), ":", n_fait, "/", nrow(mosa), "mosaïques terminées\n")
}
cat("Grand calcul terminé.\n")
for (s in unique(mosa$site)) print(cia_extract_status(file.path(dir_feat, s)))
print(cia_extract_status(file.path(dir_feat_grille, "Bouamir")))
