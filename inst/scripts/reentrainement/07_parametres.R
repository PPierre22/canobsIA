###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 7 : chemins et réglages communs du grand calcul
#
#   Auteur : PPierre22
#
#   Ce fichier est lu automatiquement par 07_verification_avant_lancement.R,
#   07b_extraction.R et 07c_grille_bouamir.R. C'est le SEUL endroit où l'on
#   change un chemin : les trois scripts voient ainsi toujours les mêmes.
#   Il ne calcule rien.
#
#   Tout ce que le calcul produit est écrit sur le disque externe (D:).
#
###############################################################################

# ── Disque externe ───────────────────────────────────────────────────────────

base       <- "D:/IA_train"                           # sorties des étapes 1 à 4 (points, couples)
if (exists("cia_paths") && !is.null(cia_paths$base)) base <- cia_paths$base   # autre lettre de disque
dir_mosa   <- file.path(base, "RGB_mosaics")          # mosaïques : RGB_mosaics/bouamir/..., RGB_mosaics/mbalmayo/...
dir_feat   <- file.path(base, "features")             # features : features/<Site>/<modèle>/crowns/*.parquet
dir_feat_pilote <- file.path(base, "features_pilote") # pilote (05) : repris tel quel, pas recalculé
journal    <- file.path(base, "journal_extraction.txt")  # une ligne par mosaïque (début, fin, durée, erreurs)

# Deuxième échantillonnage (grille de points labellisés, Bouamir seulement)
dir_grille      <- file.path(base, "grille_Bouamir")     # points, labels et dates de la grille (07c partie A)
dir_feat_grille <- file.path(base, "features_grille")    # features : features_grille/Bouamir/<modèle>/crowns/*.parquet
dir_res_grille  <- file.path(base, "grille_Bouamir")     # tableaux compilés (07c partie B)

# ── Sur le PC (lus seulement, jamais écrits) ─────────────────────────────────

# Grille déjà préparée (07c partie A) : copiée vers dir_grille si elle n'y est pas encore
dir_grille_prepare <- "C:/R_projects/canobsIA_trainData/grille_Bouamir"
# gpkg d'origine de la grille : seulement pour refaire 07c partie A
dir_gpkg_grille    <- "C:/R_projects/canobsIA_tmp/pts_grid_labels"
# Poids des modèles non publiés (le fichier .py de l'architecture doit être dans le même dossier)
poids <- list(dinov3_vitl16_plantnet = "C:/R_projects/canobsIA_tmp/model_fondation/plantnet_dinov3_290m_timm.pth")

# ── Modèles et paramètres d'extraction (identiques au pilote) ────────────────

modeles <- c("dinov3_vits16", "dinov2_vits14", "dinov2_vits14_reg4")
# Pl@ntNet (environ 1 h 10 par mosaïque, 170 h de plus) : seulement si on le décide plus tard
# modeles <- c(modeles, "dinov3_vitl16_plantnet")

resolution <- 0.05        # m
precision  <- "fp16"
dtype      <- "float32"
id_col     <- "point_id"
keep_cols  <- c("id", "site", "tx_sp_lvl", "pli_spatial")

# ── Garde-fous du grand calcul (07b) ─────────────────────────────────────────

max_essais        <- 2    # une mosaïque qui échoue 2 fois est mise de côté jusqu'au prochain lancement
max_echecs_suite  <- 3    # 3 mosaïques différentes de suite en échec : arrêt (problème général : disque, carte graphique...)

# Pour changer un chemin sans toucher ce fichier (par exemple si le disque devient E:) :
#   cia_paths <- list(base = "E:/IA_train"); source("07b_extraction.R")
if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])

# ── Petites fonctions communes ───────────────────────────────────────────────

# Les dossiers de mosaïques sont en minuscules (bouamir, mbalmayo), les sites non (Bouamir, Mbalmayo)
chemin_mosaique <- function(site, fichier) file.path(dir_mosa, tolower(site), fichier)

date_de <- function(fichier) as.character(as.Date(substr(fichier, 1, 8), "%Y%m%d"))

# Liste des 149 mosaïques labellisées, dans l'ordre « étalé » (sites alternés, dates
# éloignées d'abord : si le calcul doit s'arrêter avant la fin, ce qui est fait
# couvre déjà toutes les saisons et toutes les années). Écrite une fois dans
# base/mosaiques_a_traiter.csv, puis relue telle quelle.
liste_mosaiques <- function() {
  f <- file.path(base, "mosaiques_a_traiter.csv")
  if (file.exists(f)) return(read.csv(f, stringsAsFactors = FALSE))
  couples <- read.csv(file.path(base, "couples_couronne_date.csv"), stringsAsFactors = FALSE)
  mosa <- unique(couples[, c("site", "fichier")])
  mosa$date <- as.Date(substr(mosa$fichier, 1, 8), "%Y%m%d")
  ordre_etale <- function(d) {
    d <- as.numeric(d); pris <- 1
    while (length(pris) < length(d)) {
      ecart <- sapply(seq_along(d), function(k) if (k %in% pris) -1 else min(abs(d[k] - d[pris])))
      pris <- c(pris, which.max(ecart))
    }
    pris
  }
  mosa <- do.call(rbind, lapply(split(mosa, mosa$site), function(m) {
    m <- m[order(m$date), ]; m$rang <- order(ordre_etale(m$date)); m
  }))
  mosa <- mosa[order(mosa$rang, mosa$site), ]
  mosa$date <- as.character(mosa$date)
  rownames(mosa) <- NULL
  write.csv(mosa, f, row.names = FALSE)
  mosa
}

# La grille préparée est-elle sur D: ? Sinon on la copie depuis le PC.
preparer_grille <- function() {
  fic <- c("points_grille_Bouamir.gpkg", "labels_grille_Bouamir.csv", "dates_grille_Bouamir.txt")
  manque <- fic[!file.exists(file.path(dir_grille, fic))]
  if (length(manque) && all(file.exists(file.path(dir_grille_prepare, manque)))) {
    dir.create(dir_grille, recursive = TRUE, showWarnings = FALSE)
    file.copy(file.path(dir_grille_prepare, manque), dir_grille)
    cat("Grille de Bouamir copiée vers", dir_grille, ":", paste(manque, collapse = ", "), "\n")
  }
  all(file.exists(file.path(dir_grille, fic)))
}

# Une mosaïque est « faite » pour un modèle et un jeu de points quand son parquet
# existe ET que son fichier d'état dit "done" (un parquet sans état « done » vient
# d'un calcul interrompu : il est refait).
fait_un <- function(dir_out, modele, fichier) {
  stem <- sub("\\.tif$", "", fichier)
  pq <- file.path(dir_out, modele, "crowns", paste0(stem, ".parquet"))
  st <- file.path(dir_out, modele, "status", paste0(stem, ".json"))
  if (!file.exists(pq) || !file.exists(st)) return(FALSE)
  identical(tryCatch(jsonlite::fromJSON(st)$status, error = function(e) NA), "done")
}
