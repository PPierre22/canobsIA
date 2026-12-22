###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 7c : deuxième échantillonnage, grille de points labellisés (Bouamir)
#
#   Auteur : PPierre22
#
#   Deuxième type d'échantillonnage et de labels, à Bouamir seulement :
#   des points fixes en grille dans 139 arbres, avec un label L / D / F par
#   point et par date (24 dates de 2023, un gpkg par date dans
#   pts_grid_labels). Ces points sont extraits DANS LE MÊME PASSAGE que les
#   points du premier échantillonnage (argument `extra` de cia_extract) : la
#   carte de features de la mosaïque n'est calculée qu'une fois.
#
#   Le script a deux parties :
#     A. préparation (déjà faite ; refaite seulement si refaire_A <- TRUE) :
#          - points_grille_Bouamir.gpkg : les 1 230 positions uniques (id, id_pt) ;
#          - labels_grille_Bouamir.csv : un label par point et par date ;
#     B. compilation (après 07b) : un tableau par modèle,
#          grille_Bouamir_<modèle>.parquet, une ligne par point x date :
#          id (arbre), id_pt, pt_uid, date, label, lon, lat, x_pt, y_pt (UTM 33N),
#          mosaic, row, col, R, G, B, valid_frac, f000... (features).
#
#   Les sorties de ce deuxième échantillonnage restent séparées du premier :
#   dossier features_grille, tableaux grille_Bouamir_<modèle>.parquet.
#
###############################################################################

library(sf)
library(dplyr)
library(arrow)

# ── 0. Chemins : 07_parametres.R (dir_grille, dir_feat_grille, dir_res_grille sur D:) ──

# Dossier des scripts : celui du script lancé par source(), celui du script ouvert
# dans RStudio (lancement ligne par ligne), le dossier de travail, ou le dossier habituel
ici <- c(tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) NULL),
         tryCatch(dirname(rstudioapi::getSourceEditorContext()$path), error = function(e) NULL),
         getwd(), "C:/R_projects/canobsIA_trainData")
ici <- ici[nzchar(ici) & file.exists(file.path(ici, "07_parametres.R"))][1]
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")
dir_res <- dir_res_grille
dir.create(dir_grille, recursive = TRUE, showWarnings = FALSE)

# La partie A a déjà été faite : ses 3 fichiers sont copiés sur D: s'ils n'y sont
# pas encore. Mettre TRUE pour la refaire depuis les gpkg d'origine (dir_gpkg_grille).
refaire_A <- FALSE
if (!preparer_grille()) refaire_A <- TRUE

# ── A. Préparation : points uniques et labels par date ───────────────────────

if (refaire_A) {
  fichiers <- list.files(dir_gpkg_grille, pattern = "_pts_grid_labels\\.gpkg$", full.names = TRUE)
  cat(length(fichiers), "fichiers de points labellisés\n")

  lab <- bind_rows(lapply(fichiers, function(f) {
    g <- st_read(f, quiet = TRUE)
    g$x_pt <- st_coordinates(g)[, 1]; g$y_pt <- st_coordinates(g)[, 2]
    g$crs <- st_crs(g)$epsg
    st_drop_geometry(g)
  }))
  stopifnot(all(lab$crs == 32633), all(lab$labels %in% c("L", "D", "F")))

  # Identifiant unique du point : id de l'arbre x 100 + id_pt (id_pt < 100)
  stopifnot(max(lab$id_pt) < 100)
  lab$pt_uid <- lab$id * 100L + lab$id_pt

  # Contrôle : un point garde la même position à toutes les dates
  pos <- lab %>% group_by(pt_uid) %>%
    summarise(n_pos = n_distinct(round(x_pt, 2), round(y_pt, 2)), x_pt = first(x_pt), y_pt = first(y_pt),
              id = first(id), id_pt = first(id_pt), .groups = "drop")
  stopifnot(all(pos$n_pos == 1))
  stopifnot(!anyDuplicated(paste(lab$pt_uid, lab$date)))

  # Points uniques (UTM 33N), avec lon / lat (WGS84)
  pts <- st_as_sf(pos, coords = c("x_pt", "y_pt"), crs = 32633, remove = FALSE)
  ll <- st_coordinates(st_transform(pts, 4326))
  pts$lon <- ll[, 1]; pts$lat <- ll[, 2]
  pts <- pts %>% select(pt_uid, id, id_pt, x_pt, y_pt, lon, lat)
  st_write(pts, file.path(dir_grille, "points_grille_Bouamir.gpkg"), delete_dsn = TRUE, quiet = TRUE)

  labels <- lab %>%
    transmute(pt_uid, id, id_pt, date = as.character(as.Date(as.character(date), "%Y%m%d")), label = labels)
  write.csv(labels, file.path(dir_grille, "labels_grille_Bouamir.csv"), row.names = FALSE)

  cat(nrow(pts), "points uniques dans", n_distinct(pts$id), "arbres ;", nrow(labels), "labels sur",
      n_distinct(labels$date), "dates\n")
  print(table(labels$label))
  # Les dates à passer à 07b (argument `extra`) :
  dates_grille <- sort(unique(labels$date))
  writeLines(dates_grille, file.path(dir_grille, "dates_grille_Bouamir.txt"))
} else {
  # Fichiers déjà préparés
  pts <- st_read(file.path(dir_grille, "points_grille_Bouamir.gpkg"), quiet = TRUE)
  labels <- read.csv(file.path(dir_grille, "labels_grille_Bouamir.csv"), stringsAsFactors = FALSE)
  dates_grille <- readLines(file.path(dir_grille, "dates_grille_Bouamir.txt"))
  cat("Grille déjà préparée :", nrow(pts), "points,", nrow(labels), "labels,", length(dates_grille), "dates\n")
}

# ── B. Compilation, après 07b : un tableau par modèle ────────────────────────

compiler_grille <- function(modele) {
  f <- list.files(file.path(dir_feat_grille, "Bouamir", modele, "crowns"), "\\.parquet$", full.names = TRUE)
  if (!length(f)) { message(modele, " : pas de features de la grille"); return(invisible(NULL)) }
  feat <- bind_rows(lapply(f, function(x) { t <- as.data.frame(read_parquet(x)); t$date <- as.character(t$date); t }))
  feat <- feat %>% select(-any_of(c("id", "id_pt", "dist_edge")))
  d <- labels %>%
    inner_join(feat, by = c("pt_uid", "date")) %>%
    left_join(st_drop_geometry(pts) %>% select(pt_uid, lon, lat, x_pt, y_pt), by = "pt_uid") %>%
    relocate(id, id_pt, pt_uid, date, label, lon, lat, x_pt, y_pt) %>%
    arrange(date, id, id_pt)
  vars <- grep("^f\\d+$", names(d), value = TRUE)
  ctrl <- data.frame(modele = modele, mosaiques = length(f), labels = nrow(labels),
                     labels_avec_features = nrow(d),
                     dates_sans_features = paste(setdiff(dates_grille, unique(d$date)), collapse = " "),
                     doublons = sum(duplicated(paste(d$pt_uid, d$date))),
                     na_features = sum(is.na(as.matrix(d[, vars]))), features = length(vars))
  print(ctrl)
  write_parquet(d, file.path(dir_res, paste0("grille_Bouamir_", modele, ".parquet")))
  invisible(d)
}

# modèles de 07_parametres.R (Pl@ntNet compilé aussi s'il a été extrait)
if (dir.exists(dir_feat_grille)) for (m in union(modeles, "dinov3_vitl16_plantnet")) compiler_grille(m)
