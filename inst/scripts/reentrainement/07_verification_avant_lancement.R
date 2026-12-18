###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 7 (avant 7b) : vérifications avant le grand calcul
#
#   Auteur : PPierre22
#
#   À lancer sur le laptop, avec les mêmes chemins que 07b_extraction.R, juste
#   avant le grand calcul. Le script ne calcule rien de long : il vérifie que
#   tout est en place et s'arrête au premier problème, avec un message clair.
#   Dernière étape (optionnelle) : une extraction-test sur un petit découpage
#   d'une mosaïque de Bouamir à une date de la grille, avec les deux jeux de
#   points, dans un dossier temporaire.
#
###############################################################################

library(canobsIA)

# ── 0. Mêmes chemins que 07b_extraction.R ────────────────────────────────────

base       <- "D:/IA_train"
dir_disque <- "E:/mosaiques"
dir_feat   <- "E:/features"
dir_grille <- file.path(base, "grille_Bouamir")
dir_feat_grille <- "E:/features_grille"
modeles    <- c("dinov3_vits16", "dinov2_vits14", "dinov2_vits14_reg4")
poids      <- list(dinov3_vitl16_plantnet = "C:/R_projects/canobsIA_tmp/model_fondation/plantnet_dinov3_290m_timm.pth")
test_extraction <- TRUE        # étape 6 : quelques minutes

if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])

ok <- function(test, msg) {
  if (!isTRUE(test)) stop("PROBLÈME : ", msg, call. = FALSE)
  cat("ok  ", msg, "\n")
}

# ── 1. Logiciel ──────────────────────────────────────────────────────────────

ok(packageVersion("canobsIA") >= "0.2.2", paste("canobsIA >= 0.2.2 (installé :", packageVersion("canobsIA"), ")"))
ok("extra" %in% names(formals(cia_extract)), "cia_extract() connaît l'argument extra")
info <- cia_info()
ok(identical(info$canobsia, as.character(packageVersion("canobsIA"))),
   paste("le code Python lu est celui du package installé (", info$canobsia, ")"))
ok(isTRUE(info$cuda_available) && grepl("cuda", info$device_auto),
   paste("carte graphique utilisée :", paste(unlist(info$gpus), collapse = " ")))
ok(isTRUE(cia_selftest()), "auto-test de l'environnement Python (cia_selftest)")
ok(all(modeles %in% cia_backbones()$backbone), "modèles connus de canobsIA")
for (m in intersect(modeles, names(poids)))
  ok(file.exists(poids[[m]]) && file.exists(file.path(dirname(poids[[m]]), "plantnet_dinov3_models.py")),
     paste("poids et architecture de", m))

# ── 2. Mosaïques ─────────────────────────────────────────────────────────────

mosa <- read.csv(file.path(base, "mosaiques_a_traiter.csv"))
ok(nrow(mosa) == 149, "149 mosaïques dans mosaiques_a_traiter.csv")
chemins <- file.path(dir_disque, mosa$site, mosa$fichier)
present <- file.exists(chemins)
ok(all(present), paste0("toutes les mosaïques sur le disque (", sum(present), "/149 ; manquantes : ",
                        paste(head(mosa$fichier[!present], 5), collapse = ", "), ")"))
ok(!any(file.exists(paste0(chemins, ".part"))), "aucune copie inachevée (.part)")
taille <- file.size(chemins)
ok(all(taille > 1e9), "aucune mosaïque anormalement petite (< 1 Go)")
cat("    volume des mosaïques :", round(sum(taille) / 1e9), "Go\n")

# ── 3. Points des deux échantillonnages ──────────────────────────────────────

tous <- list.files(base, pattern = "^points_.*\\.gpkg$", recursive = TRUE, full.names = TRUE)
for (s in unique(mosa$site)) {
  f <- tous[basename(tous) == paste0("points_", s, ".gpkg")][1]
  ok(!is.na(f), paste("points du premier échantillonnage :", s))
  p <- sf::st_read(f, quiet = TRUE)
  ok(all(c("point_id", "id", "site", "tx_sp_lvl", "pli_spatial") %in% names(p)) && !anyDuplicated(p$point_id),
     paste("colonnes et point_id unique :", s, "(", nrow(p), "points )"))
}
pg <- sf::st_read(file.path(dir_grille, "points_grille_Bouamir.gpkg"), quiet = TRUE)
ok(nrow(pg) == 1230 && !anyDuplicated(pg$pt_uid), "grille de Bouamir : 1 230 points, pt_uid unique")
dates_grille <- readLines(file.path(dir_grille, "dates_grille_Bouamir.txt"))
dates_bouamir <- as.character(as.Date(substr(mosa$fichier[mosa$site == "Bouamir"], 1, 8), "%Y%m%d"))
ok(all(dates_grille %in% dates_bouamir), "les 24 dates de la grille ont leur mosaïque")

# ── 4. Disque de sortie ──────────────────────────────────────────────────────

dir.create(dir_feat, recursive = TRUE, showWarnings = FALSE)
libre <- tryCatch({
  x <- system2("powershell", c("-NoProfile", "-Command",
               shQuote(sprintf("(Get-PSDrive %s).Free", substr(normalizePath(dir_feat), 1, 1)))), stdout = TRUE)
  as.numeric(x[length(x)]) / 1e9
}, error = function(e) NA)
besoin <- 149 * length(modeles) * 0.08          # environ 80 Mo par mosaïque et par modèle ViT-S (pilote)
cat("    espace libre :", round(libre), "Go ; besoin estimé :", round(besoin), "Go\n")
ok(is.na(libre) || libre > 1.5 * besoin, "assez d'espace pour les features")

# ── 5. Reprise : dossiers déjà commencés ─────────────────────────────────────

for (d in c(file.path(dir_feat, unique(mosa$site)), file.path(dir_feat_grille, "Bouamir"))) {
  if (dir.exists(d)) {
    s <- cia_extract_status(d)
    cat("    déjà dans", d, ":", sum(s$status == "done"), "faites,", sum(s$status == "error"), "en erreur\n")
  }
}

# ── 6. Extraction-test : petit découpage, deux jeux de points ────────────────

if (test_extraction) {
  tmp <- file.path(tempdir(), "verif_canobsia"); unlink(tmp, recursive = TRUE); dir.create(tmp)
  f_mosa <- file.path(dir_disque, "Bouamir", mosa$fichier[mosa$site == "Bouamir" & dates_bouamir == dates_grille[1]])
  # découpage de 200 m centré sur un arbre de la grille, pour que les deux jeux aient des points dedans
  centre <- sf::st_coordinates(sf::st_transform(pg[1, ], 32633))[1, ]
  crop <- file.path(tmp, basename(f_mosa))
  cia_crop_mosaic(f_mosa, crop, size = 4000, x = centre[1], y = centre[2])
  f_pts <- tous[basename(tous) == "points_Bouamir.gpkg"][1]
  res <- cia_extract(mosaics = crop, crowns = f_pts, out_dir = file.path(tmp, "feat"),
                     id_col = "point_id", keep_cols = c("id", "site", "tx_sp_lvl", "pli_spatial"),
                     backbones = modeles[1], resolution = 0.05, precision = "fp16", dtype = "float32",
                     extra = list(list(crowns = file.path(dir_grille, "points_grille_Bouamir.gpkg"),
                                       out_dir = file.path(tmp, "feat_grille"), id_col = "pt_uid",
                                       keep_cols = c("id", "id_pt"), dates = dates_grille)))
  print(res[, c("backbone", "point_set", "status", "seconds", "n_crowns", "parquet_mb", "error")])
  ok(all(res$status == "done") && all(c("main", "extra1") %in% res$point_set) && all(res$n_crowns > 0),
     "extraction-test : les deux jeux de points sont écrits")
  unlink(tmp, recursive = TRUE)
}

cat("\nTout est prêt : lancer 07b_extraction.R.\n")
