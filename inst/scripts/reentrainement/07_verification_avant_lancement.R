###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 7 (avant 7b) : vérifications avant le grand calcul
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio, avec le dossier des scripts comme dossier de travail :
#       source("07_verification_avant_lancement.R")
#
#   Le script ne calcule rien de long : il vérifie que tout est en place et
#   s'arrête au premier problème, avec un message clair. Dernière étape : une
#   extraction-test sur un petit morceau (200 m) d'une mosaïque de Bouamir à
#   une date de la grille, avec les deux jeux de points (quelques minutes),
#   écrite sur D: dans un dossier provisoire puis effacée.
#
#   Chemins et réglages : 07_parametres.R (les mêmes que 07b_extraction.R).
#
###############################################################################

library(canobsIA)

# Dossier des scripts : celui du script lancé par source(), celui du script ouvert
# dans RStudio (lancement ligne par ligne), le dossier de travail, ou le dossier habituel
ici <- c(tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) NULL),
         tryCatch(dirname(rstudioapi::getSourceEditorContext()$path), error = function(e) NULL),
         getwd(), "C:/R_projects/canobsIA_trainData")
ici <- ici[nzchar(ici) & file.exists(file.path(ici, "07_parametres.R"))][1]
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")
test_extraction <- TRUE        # étape 6 : quelques minutes

ok <- function(test, msg) {
  if (!isTRUE(test)) stop("PROBLÈME : ", msg, call. = FALSE)
  cat("ok  ", msg, "\n")
}

# ── 1. Logiciel et carte graphique ───────────────────────────────────────────

ok(packageVersion("canobsIA") >= "0.2.2", paste("canobsIA >= 0.2.2 (installé :", packageVersion("canobsIA"), ")"))
ok("extra" %in% names(formals(cia_extract)), "cia_extract() connaît l'argument extra")
info <- cia_info()
ok(identical(info$canobsia, as.character(packageVersion("canobsIA"))),
   paste("le code Python lu est celui du package installé (", info$canobsia, ")"))
ok(isTRUE(info$cuda_available) && grepl("cuda", info$device_auto),
   paste("carte graphique utilisée :", paste(unlist(info$gpus), collapse = " ")))
ok(isTRUE(cia_selftest()), "auto-test de l'environnement Python (cia_selftest)")
ok(all(modeles %in% cia_backbones()$backbone), paste("modèles connus de canobsIA :", paste(modeles, collapse = ", ")))
for (m in intersect(modeles, names(poids)))
  ok(file.exists(poids[[m]]) && file.exists(file.path(dirname(poids[[m]]), "plantnet_dinov3_models.py")),
     paste("poids et architecture de", m))

# ── 2. Mosaïques ─────────────────────────────────────────────────────────────

ok(dir.exists(base), paste("disque externe visible :", base))
ok(dir.exists(dir_mosa), paste("dossier des mosaïques :", dir_mosa))
mosa <- liste_mosaiques()
ok(nrow(mosa) == 149, "149 mosaïques dans mosaiques_a_traiter.csv")
cat("    ", sum(mosa$site == "Bouamir"), "Bouamir (", min(mosa$date[mosa$site == "Bouamir"]), "au",
    max(mosa$date[mosa$site == "Bouamir"]), ") ;", sum(mosa$site == "Mbalmayo"), "Mbalmayo (",
    min(mosa$date[mosa$site == "Mbalmayo"]), "au", max(mosa$date[mosa$site == "Mbalmayo"]), ")\n")
chemins <- chemin_mosaique(mosa$site, mosa$fichier)
present <- file.exists(chemins)
ok(all(present), paste0("toutes les mosaïques sont dans ", dir_mosa, " (", sum(present), "/149 ; manquantes : ",
                        paste(head(mosa$fichier[!present], 5), collapse = ", "), ")"))
taille <- file.size(chemins)
ok(all(taille > 1e9), paste("aucune mosaïque anormalement petite (< 1 Go)",
                            paste(mosa$fichier[taille <= 1e9], collapse = ", ")))
cat("     volume des mosaïques :", round(sum(taille) / 1e9), "Go\n")

# ── 3. Points des deux échantillonnages ──────────────────────────────────────

tous <- list.files(base, pattern = "^points_.*\\.gpkg$", recursive = TRUE, full.names = TRUE)
tous <- tous[!grepl("features|grille|RGB_mosaics", tous)]
for (s in unique(mosa$site)) {
  f <- tous[basename(tous) == paste0("points_", s, ".gpkg")][1]
  ok(!is.na(f), paste("points du premier échantillonnage :", s, f))
  p <- sf::st_read(f, quiet = TRUE)
  ok(all(c(id_col, keep_cols) %in% names(p)) && !anyDuplicated(p[[id_col]]),
     paste("colonnes et point_id unique :", s, "(", nrow(p), "points )"))
}
ok(preparer_grille(), paste("grille de Bouamir dans", dir_grille))
pg <- sf::st_read(file.path(dir_grille, "points_grille_Bouamir.gpkg"), quiet = TRUE)
ok(nrow(pg) == 1230 && !anyDuplicated(pg$pt_uid), "grille de Bouamir : 1 230 points, pt_uid unique")
dates_grille <- readLines(file.path(dir_grille, "dates_grille_Bouamir.txt"))
ok(length(dates_grille) == 24 && all(dates_grille %in% mosa$date[mosa$site == "Bouamir"]),
   "les 24 dates de la grille ont leur mosaïque")

# ── 4. Espace libre sur D: ───────────────────────────────────────────────────

libre <- tryCatch({
  x <- system2("powershell", c("-NoProfile", "-Command",
               shQuote(sprintf("(Get-PSDrive %s).Free", substr(normalizePath(base), 1, 1)), type = "cmd")),
               stdout = TRUE)
  as.numeric(x[length(x)]) / 1e9
}, error = function(e) NA)
besoin <- 149 * length(modeles) * 0.045        # environ 23 Mo (Bouamir) à 53 Mo (Mbalmayo) par mosaïque et modèle
cat("     espace libre :", round(libre), "Go ; besoin estimé :", round(besoin), "Go\n")
ok(is.na(libre) || libre > 2 * besoin, "assez d'espace pour les features")

# ── 5. Reprise : ce qui est déjà fait ────────────────────────────────────────

for (d in c(file.path(dir_feat, unique(mosa$site)), file.path(dir_feat_grille, "Bouamir"))) {
  if (dir.exists(d)) {
    s <- cia_extract_status(d)
    cat("     déjà dans", d, ":", sum(s$status == "done"), "faites,", sum(s$status == "error"), "en erreur\n")
  }
}
if (file.exists(file.path(dir_feat, "CALCUL_EN_COURS.txt")))
  cat("     NOTE : features/CALCUL_EN_COURS.txt existe (calcul en cours, ou arrêté brutalement : 07b le gère)\n")

# ── 6. Extraction-test : petit morceau, deux jeux de points, sur D: ──────────

if (test_extraction) {
  tmp <- file.path(base, "verif_provisoire"); unlink(tmp, recursive = TRUE); dir.create(tmp)
  f_mosa <- chemin_mosaique("Bouamir", mosa$fichier[mosa$site == "Bouamir" & mosa$date == dates_grille[1]])
  # morceau de 200 m centré sur un arbre de la grille, pour que les deux jeux aient des points dedans
  centre <- sf::st_coordinates(sf::st_transform(pg[1, ], 32633))[1, ]
  crop <- file.path(tmp, basename(f_mosa))
  cia_crop_mosaic(f_mosa, crop, size = 4000, x = centre[1], y = centre[2])
  f_pts <- tous[basename(tous) == "points_Bouamir.gpkg"][1]
  t0 <- Sys.time()
  res <- cia_extract(mosaics = crop, crowns = f_pts, out_dir = file.path(tmp, "feat"),
                     id_col = id_col, keep_cols = keep_cols, backbones = modeles, device = "cuda",
                     weights = if (any(modeles %in% names(poids))) poids[intersect(modeles, names(poids))] else NULL,
                     resolution = resolution, precision = precision, dtype = dtype,
                     extra = list(list(crowns = file.path(dir_grille, "points_grille_Bouamir.gpkg"),
                                       out_dir = file.path(tmp, "feat_grille"), id_col = "pt_uid",
                                       keep_cols = c("id", "id_pt"), dates = dates_grille)))
  print(res[, c("backbone", "point_set", "status", "seconds", "n_crowns", "parquet_mb", "error")])
  ok(all(res$status == "done") && all(c("main", "extra1") %in% res$point_set) && all(res$n_crowns > 0),
     sprintf("extraction-test : les deux jeux de points sont écrits pour les %d modèles (%.1f min)",
             length(modeles), as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  unlink(tmp, recursive = TRUE)
}

cat("\nTout est prêt : lancer source(\"07b_extraction.R\").\n")
