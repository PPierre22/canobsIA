###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 11 : figure du découpage spatial entraînement / test, par site
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("11_figure_decoupage.R")
#
#   Pour chaque site, une carte :
#     - en fond, une mosaïque RGB (allégée pour l'affichage) ;
#     - le damier de blocs de 100 m en blanc (traits épais), les blocs du pli
#       de test (pli 2) teintés et bordés d'orange ;
#     - les couronnes labellisées, colorées selon leur jeu : entraînement
#       (bleu) ou test spatial (orange).
#   Si la mosaïque de fond n'est pas trouvée, la carte est faite sans fond.
#
#   Sorties : D:/IA_train/figures_rapport/decoupage_<site>.png
#
###############################################################################

library(sf)
library(terra)

# ── 0. Réglages ──────────────────────────────────────────────────────────────

base        <- "D:/IA_train"
dir_out     <- file.path(base, "figures_rapport")
taille_bloc <- 100            # côté des blocs du damier (m), comme 03_plan.R
pli_test    <- 2              # pli de test spatial choisi par 08_entrainement.R
# Mosaïque de fond de chaque site (une date sèche, bien nette)
fond <- c(Bouamir  = file.path(base, "20230120_Bouamir_ORTHO_aligned_local.tif"),
          Mbalmayo = file.path(base, "20230312_Mbalmayo_ORTHO_aligned_local.tif"))
px_max      <- 2500           # le fond est allégé à environ 2500 pixels de côté

col_train <- "#0072B2"        # bleu
col_test  <- "#E69F00"        # orange

dir.create(dir_out, recursive = TRUE, showWarnings = FALSE)
plis <- read.csv(file.path(base, "couronnes_plis.csv"), stringsAsFactors = FALSE)

# ── 1. Une carte par site ────────────────────────────────────────────────────

for (s in c("Bouamir", "Mbalmayo")) {
  cour <- st_read(file.path(base, paste0("couronnes_", s, ".gpkg")), quiet = TRUE)
  p    <- plis[plis$site == s, ]
  cour <- merge(cour[, "id"], p[, c("id", "pli_spatial")], by = "id")
  cour$test <- cour$pli_spatial == pli_test

  # Damier : numéros de blocs (bloc_i, bloc_j) écrits par 03_plan.R ; origine =
  # coin bas-gauche des centroïdes du site, comme dans 03_plan.R (vérifié ci-dessous)
  x0 <- min(p$x); y0 <- min(p$y)
  stopifnot(all(floor((p$x - x0) / taille_bloc) == p$bloc_i), all(floor((p$y - y0) / taille_bloc) == p$bloc_j))
  blocs <- unique(data.frame(i = p$bloc_i, j = p$bloc_j, test = p$pli_spatial == pli_test))
  carre <- function(i, j) st_polygon(list(rbind(c(0, 0), c(1, 0), c(1, 1), c(0, 1), c(0, 0)) *
                                            taille_bloc + matrix(c(x0 + i * taille_bloc, y0 + j * taille_bloc),
                                                                 5, 2, byrow = TRUE)))
  grille <- st_sf(test = blocs$test, geometry = st_sfc(mapply(carre, blocs$i, blocs$j, SIMPLIFY = FALSE),
                                                       crs = st_crs(cour)))
  emprise <- st_bbox(st_buffer(st_union(grille), 20))

  png(file.path(dir_out, paste0("decoupage_", s, ".png")), width = 2400, height = 2400, res = 300)
  par(mar = c(0.5, 0.5, 2, 0.5))
  a_fond <- file.exists(fond[[s]])
  if (a_fond) {
    r <- rast(fond[[s]])[[1:3]]
    if (!same.crs(r, st_crs(cour)$wkt)) cour_r <- st_transform(cour, crs(r)) else cour_r <- cour
    r <- crop(r, ext(emprise[c("xmin", "xmax", "ymin", "ymax")]))
    f <- max(1, ceiling(max(dim(r)[1:2]) / px_max))
    if (f > 1) r <- aggregate(r, f, fun = "mean", na.rm = TRUE)
    plotRGB(r, r = 1, g = 2, b = 3, stretch = "lin", axes = FALSE, mar = c(0.5, 0.5, 2, 0.5))
  } else {
    plot(st_geometry(grille), border = NA, xlim = emprise[c("xmin", "xmax")],
         ylim = emprise[c("ymin", "ymax")])
  }
  plot(st_geometry(grille[grille$test, ]), col = adjustcolor(col_test, 0.18), border = NA, add = TRUE)
  # damier en blanc, traits plus épais, pour qu'il se voie sur la mosaïque
  plot(st_geometry(grille), border = "white", lwd = 1.8, add = TRUE)
  plot(st_geometry(grille[grille$test, ]), border = col_test, lwd = 2.2, add = TRUE)
  plot(st_geometry(cour[!cour$test, ]), border = col_train, col = adjustcolor(col_train, 0.35),
       lwd = 1.6, add = TRUE)
  plot(st_geometry(cour[cour$test, ]),  border = col_test,  col = adjustcolor(col_test, 0.55),
       lwd = 1.6, add = TRUE)
  title(sprintf("%s : %d couronnes d'entraînement, %d de test spatial (blocs du pli %d)", s, pli_test,
                sum(!cour$test), sum(cour$test)), cex.main = 0.9, font.main = 1)
  legend("bottomleft", bg = "white", cex = 0.7,
         legend = c("Couronne d'entraînement", "Couronne de test", sprintf("Bloc de test = pli %d (100 m)", pli_test), "Damier de blocs de 100 m"),
         fill = c(adjustcolor(col_train, 0.35), adjustcolor(col_test, 0.55), adjustcolor(col_test, 0.18), "grey60"),
         border = c(col_train, col_test, col_test, "white"))
  # barre d'échelle de 100 m
  xb <- emprise[["xmax"]] - 140; yb <- emprise[["ymin"]] + 30
  segments(xb, yb, xb + 100, yb, lwd = 3); text(xb + 50, yb, "100 m", pos = 3, cex = 0.7)
  dev.off()
  cat(s, ":", if (a_fond) "carte avec fond" else "carte SANS fond (mosaïque introuvable)", "\n")
}
cat("Figures écrites dans", dir_out, "\n")
