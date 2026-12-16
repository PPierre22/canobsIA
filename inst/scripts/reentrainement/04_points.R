###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 4 : tirage des points dans les couronnes labellisées
#
#   Auteur : PPierre22
#
#   Entrées : couronnes_plis.csv (étape 3), GeoPackages des couronnes.
#   Sorties : (dans dir_out)
#     - couronnes_<site>.gpkg : les couronnes labellisées, en UTM (mètres)
#     - points_<site>.gpkg    : les points tirés, à ouvrir dans QGIS sur une mosaïque
#     - bilan_points.csv      : nombre de points par couronne
#
#   Les points sont tirés une fois pour toutes : grille de 1 m, à au moins 2 m du
#   bord de la couronne, au plus 20 par couronne. Le tirage ne dépend que de la
#   graine et de l'identifiant de la couronne.
#   On garde aussi les petites couronnes (min_points = 1), pour ne perdre aucun
#   label D ; le filtre sur le nombre de points se fera à la compilation.
#
###############################################################################

library(dplyr)
library(sf)
library(canobsIA)

# ── 0. Chemins et réglages à adapter ─────────────────────────────────────────

dir_out <- "D:/R_projects/canobsIA_trainData/sorties"
gpkg <- c(Mbalmayo = "D:/R_projects/canobsIA_trainData/Mbalmayo_crowns_2024_04_05.gpkg",
          Bouamir  = "D:/R_projects/canobsIA_trainData/Bouamir_crowns_2025_03_03.gpkg")

spacing       <- 1     # pas de la grille de points, en m (>= taille d'une cellule de features, 0,7-0,8 m)
min_dist_edge <- 2     # distance minimale au bord de la couronne, en m
n_per_crown   <- 20    # nombre maximal de points par couronne
graine        <- 1

if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])

couronnes_plis <- read.csv(file.path(dir_out, "couronnes_plis.csv"), colClasses = c(id = "character"))

# ── 1. Couronnes labellisées de chaque site, en mètres ───────────────────────

for (site in names(gpkg)) {
  cp <- couronnes_plis[couronnes_plis$site == site, ]
  g <- st_read(gpkg[[site]], quiet = TRUE)
  g$id <- as.integer(g$id)
  g <- g[as.character(g$id) %in% cp$id, c("id", "tx_sp_lvl")]
  # même CRS que celui de l'étape 3 (UTM de la zone du site)
  g <- st_make_valid(st_transform(g, unique(cp$crs)))
  g <- left_join(g, cp[, c("id", "bloc", "pli_spatial")] %>% mutate(id = as.integer(id)), by = "id")
  g$site <- site
  f <- file.path(dir_out, paste0("couronnes_", site, ".gpkg"))
  st_write(g, f, delete_dsn = TRUE, quiet = TRUE)
  message(site, " : ", nrow(g), " couronnes écrites dans ", f)
}

# ── 2. Tirage des points ─────────────────────────────────────────────────────

for (site in names(gpkg)) {
  cia_sample_pixels(crowns      = file.path(dir_out, paste0("couronnes_", site, ".gpkg")),
                    out_file    = file.path(dir_out, paste0("points_", site, ".gpkg")),
                    id_col      = "id",
                    spacing     = spacing, min_dist_edge = min_dist_edge,
                    n_per_crown = n_per_crown, min_points = 1, seed = graine,
                    keep_cols   = c("site", "tx_sp_lvl", "pli_spatial"),
                    overwrite   = TRUE)
}

# ── 3. Bilan : points par couronne, couronnes sans point ─────────────────────

bilan <- bind_rows(lapply(names(gpkg), function(site) {
  p <- st_drop_geometry(st_read(file.path(dir_out, paste0("points_", site, ".gpkg")), quiet = TRUE))
  ids <- couronnes_plis$id[couronnes_plis$site == site]
  n <- table(factor(as.character(p$id), levels = ids))
  data.frame(site = site, id = ids, n_points = as.integer(n))
}))
write.csv(bilan, file.path(dir_out, "bilan_points.csv"), row.names = FALSE)

print(bilan %>% group_by(site) %>%
        summarise(couronnes = n(), points = sum(n_points),
                  sans_point = sum(n_points == 0), moins_de_5 = sum(n_points < 5),
                  a_20 = sum(n_points == n_per_crown), .groups = "drop"))
