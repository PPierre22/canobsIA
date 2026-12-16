###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 3 : plis de validation (spatiaux et temporels)
#
#   Auteur : PPierre22
#
#   Entrées : labels_long.csv (étape 1), GeoPackages des couronnes, liste des
#             mosaïques (comme à l'étape 2).
#   Sorties : (dans dir_out)
#     - couronnes_plis.csv         : une ligne par couronne labellisée : site, id,
#                                    espèce, centroïde, bloc, pli spatial
#     - couples_couronne_date.csv  : une ligne par couple couronne x date avec une
#                                    mosaïque : labels (brut, simplifié, pur),
#                                    mosaïque, pli spatial, pli temporel (année)
#     - bilan_plis.csv             : effectifs L / D / F et espèces avec D par pli
#
#   Principe (voir la note de stratégie) :
#     - validation croisée par blocs : chaque pli sert de test à son tour ;
#     - pli spatial : damier de blocs carrés (taille_bloc m), numérotés de 1 à 5 de
#       façon que deux blocs voisins (côté ou coin) n'aient jamais le même pli ;
#     - pli temporel : l'année de la date de label (2022, trop courte, ne sert
#       qu'à l'entraînement) ;
#     - une couronne est entière dans un seul pli spatial.
#   Rien n'est retiré ici : on garde tous les couples, labels purs ou non.
#
###############################################################################

library(dplyr)
library(sf)

# ── 0. Chemins et réglages à adapter ─────────────────────────────────────────

dir_out <- "D:/R_projects/canobsIA_trainData/sorties"
gpkg <- c(Mbalmayo = "D:/R_projects/canobsIA_trainData/Mbalmayo_crowns_2024_04_05.gpkg",
          Bouamir  = "D:/R_projects/canobsIA_trainData/Bouamir_crowns_2025_03_03.gpkg")
dir_mosa <- c(Bouamir  = "Z:/shared/PhenOBS_Africa/Bouamir/Mosa_rect_vMarch2025",
              Mbalmayo = "Z:/shared/PhenOBS_Africa/Mbalmayo/Mosa_rect_Oct2025")
file_mosa_list <- "D:/R_projects/canobsIA_trainData/mosaiques_disponibles.csv"

taille_bloc <- 100        # côté des blocs du damier, en m
n_plis      <- 5          # nombre de plis spatiaux
annees_test <- c(2023, 2024, 2025)   # années utilisées comme pli temporel

# CRS en mètres de la zone UTM nord d'une couche en longitude/latitude
# (Mbalmayo, vers 11,5° E : zone 32N, EPSG:32632 ; Bouamir est déjà en EPSG:32633)
utm_epsg <- function(g) {
  lon <- mean(st_bbox(g)[c("xmin", "xmax")])
  32600 + floor((lon + 180) / 6) + 1
}

if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])

# ── 1. Labels et mosaïques ───────────────────────────────────────────────────

labels <- read.csv(file.path(dir_out, "labels_long.csv"), colClasses = c(id = "character"))
labels$date <- as.Date(labels$date)

if (all(dir.exists(dir_mosa))) {
  mosa <- bind_rows(lapply(names(dir_mosa), function(site)
    data.frame(site = site, fichier = list.files(dir_mosa[[site]], pattern = "\\.tif$"))))
} else {
  mosa <- read.csv(file_mosa_list)
}
mosa <- mosa %>% mutate(date = as.Date(substr(fichier, 1, 8), "%Y%m%d")) %>% filter(!is.na(date))

# Les labels sont faits sur les mosaïques : on garde les dates qui ont une
# mosaïque du même jour. Les autres (mosaïques corrompues) sont écartées.
n_avant <- nrow(labels)
couples <- inner_join(labels, select(mosa, site, date, fichier), by = c("site", "date"))
message("Couples sans mosaïque du même jour, écartés : ", n_avant - nrow(couples))
print(couples %>% anti_join(x = distinct(labels, site, date), y = mosa, by = c("site", "date")))

# ── 2. Couronnes labellisées : centroïde et pli spatial ──────────────────────

# Numérotation en damier : (i + 2 j) modulo 5 donne un pli différent à chacun
# des 8 voisins d'un bloc (côtés et coins).
pli_damier <- function(i, j, n = n_plis) ((i + 2 * j) %% n) + 1

couronnes <- bind_rows(lapply(names(gpkg), function(site) {
  ids <- unique(couples$id[couples$site == site])
  g <- st_read(gpkg[[site]], quiet = TRUE)
  g <- g[as.character(as.integer(g$id)) %in% ids, ]
  # Mbalmayo est en longitude/latitude : on passe en UTM (mètres)
  if (st_is_longlat(g)) g <- st_transform(g, utm_epsg(g))
  g <- st_make_valid(g)
  xy <- st_coordinates(st_point_on_surface(st_geometry(g)))
  data.frame(site = site, id = as.character(as.integer(g$id)), tx_sp_lvl = g$tx_sp_lvl,
             surface_m2 = round(as.numeric(st_area(g)), 1), x = xy[, 1], y = xy[, 2],
             crs = st_crs(g)$epsg)
})) %>%
  group_by(site) %>%
  mutate(bloc_i = floor((x - min(x)) / taille_bloc),
         bloc_j = floor((y - min(y)) / taille_bloc)) %>%
  ungroup() %>%
  mutate(bloc = paste(site, bloc_i, bloc_j, sep = "_"),
         pli_spatial = pli_damier(bloc_i, bloc_j))

manquantes <- setdiff(paste(couples$site, couples$id), paste(couronnes$site, couronnes$id))
if (length(manquantes)) message("Couronnes labellisées absentes du GeoPackage (écartées) : ",
                                paste(manquantes, collapse = ", "))
write.csv(couronnes, file.path(dir_out, "couronnes_plis.csv"), row.names = FALSE)

# ── 3. Table des couples avec plis ───────────────────────────────────────────

couples <- couples %>%
  inner_join(select(couronnes, site, id, tx_sp_lvl, surface_m2, bloc, pli_spatial), by = c("site", "id")) %>%
  mutate(espece = coalesce(tx_sp_lvl, species),
         annee = as.integer(format(date, "%Y")),
         pli_temporel = ifelse(annee %in% annees_test, annee, NA_integer_)) %>%
  select(site, id, espece, sp_check, surface_m2, date, fichier, label_raw, PPfoliar,
         PPuncertainty, desynchr, label_pur, bloc, pli_spatial, annee, pli_temporel)

write.csv(couples, file.path(dir_out, "couples_couronne_date.csv"), row.names = FALSE)

# ── 4. Bilan : chaque pli doit avoir des D de plusieurs espèces ─────────────

bilan_spatial <- couples %>% filter(!is.na(label_pur)) %>%
  group_by(site, pli = paste("spatial", pli_spatial)) %>%
  summarise(couronnes = n_distinct(id), blocs = n_distinct(bloc),
            L = sum(label_pur == "L"), D = sum(label_pur == "D"), F = sum(label_pur == "F"),
            especes_avec_D = n_distinct(espece[label_pur == "D"]), .groups = "drop")
bilan_temporel <- couples %>% filter(!is.na(label_pur)) %>%
  group_by(site, pli = paste("annee", annee)) %>%
  summarise(couronnes = n_distinct(id), blocs = n_distinct(bloc),
            L = sum(label_pur == "L"), D = sum(label_pur == "D"), F = sum(label_pur == "F"),
            especes_avec_D = n_distinct(espece[label_pur == "D"]), .groups = "drop")
bilan <- bind_rows(bilan_spatial, bilan_temporel)
write.csv(bilan, file.path(dir_out, "bilan_plis.csv"), row.names = FALSE)
print(as.data.frame(bilan))

# Contrôle visuel facultatif : couronnes colorées par pli spatial
# plot(couronnes$x, couronnes$y, col = couronnes$pli_spatial, pch = 16, asp = 1)
