###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 2 : topo des labels et des couronnes (Mbalmayo, Bouamir)
#
#   Auteur : PPierre22
#
#   Entrées : labels_long.csv (étape 1), GeoPackages des couronnes, liste des
#             mosaïques disponibles sur WORK.
#   Sorties : (dans dir_out)
#     - topo_sites.csv         : chiffres clés par site
#     - topo_especes.csv       : par site x espèce, couronnes et couples L / D / F
#     - topo_dates.csv         : par site x date de label, effectifs et mosaïque associée
#     - topo_couronnes.csv     : par couronne, nombre de dates L / D / F
#     - couples_purs.csv       : la table de travail pour l'étape 3 (un couple
#                                couronne x date au label pur, avec la mosaïque associée)
#     - topo_saisonnalite.png  : part des couronnes défeuillées (D) et en flush (F) par date
#
###############################################################################

library(dplyr)
library(tidyr)
library(ggplot2)

# ── 0. Chemins à adapter ─────────────────────────────────────────────────────

dir_out <- "D:/R_projects/canobsIA_trainData/sorties"
gpkg <- c(Mbalmayo = "D:/R_projects/canobsIA_trainData/Mbalmayo_crowns_2024_04_05.gpkg",
          Bouamir  = "D:/R_projects/canobsIA_trainData/Bouamir_crowns_2025_03_03.gpkg")
dir_mosa <- c(Bouamir  = "Z:/shared/PhenOBS_Africa/Bouamir/Mosa_rect_vMarch2025",
              Mbalmayo = "Z:/shared/PhenOBS_Africa/Mbalmayo/Mosa_rect_Oct2025")
# Si WORK n'est pas accessible : un CSV (colonnes site, fichier) listant les mosaïques
file_mosa_list <- "D:/R_projects/canobsIA_trainData/mosaiques_disponibles.csv"
max_ecart_jours <- 3   # écart max entre date de label et date de mosaïque

if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])

# ── 1. Labels de l'étape 1 ───────────────────────────────────────────────────

labels <- read.csv(file.path(dir_out, "labels_long.csv"), colClasses = c(id = "character"))
labels$date <- as.Date(labels$date)

# ── 2. Couronnes : attributs des GeoPackages (sans la géométrie) ─────────────

read_crowns_attr <- function(path) {
  if (requireNamespace("sf", quietly = TRUE)) {
    x <- sf::st_read(path, quiet = TRUE)
    # Mbalmayo est en longitude/latitude, avec quelques polygones invalides :
    # passage en UTM (mètres) puis réparation, avant le calcul des surfaces
    if (sf::st_is_longlat(x)) {
      lon <- mean(sf::st_bbox(x)[c("xmin", "xmax")])
      x <- sf::st_transform(x, 32600 + floor((lon + 180) / 6) + 1)
    }
    x <- sf::st_make_valid(x)
    x$surface_m2 <- as.numeric(sf::st_area(x))
    sf::st_drop_geometry(x)
  } else {                                     # secours sans sf : lecture SQLite directe
    con <- DBI::dbConnect(RSQLite::SQLite(), path); on.exit(DBI::dbDisconnect(con))
    tb <- DBI::dbGetQuery(con, "select table_name from gpkg_contents where data_type = 'features'")$table_name[1]
    x <- DBI::dbGetQuery(con, sprintf('select * from "%s"', tb)); x$geom <- NULL
    x$surface_m2 <- NA_real_
    x
  }
}

crowns <- bind_rows(lapply(names(gpkg), function(site) {
  read_crowns_attr(gpkg[[site]]) %>%
    transmute(site = site, id = as.character(as.integer(id)), tx_sp_lvl,
              phenology = if ("phenology" %in% names(.)) as.character(phenology) else NA_character_,
              surface_m2)
}))

# Contrôle de la jointure labels <-> couronnes
ids_lab <- distinct(labels, site, id, species)
jn <- left_join(ids_lab, crowns, by = c("site", "id"))
controle_jointure <- jn %>% group_by(site) %>%
  summarise(couronnes_labellisees = n(),
            absentes_du_gpkg = sum(is.na(tx_sp_lvl) & !paste(site, id) %in% paste(crowns$site, crowns$id)),
            espece_differente = sum(!is.na(tx_sp_lvl) & !is.na(species) & tx_sp_lvl != species),
            .groups = "drop")
print(controle_jointure)

# L'espèce et la phénologie de la littérature viennent du GeoPackage (référence)
labels <- labels %>%
  left_join(select(crowns, site, id, tx_sp_lvl, phenology, surface_m2), by = c("site", "id")) %>%
  mutate(espece = coalesce(tx_sp_lvl, species))

# ── 3. Mosaïques disponibles et date de mosaïque associée à chaque label ─────

if (all(dir.exists(dir_mosa))) {
  mosa <- bind_rows(lapply(names(dir_mosa), function(site) {
    f <- list.files(dir_mosa[[site]], pattern = "\\.tif$")
    data.frame(site = site, fichier = f)
  }))
} else {
  mosa <- read.csv(file_mosa_list)
}
mosa <- mosa %>%
  mutate(date_mosa = as.Date(substr(fichier, 1, 8), "%Y%m%d")) %>%
  filter(!is.na(date_mosa), date_mosa <= Sys.Date())     # écarte les fichiers datés « 9926... »

assoc <- labels %>% distinct(site, date) %>%
  rowwise() %>%
  mutate(date_mosa = {m <- mosa$date_mosa[mosa$site == site]; m[which.min(abs(m - date))]},
         ecart_jours = as.integer(abs(date_mosa - date))) %>%
  ungroup() %>%
  left_join(select(mosa, site, date_mosa, fichier), by = c("site", "date_mosa")) %>%
  mutate(mosaique_ok = ecart_jours <= max_ecart_jours)

labels <- left_join(labels, assoc, by = c("site", "date"))

# ── 4. Chiffres clés par site ────────────────────────────────────────────────

pur <- filter(labels, !is.na(label_pur))

topo_sites <- labels %>% group_by(site) %>%
  summarise(couronnes_labellisees = n_distinct(id),
            especes = n_distinct(espece),
            dates_label = n_distinct(date),
            premiere_date = min(date), derniere_date = max(date),
            couples_total = n(),
            couples_purs = sum(!is.na(label_pur)),
            L = sum(label_pur %in% "L"), D = sum(label_pur %in% "D"), F = sum(label_pur %in% "F"),
            couples_melanges = sum(is.na(label_pur)),
            dates_sans_mosaique = n_distinct(date[!mosaique_ok]),
            .groups = "drop") %>%
  mutate(pct_D = round(100 * D / couples_purs, 1), pct_F = round(100 * F / couples_purs, 1)) %>%
  left_join(
    pur %>% group_by(site, espece) %>% summarise(aD = any(label_pur == "D"), aF = any(label_pur == "F"), .groups = "drop") %>%
      group_by(site) %>% summarise(especes_avec_D = sum(aD), especes_avec_F = sum(aF), .groups = "drop"),
    by = "site") %>%
  left_join(
    pur %>% group_by(site, id) %>% summarise(aD = any(label_pur == "D"), .groups = "drop") %>%
      group_by(site) %>% summarise(couronnes_avec_D = sum(aD), .groups = "drop"),
    by = "site") %>%
  left_join(crowns %>% count(site, name = "couronnes_gpkg"), by = "site")

write.csv(topo_sites, file.path(dir_out, "topo_sites.csv"), row.names = FALSE)

# ── 5. Par espèce ────────────────────────────────────────────────────────────

topo_especes <- pur %>%
  group_by(site, espece) %>%
  summarise(phenology_litt = first(na.omit(phenology)),
            couronnes = n_distinct(id),
            couronnes_avec_D = n_distinct(id[label_pur == "D"]),
            couronnes_avec_F = n_distinct(id[label_pur == "F"]),
            L = sum(label_pur == "L"), D = sum(label_pur == "D"), F = sum(label_pur == "F"),
            .groups = "drop") %>%
  mutate(pct_D = round(100 * D / (L + D + F), 1)) %>%
  arrange(site, desc(D), desc(couronnes))

write.csv(topo_especes, file.path(dir_out, "topo_especes.csv"), row.names = FALSE)

# ── 6. Par date et par couronne ──────────────────────────────────────────────

topo_dates <- labels %>% group_by(site, date, date_mosa, ecart_jours, fichier) %>%
  summarise(couronnes = n(), L = sum(label_pur %in% "L"), D = sum(label_pur %in% "D"),
            F = sum(label_pur %in% "F"), melanges = sum(is.na(label_pur)), .groups = "drop") %>%
  arrange(site, date)
write.csv(topo_dates, file.path(dir_out, "topo_dates.csv"), row.names = FALSE)

topo_couronnes <- pur %>% group_by(site, id, espece, phenology) %>%
  summarise(dates = n(), L = sum(label_pur == "L"), D = sum(label_pur == "D"),
            F = sum(label_pur == "F"), .groups = "drop")
write.csv(topo_couronnes, file.path(dir_out, "topo_couronnes.csv"), row.names = FALSE)

# Table de travail pour l'étape 3 : couples purs ayant une mosaïque à moins de max_ecart_jours
couples_purs <- pur %>% filter(mosaique_ok) %>%
  select(site, id, espece, phenology, surface_m2, date, date_mosa, fichier, label_pur, sp_check)
write.csv(couples_purs, file.path(dir_out, "couples_purs.csv"), row.names = FALSE)

# ── 7. Figure : saisonnalité de D et F par site ──────────────────────────────

# Shows: Saisonnalité des labels : part des couronnes D et F (sur les labels purs) par date de vol, un panneau par site.
# Methods:
# 1. Labels de Pheno_diversity reformatés (étape 1), couronnes non utilisables et avec lianes exclues.
# 2. Seuls les labels purs (L, D ou F, certains, sans désynchronisme) sont comptés.
# 3. Pour chaque date de vol : part des couronnes labellisées D, et part labellisée F.
fig_dat <- topo_dates %>% mutate(n = L + D + F) %>% filter(n > 0) %>%
  transmute(site, date, `Défeuillé (D)` = 100 * D / n, `Flush (F)` = 100 * F / n) %>%
  pivot_longer(-c(site, date), names_to = "label", values_to = "pct")

p <- ggplot(fig_dat, aes(date, pct, colour = label, shape = label)) +
  geom_line(linewidth = 0.4) + geom_point(size = 1.2) +
  facet_wrap(~site, ncol = 1) +
  scale_colour_manual(values = c("Défeuillé (D)" = "#B2560E", "Flush (F)" = "#2C7FB8")) +
  scale_x_date(date_breaks = "6 months", date_labels = "%m/%Y") +
  labs(x = NULL, y = "Couronnes (% des labels purs)", colour = NULL, shape = NULL,
       title = "Défeuillaison et flush au fil des vols") +
  theme_classic(base_size = 9) +
  theme(legend.position = "top", legend.justification = "left",
        strip.background = element_blank(), strip.text = element_text(hjust = 0, face = "bold"),
        plot.title = element_text(size = 9), axis.text = element_text(size = 7))
ggsave(file.path(dir_out, "topo_saisonnalite.png"), p, width = 7.2, height = 4.2, dpi = 300)
graphics.off()

print(topo_sites)
