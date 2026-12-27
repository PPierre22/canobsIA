# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
# 20_test_gpu_pheno.R : premier test des fonctions de phénophases du package sur le laptop (GPU)
#
# Ce que fait le script, sur une petite zone de Bouamir (200 m x 200 m) et 9 dates consécutives :
#   1. découpe les 9 mosaïques autour des couronnes (cia_crop_mosaic) ;
#   2. cia_pheno_crowns()            : labels par couronne x date -> Excel comme le fichier des labels de référence ;
#   3. cia_pheno_maps()              : cartes de probabilités L / D / F à 0,8 m (une par date) ;
#   4. cia_pheno_crowns_from_maps()  : labels par couronne recalculés depuis les cartes ;
#   5. compare les labels prédits aux labels de référence (F1, à titre indicatif : petite zone) ;
#   6. écrit les temps de calcul de chaque étape -> temps_test_gpu.csv.
#   Option : FAIRE_FIN <- TRUE refait les cartes à 0,4 m (4 fois plus long pour l'étape 3).
#
# Avant : installer la version 0.3.0 du package (branche « reentrainement »), puis cia_setup() si demandé.
# Durée attendue : quelques minutes avec le GPU (l'étape 2 et l'étape 3 calculent DINOv3 sur les 9 mosaïques).
# Auteur : PPierre22
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
setwd("C:/R_projects/canobsIA_trainData")
library(canobsIA)

base      <- "D:/IA_train"                                   # comme dans 07_parametres.R
dir_mosa  <- file.path(base, "RGB_mosaics", "bouamir")
f_crowns  <- file.path(base, "couronnes_Bouamir.gpkg")
dir_test  <- "C:/R_projects/canobsIA_tmp/test_gpu_pheno"
n_dates   <- 9                                               # au moins 5 (2 avant, 2 après)
taille_px <- 4000                                            # 4000 px à 5 cm = 200 m
FAIRE_FIN <- FALSE

dir.create(dir_test, recursive = TRUE, showWarnings = FALSE)
# test complet à chaque lancement : on efface les sorties d'un lancement précédent (le gpkg des couronnes est
# réécrit, et une extraction faite avec un autre gpkg est refusée par le package)
unlink(file.path(dir_test, c("pheno_couronnes_features", "cartes", "cartes_fines")), recursive = TRUE)
temps <- data.frame(etape = character(), secondes = numeric())
chrono <- function(etape, expr) {
   t0 <- Sys.time(); res <- force(expr)
   s <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
   temps[nrow(temps) + 1, ] <<- list(etape, round(s, 1))
   message(sprintf("%-40s %8.1f s", etape, s)); invisible(res)
}

print(cia_info())                                            # le GPU est-il vu ? (device = cuda)
print(cia_models())

# 1. Mosaïques : les n_dates premières de Bouamir, découpées au centre des couronnes ─────────────────────────
mos <- cia_list_mosaics(dir_mosa)
mos <- mos[order(mos$date), ][seq_len(n_dates), ]
print(mos[, c("name", "date", "res_m")])
cr  <- sf::st_read(f_crowns, quiet = TRUE)
cr  <- sf::st_transform(cr, mos$crs[1])
bb  <- sf::st_bbox(cr); xc <- mean(bb[c("xmin", "xmax")]); yc <- mean(bb[c("ymin", "ymax")])
dir_crop <- file.path(dir_test, "mosaiques")
dir.create(dir_crop, showWarnings = FALSE)
chrono("1. découpe des mosaïques", for (p in mos$path) {
   cia_crop_mosaic(p, file.path(dir_crop, sub("\\.tif$", "_crop.tif", basename(p))), size = taille_px,
                   x = xc, y = yc, overwrite = TRUE)
})
# couronnes entièrement dans la zone découpée
demi <- taille_px * mos$res_m[1] / 2
zone <- sf::st_as_sfc(sf::st_bbox(c(xmin = xc - demi, ymin = yc - demi, xmax = xc + demi, ymax = yc + demi),
                                  crs = sf::st_crs(cr)))
cr_zone <- cr[sf::st_within(cr, zone, sparse = FALSE)[, 1], ]
f_crz <- file.path(dir_test, "couronnes_zone.gpkg")
sf::st_write(cr_zone, f_crz, delete_dsn = TRUE, quiet = TRUE)
message(nrow(cr_zone), " couronnes dans la zone de test")

# 2. Labels par couronne ─────────────────────────────────────────────────────────────────────────────────────
p_cr <- chrono("2. cia_pheno_crowns", cia_pheno_crowns(dir_crop, f_crz, file.path(dir_test, "pheno_couronnes.xlsx"),
                                                       id_col = "id", keep_cols = "tx_sp_lvl", overwrite = TRUE))

# 3. Cartes (0,8 m), puis 3b. en option à 0,4 m ──────────────────────────────────────────────────────────────
cartes <- chrono("3. cia_pheno_maps (0,8 m)", cia_pheno_maps(dir_crop, file.path(dir_test, "cartes"), overwrite = TRUE))
print(cartes$pass2)
if (FAIRE_FIN)
   chrono("3b. cia_pheno_maps (0,4 m)", cia_pheno_maps(dir_crop, file.path(dir_test, "cartes_fines"), fine = TRUE,
                                                       overwrite = TRUE))

# 4. Labels par couronne depuis les cartes ───────────────────────────────────────────────────────────────────
p_cm <- chrono("4. cia_pheno_crowns_from_maps",
               cia_pheno_crowns_from_maps(file.path(dir_test, "cartes"), f_crz,
                                          file.path(dir_test, "pheno_couronnes_depuis_cartes.csv"),
                                          id_col = "id", overwrite = TRUE))

# 5. Comparaison aux labels de référence (codes PPfoliar : L, D, F, D-L) ──────────────────────────────────────
ref <- read.csv(file.path(base, "couples_couronne_date.csv"), stringsAsFactors = FALSE)
ref <- ref[ref$site == "Bouamir", ]
ref$ref <- c(L = "L", D = "D", F = "F", "D-L" = "DL")[ref$PPfoliar]
ref$id <- as.character(ref$id); ref$date <- as.character(as.Date(ref$date))
f1 <- function(y, p, c) { tp <- sum(y == c & p == c); 2 * tp / max(2 * tp + sum(y != c & p == c) + sum(y == c & p != c), 1) }
compare <- function(p, nom) {
   p$id <- as.character(p$id); p$date <- as.character(as.Date(p$date))
   m <- merge(p[, c("id", "date", "label")], ref[!is.na(ref$ref), c("id", "date", "ref")], by = c("id", "date"))
   data.frame(sortie = nom, n = nrow(m), F1_D = f1(m$ref, m$label, "D"), F1_F = f1(m$ref, m$label, "F"),
              F1_DL = f1(m$ref, m$label, "DL"))
}
cmp <- rbind(compare(p_cr, "cia_pheno_crowns"), compare(p_cm, "cia_pheno_crowns_from_maps"))
print(cmp, digits = 3)
write.csv(cmp, file.path(dir_test, "comparaison_labels_reference.csv"), row.names = FALSE)

# 6. Temps ───────────────────────────────────────────────────────────────────────────────────────────────────
temps$n_mosaiques <- n_dates; temps$zone_m <- taille_px * mos$res_m[1]; temps$n_couronnes <- nrow(cr_zone)
print(temps)
write.csv(temps, file.path(dir_test, "temps_test_gpu.csv"), row.names = FALSE)
message("Fini. Résultats dans ", dir_test, " : envoie-moi temps_test_gpu.csv et comparaison_labels_reference.csv")
