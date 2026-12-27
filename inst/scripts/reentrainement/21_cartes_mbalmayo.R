# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
# 21_cartes_mbalmayo.R : cartes de phénophases de tout l'observatoire de Mbalmayo, décembre 2024 à mai 2025
#
# Sorties (une par date) : <mosaïque>_pheno.tif, 3 bandes P_L, P_D, P_F (probabilité x 254, 255 = nodata), 0,8 m.
# Dans QGIS : bandes 1-2-3 en rouge-vert-bleu donne L en rouge, D en vert, F en bleu ; ou une seule bande en
# pseudo-couleurs (0 à 254) pour voir une probabilité.
#
# Le modèle lit chaque date avec les 2 images d'avant et les 2 d'après : on ajoute donc 2 dates avant décembre
# (novembre 2024) et 2 après mai (juin 2025), pour que les dates de décembre et de mai aient leur fenêtre complète.
# Leurs cartes sont faites aussi (à ignorer, ou à regarder avec prudence : fenêtre incomplète).
#
# Durée estimée sur le laptop (RTX 2000 Ada) : environ 10 min par date pour la passe 1 (DINOv3 sur ~300 ha),
# soit ~2 h 30 à 3 h pour 16 dates, puis quelques minutes pour la passe 2. Extrapolé du test de 200 m x 200 m
# (script 20) : à confirmer. On peut arrêter et relancer : les dates déjà faites sont gardées.
# Disque : ~10 Go de fichiers intermédiaires (passe 1, gardés pour pouvoir refaire la passe 2 avec un masque),
# ~15 Mo par carte.
# Auteur : PPierre22
# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
setwd("C:/R_projects/canobsIA_trainData")
library(canobsIA)
stopifnot(packageVersion("canobsIA") >= "0.3.2")

dir_mosa <- "D:/IA_train/RGB_mosaics/mbalmayo"
dir_out  <- "D:/IA_train/cartes_pheno_Mbalmayo"
MASQUE   <- NULL      # plus tard : "D:/.../masque_fleuve_Mbalmayo.tif"
VAL_MASQ <- 1         # valeur(s) du masque à exclure (NULL : exclure les NA du masque)

mos <- cia_list_mosaics(dir_mosa)
mos <- mos[mos$date >= "2024-11-01" & mos$date <= "2025-06-30", ]
print(mos[, c("name", "date", "width", "height")])
message(nrow(mos), " mosaïques (dont 2 avant décembre et 2 après mai, pour les fenêtres)")

t0 <- Sys.time()
cartes <- cia_pheno_maps(mos$path, dir_out, keep_work = TRUE, mask = MASQUE, mask_value = VAL_MASQ)
print(cartes$pass2)
message("Fini en ", round(difftime(Sys.time(), t0, units = "hours"), 2), " h. Cartes dans ", dir_out)
write.csv(cartes$pass1, file.path(dir_out, "temps_passe1.csv"), row.names = FALSE)

# Plus tard, avec le masque du fleuve : refaire seulement la passe 2 (quelques minutes), en relançant
# avec MASQUE renseigné et :
#   cia_pheno_maps(mos$path, dir_out, step = "maps", keep_work = TRUE, mask = MASQUE, mask_value = VAL_MASQ,
#                  overwrite = TRUE)
