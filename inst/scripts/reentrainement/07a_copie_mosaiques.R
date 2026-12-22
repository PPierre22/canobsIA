###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 7a : copier les mosaïques labellisées de WORK vers un disque externe
#
#   Auteur : PPierre22
#
#   NOTE (22/12) : la copie a été faite à la main dans D:/IA_train/RGB_mosaics
#   (bouamir/, mbalmayo/). Ce script n'est plus à lancer ; la liste ordonnée
#   mosaiques_a_traiter.csv est maintenant écrite par 07_parametres.R.
#
#   À lancer sur le réseau CIRAD, dans une session R à part (elle tourne pendant
#   que 07b_extraction.R calcule les features sur les mosaïques déjà copiées).
#
#   - Seules les mosaïques qui ont des labels sont copiées (149 : 78 Mbalmayo,
#     71 Bouamir), environ 4,2 Go chacune, soit environ 630 Go.
#   - Ordre de copie « étalé » : on alterne les sites et on balaie toute la
#     période (dates éloignées d'abord). Si le temps manque, ce qui est copié
#     couvre déjà toutes les saisons et toutes les années.
#   - Chaque fichier est copié sous un nom provisoire (.part) puis renommé quand
#     la taille est vérifiée : l'extraction ne voit jamais un fichier incomplet.
#   - Reprise : relancer le script saute ce qui est déjà copié.
#
###############################################################################

# ── 0. Chemins à adapter ─────────────────────────────────────────────────────

file_couples <- "D:/IA_train/couples_couronne_date.csv"
dir_work <- c(Bouamir  = "Z:/shared/PhenOBS_Africa/Bouamir/Mosa_rect_vMarch2025",
              Mbalmayo = "Z:/shared/PhenOBS_Africa/Mbalmayo/Mosa_rect_Oct2025")
dir_disque <- "E:/mosaiques"          # disque externe (environ 650 Go libres)

if (exists("cia_paths")) for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])

# ── 1. Liste des mosaïques labellisées, dans un ordre étalé ──────────────────

couples <- read.csv(file_couples)
mosa <- unique(couples[, c("site", "fichier")])
mosa$date <- as.Date(substr(mosa$fichier, 1, 8), "%Y%m%d")

# Ordre étalé par site : on prend la première date, puis à chaque fois la date la
# plus éloignée de toutes celles déjà prises (couverture maximale de la période).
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
mosa <- mosa[order(mosa$rang, mosa$site), ]   # alterne les sites
write.csv(mosa, file.path(dirname(file_couples), "mosaiques_a_traiter.csv"), row.names = FALSE)
cat(nrow(mosa), "mosaïques à copier\n")

# ── 2. Copie, avec vérification de taille et reprise ─────────────────────────

for (s in unique(mosa$site)) dir.create(file.path(dir_disque, s), recursive = TRUE, showWarnings = FALSE)
t_debut <- Sys.time(); copie_go <- 0
for (i in seq_len(nrow(mosa))) {
  src <- file.path(dir_work[[mosa$site[i]]], mosa$fichier[i])
  dst <- file.path(dir_disque, mosa$site[i], mosa$fichier[i])
  if (file.exists(dst) && file.size(dst) == file.size(src)) next
  tmp <- paste0(dst, ".part")
  t0 <- Sys.time()
  ok <- file.copy(src, tmp, overwrite = TRUE)
  if (ok && file.size(tmp) == file.size(src)) {
    file.rename(tmp, dst)
    copie_go <- copie_go + file.size(dst) / 1e9
    cat(sprintf("%3d/%d %s  %.1f Go en %.1f min  (total %.0f Go, %.1f h)\n", i, nrow(mosa), mosa$fichier[i],
                file.size(dst) / 1e9, as.numeric(difftime(Sys.time(), t0, units = "mins")), copie_go,
                as.numeric(difftime(Sys.time(), t_debut, units = "hours"))))
  } else {
    cat("ÉCHEC de copie :", mosa$fichier[i], "\n"); unlink(tmp)
  }
}
cat("Copie terminée.\n")
