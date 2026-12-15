# =====================================================================================================================
# Données d'entraînement : features DINOv2 / DINOv3 de pixels fixes de couronnes, sur des séries de mosaïques
# =====================================================================================================================
# Chaque étape est séparée et produit un fichier que l'on peut vérifier (QGIS, tableau) avant de passer à la suivante.
# Les étapes 1 à 3 sont rapides et se refont à volonté. L'étape 4 est le calcul long : ses paramètres sont figés
# (run.json) et elle reprend là où elle s'est arrêtée si on la relance.
#
# Copier ce script (system.file("scripts", "donnees_entrainement.R", package = "canobsIA")) et adapter les chemins.

library(canobsIA)

# --- Chemins ---------------------------------------------------------------------------------------------------------
work      <- "//serveur/WORK/canobs"                         # mosaïques : restent sur le serveur
couronnes <- "D:/canobsIA/couronnes/Bouamir_crowns_2025_03_03.gpkg"
sortie    <- "D:/canobsIA/entrainement"                      # points, Parquet, journaux
cache     <- "D:/canobsIA/cache"                             # copie locale temporaire d'UNE mosaïque à la fois
dir.create(sortie, recursive = TRUE, showWarnings = FALSE)


# =====================================================================================================================
# 1. Choisir les mosaïques (lecture des en-têtes seulement : rien n'est copié)
# =====================================================================================================================
mos <- cia_list_mosaics(file.path(work, "Bouamir/ORTHO_aligned"), pattern = "ORTHO_aligned", from = "2024-01-01")
table(format(mos$date, "%Y-%m"))            # nombre de dates par mois
unique(mos$res_m); unique(mos$crs)          # même résolution (5 cm) et même CRS pour toutes les dates ?
unique(mos[, c("grid_dx", "grid_dy")])      # une seule ligne = toutes les dates sur la même grille de pixels
sum(mos$gb)                                 # volume total lu (Go)

# exclure ici les dates inutilisables (nuages, mosaïque incomplète...), par exemple :
# mos <- mos[!mos$date %in% as.Date(c("2024-03-12")), ]
write.csv(mos, file.path(sortie, "mosaiques.csv"), row.names = FALSE)    # la liste traitée, gardée avec les résultats


# =====================================================================================================================
# 2. Choisir et stratifier les couronnes
# =====================================================================================================================
cr <- cia_crowns_table(couronnes, min_dist_edge = 2)   # attributs + surface, et surface après un buffer intérieur de 2 m
nrow(cr)
summary(cr$area_m2)

# 2a. filtres (ceux de l'article : 5 à 2500 m², et au moins quelques m² après le buffer de 2 m)
cr <- cr[cr$area_m2 >= 5 & cr$area_m2 <= 2500 & cr$area_inner_m2 >= 5, ]
# couronnes sans espèce : à garder ou non
# cr <- cr[!is.na(cr$tx_sp_lvl), ]

# 2b. stratification. Le déséquilibre feuillé / défeuillé (> 90 % / < 10 %) se règle sur une variable connue AVANT
# l'extraction. Le fichier de couronnes n'a pas de statut par date : il faut une variable par couronne, par exemple
#   - le caractère décidu de l'espèce (liste à établir, ou tirée de l'article : PC1 de la phénologie par espèce) ;
#   - la probabilité de défeuillaison prédite par l'ancien modèle (P(Leaf) minimale sur les dates).
# Exemple (colonne à créer) :
# cr$decidu <- cr$tx_sp_lvl %in% c("Terminalia superba", "Ceiba pentandra", "Triplochiton scleroxylon")
# sel <- cia_stratify(cr, by = c("tx_sp_lvl", "decidu"), n = 30)
#
# Ici : toutes les espèces, au plus 30 couronnes par espèce (les espèces rares sont prises en entier)
sel <- cia_stratify(cr, by = "tx_sp_lvl", n = 30, seed = 1)
nrow(sel)
head(attr(sel, "strata"), 20)               # disponible / retenu par espèce
write.csv(attr(sel, "strata"), file.path(sortie, "strates.csv"), row.names = FALSE)


# =====================================================================================================================
# 3. Tirer les pixels une fois pour toutes (les mêmes à toutes les dates)
# =====================================================================================================================
# Points sur une grille de 1 m (plus grande que les cellules de 0,7 / 0,8 m : deux points ne tombent jamais dans la
# même cellule), à au moins 2 m du bord, 20 points au plus par couronne. Le tirage ne dépend que de seed et de
# l'identifiant de la couronne. Ouvrir le fichier dans QGIS sur une mosaïque pour vérifier.
pts <- cia_sample_pixels(couronnes, file.path(sortie, "points.gpkg"), id_col = "id", ids = sel$id,
                         spacing = 1, min_dist_edge = 2, n_per_crown = 20, seed = 1,
                         keep_cols = c("tx_sp_lvl", "tax_gen", "tax_fam"))
str(pts)                                    # couronnes retenues, trop petites, nombre de points


# =====================================================================================================================
# 4. Extraction (calcul long, une machine avec GPU)
# =====================================================================================================================
# Chaque mosaïque est copiée dans `cache`, traitée par tous les backbones, puis effacée. Aucune carte de features n'est
# écrite. Relancer la même commande après une interruption : ce qui est fait est sauté.
# Choix issu de cia_compare() sur Bouamir (15/12/2026) : DINOv2-S (référence de l'article), DINOv2-S à registres et
# DINOv3-S, au pas par défaut. DINOv3-L satellite (2,3 h / mosaïque) et PlantNet : sur un sous-ensemble de dates
# d'abord (autre out_dir), étendus seulement s'ils prédisent mieux. Essai sur 2 mosaïques (mos$path[1:2]) avant tout.
res <- cia_extract(mos$path, file.path(sortie, "points.gpkg"), out_dir = file.path(sortie, "features"),
                   id_col = "point_id", keep_cols = c("id", "tx_sp_lvl"),
                   backbones = c("dinov2_vits14", "dinov2_vits14_reg4", "dinov3_vits16"),
                   stride = NULL,            # défaut de chaque modèle : 126 px (DINOv2), 128 px (DINOv3)
                   resolution = 0.05, precision = "fp16",
                   dtype = "float32",        # valeurs DINOv3 petites (±1) : float32 plutôt que int16, volume faible
                   cache_dir = cache)
cia_extract_status(file.path(sortie, "features"))    # état : fait / erreur, durées, tailles (aussi pendant le calcul)


# =====================================================================================================================
# 5. Lecture et filtrage des pixels
# =====================================================================================================================
d <- cia_read_crowns(file.path(sortie, "features", "dinov2_vits14"))   # features en valeurs réelles (int16 x échelle)
attr(d, "canobsia")$stride                                             # paramètres du run
d$lum <- (d$R + d$G + d$B) / 3

# 5a. cellules incomplètes (bord de mosaïque, trous) : la cellule entière doit avoir des données
d <- d[d$valid_frac == 1, ]

# 5b. ombres et surexpositions, par date (seuils à regarder sur l'histogramme : hist(d$lum, 100))
q <- tapply(d$lum, d$date, quantile, probs = c(0.02, 0.995))
bornes <- do.call(rbind, q)
d <- d[d$lum >= bornes[as.character(d$date), 1] & d$lum <= bornes[as.character(d$date), 2], ]

# 5c. pixels atypiques dans leur couronne à une date (liane, trouée, couronne voisine) : écart robuste de la
# luminosité à la médiane de la couronne, en MAD
grp <- paste(d$id, d$date)
med <- ave(d$lum, grp, FUN = median)
mad_ <- ave(d$lum, grp, FUN = function(v) mad(v, constant = 1.4826))
d <- d[is.na(mad_) | mad_ == 0 | abs(d$lum - med) / mad_ <= 3.5, ]

# 5d. couronnes x dates avec trop peu de pixels restants (5 dans l'article)
n <- ave(d$lum, paste(d$id, d$date), FUN = length)
d <- d[n >= 5, ]

# 5e. séries temporelles par pixel : nombre de dates par point
summary(as.vector(table(d$point_id)))

saveRDS(d, file.path(sortie, "donnees_dinov2_vits14_filtrees.rds"))
# Ensuite : jointure avec les étiquettes (statut feuillé par point ou couronne et par date), puis régression logistique
# L2 avec validation croisée groupée par date (temporelle), par bloc spatial (spatiale) ou les deux.
