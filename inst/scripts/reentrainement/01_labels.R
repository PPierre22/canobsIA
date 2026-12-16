###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 1 : lire et nettoyer les labels phénologiques (Mbalmayo, Bouamir)
#
#   Auteur : PPierre22
#
#   Entrée  : labeling_files.xlsx (un onglet par site, une colonne par date de vol,
#             une ligne par couronne), base de données de Pheno_diversity.
#   Sortie  : labels_long.csv, une ligne par couronne x date labellisée, avec
#             le label simplifié (PPfoliar) et le label pur retenu (L, D, F).
#
#   Le reformatage reprend exactement reformat_tableOfLabels() de
#   Functions_2025_v13.R (Pheno_diversity). On lit seulement cette fonction dans
#   le fichier, pour ne pas charger les autres dépendances du fichier.
#
###############################################################################

library(dplyr)
library(tidyr)
library(readxl)
library(lubridate)   # is.Date(), utilisé par reformat_tableOfLabels()

# ── 0. Chemins à adapter ─────────────────────────────────────────────────────

path_xlsx      <- "D:/R_projects/canobsIA_trainData/labeling_files.xlsx"
path_functions <- "D:/R_projects/canobsIA_trainData/Functions_2025_v13.R"
dir_out        <- "D:/R_projects/canobsIA_trainData/sorties"
sites          <- c("Mbalmayo", "Bouamir")

if (exists("cia_paths")) {          # permet de surcharger les chemins sans éditer le script
  for (nm in names(cia_paths)) assign(nm, cia_paths[[nm]])
}
dir.create(dir_out, showWarnings = FALSE, recursive = TRUE)

# ── 1. Charger reformat_tableOfLabels() depuis le fichier de Pheno_diversity ──

exprs <- parse(path_functions, keep.source = FALSE)
is_fun <- vapply(exprs, function(e) {
  is.call(e) && as.character(e[[1]]) %in% c("=", "<-") &&
    identical(as.character(e[[2]]), "reformat_tableOfLabels")
}, logical(1))
stopifnot(sum(is_fun) == 1)
eval(exprs[[which(is_fun)]])

# ── 2. Lire un onglet et harmoniser les colonnes entre sites ─────────────────

is_date_col <- function(x) grepl("^\\d{4}_\\d{2}_\\d{2}", x)

read_site <- function(site) {
  # Tout en texte : certaines cellules contiennent "NA" écrit en toutes lettres
  d <- suppressMessages(read_xlsx(path_xlsx, sheet = site, col_types = "text",
                                  .name_repair = "unique_quiet"))

  # Noms harmonisés (Bouamir : sp, liane)
  d <- rename(d, any_of(c(species = "sp", Lianas = "liane", sp_check = "check_sp")))

  # Lignes vides en bas de l'onglet ; "NA" écrit en toutes lettres = vide ;
  # identifiants lus en texte ("5.0") remis en entiers ("5")
  d <- filter(d, !is.na(id))
  d[] <- lapply(d, function(x) replace(x, x %in% c("NA", ""), NA))
  d$id <- as.character(as.integer(as.numeric(d$id)))

  # Colonnes de date en double (ex. 2025_03_05 deux fois à Bouamir) :
  # on garde la première valeur non vide
  base <- sub("\\.\\.\\.\\d+$", "", names(d))
  for (b in unique(base[duplicated(base) & is_date_col(base)])) {
    cols <- which(base == b)
    d[[cols[1]]] <- do.call(coalesce, unname(as.list(d[cols])))
    message(site, " : colonne de date en double fusionnée : ", b)
    d <- d[, -cols[-1]]
    base <- base[-cols[-1]]
  }
  names(d) <- base

  # Identifiants en double : signalés, la première ligne est gardée
  dup <- unique(d$id[duplicated(d$id)])
  if (length(dup)) message(site, " : id en double (1re ligne gardée) : ", paste(dup, collapse = ", "))
  d <- d[!duplicated(d$id), ]

  for (m in c("Usable_crown", "Lianas", "sp_check", "Chablis", "obs", "n")) {
    if (!m %in% names(d)) d[[m]] <- NA_character_
  }
  d$site <- site
  d
}

# ── 3. Reformater (dates en lignes) et simplifier les labels ─────────────────

labels <- bind_rows(lapply(sites, function(site) {
  d <- read_site(site)
  n_couronnes <- nrow(d)

  # Exclusions demandées : couronnes non utilisables et couronnes avec lianes
  # (Lianas = 1, "1?" ou "?" : dans le doute on exclut)
  d <- d %>%
    mutate(excl_usable = !is.na(suppressWarnings(as.numeric(Usable_crown))) &
                   suppressWarnings(as.numeric(Usable_crown)) == 0,
           excl_lianes = !is.na(Lianas) & Lianas %in% c("1", "1.0", "1?", "?", "TRUE"))
  message(site, " : ", n_couronnes, " couronnes ; exclues non utilisables : ",
          sum(d$excl_usable), " ; avec lianes : ", sum(d$excl_lianes & !d$excl_usable))
  d <- filter(d, !excl_usable, !excl_lianes)

  meta <- c("site", "id", "species", "sp_check", "Chablis", "obs")
  full <- reformat_tableOfLabels(d[, c(meta, names(d)[is_date_col(names(d))])])
  full %>%
    select(all_of(meta), date, label_raw, PPfoliar, PPuncertainty, desynchr) %>%
    mutate(id = as.character(id))
}))

# Dates sans observation, "no_obs", arbres morts, codes isolés : retirés
labels <- labels %>%
  filter(!is.na(label_raw), !is.na(PPfoliar), PPfoliar != "",
         !PPfoliar %in% c("NA", "no_obs", "dead", "c"))

# ── 4. Label pur ──────────────────────────────────────────────────────────────
# Un label est « pur » s'il est certain (pas de ?), sans désynchronisme (pas de *)
# et réduit à une seule phase : L (feuillé), D (défeuillé) ou F (flush).
# Les mélanges (L-D, D-F...) restent dans PPfoliar pour mémoire.

labels <- labels %>%
  mutate(label_pur = ifelse(PPuncertainty == 0 & desynchr == 0 &
                              PPfoliar %in% c("L", "D", "F"), PPfoliar, NA_character_))

write.csv(labels, file.path(dir_out, "labels_long.csv"), row.names = FALSE)

# Contrôle rapide
print(table(labels$site, labels$label_pur, useNA = "ifany"))
