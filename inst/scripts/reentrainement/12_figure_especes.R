###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 12 : performances par espèce, avec et sans effet espèce
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio, après 08c_comparaison.R :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("12_figure_especes.R")
#
#   Lit les prédictions des jeux de test de 08c (predictions_test.csv, tous
#   les modèles d'effets) et calcule, pour chaque espèce et chaque label
#   (D, puis F) : F1, précision et rappel, sans effet espèce (M0) et avec
#   (M2). Les trois jeux de test sont réunis (chaque couronne x date n'est
#   que dans un seul jeu) pour avoir assez de cas par espèce.
#
#   Une figure par label : une colonne par espèce, triées de la meilleure à
#   la moins bonne (F1 avec effet espèce), une ligne par mesure, deux barres
#   par espèce (sans / avec effet espèce). Seules les espèces qui ont au
#   moins n_min cas du label dans les tests sont montrées.
#
#   Sorties : D:/IA_train/modele_08c/
#     especes_metriques.csv     les chiffres de la figure
#     fig_especes_D.png, fig_especes_F.png
#
###############################################################################

library(dplyr)
library(tidyr)
library(ggplot2)

# ── 0. Réglages ──────────────────────────────────────────────────────────────

dir_res <- "D:/IA_train/modele_08c"   # fixé ici : 08_entrainement.R définit aussi dir_res
version <- "LDF_DL"           # découpage en classes retenu
sans    <- "M0_score"         # sans effet espèce
avec    <- "M2_espece"        # avec effet espèce
n_min   <- 15                 # au moins 15 cas du label dans les tests

# ── 1. Prédictions ───────────────────────────────────────────────────────────

if (!exists("figure_seule")) figure_seule <- FALSE   # TRUE : refait les figures depuis especes_metriques.csv
if (!figure_seule) {
pred <- read.csv(file.path(dir_res, "predictions_test.csv"), stringsAsFactors = FALSE)
pred <- pred[pred$version == version & pred$modele_B %in% c(sans, avec), ]
if (!all(c(sans, avec) %in% pred$modele_B))
  stop("predictions_test.csv n'a pas les prédictions de ", sans, " et ", avec,
       " : relancer 08c_comparaison.R (version du 26/12 ou plus récente).")

# ── 2. Mesures par espèce ────────────────────────────────────────────────────

mesures <- function(obs, predit, lab) {
  vp <- sum(obs == lab & predit == lab)
  p  <- if (sum(predit == lab)) vp / sum(predit == lab) else NA
  r  <- if (sum(obs == lab))    vp / sum(obs == lab)    else NA
  f1 <- if (is.na(p) || is.na(r)) NA else if (p + r == 0) 0 else 2 * p * r / (p + r)
  c(F1 = f1, `Précision` = p, Rappel = r)
}

tab <- bind_rows(lapply(c("D", "F"), function(lab) {
  pred %>% group_by(espece, modele_B) %>%
    group_modify(~ {
      m <- mesures(.x$label5, .x$predit, lab)
      tibble(label = lab, n = sum(.x$label5 == lab), arbres = n_distinct(.x$id),
             mesure = names(m), valeur = unname(m))
    }) %>% ungroup()
})) %>% filter(n >= n_min)

write.csv(tab, file.path(dir_res, "especes_metriques.csv"), row.names = FALSE)
} else tab <- read.csv(file.path(dir_res, "especes_metriques.csv"), stringsAsFactors = FALSE, check.names = FALSE)

# ── 3. Figures ───────────────────────────────────────────────────────────────

for (lab in c("D", "F")) {
  z <- tab %>% filter(label == lab)
  if (!nrow(z)) next
  ordre <- z %>% filter(modele_B == avec, mesure == "F1") %>% arrange(desc(valeur)) %>% pull(espece)
  etiq  <- z %>% filter(modele_B == avec, mesure == "F1") %>%
    transmute(espece, nom = sprintf("%s (n = %d)", espece, n))
  z <- z %>% left_join(etiq, by = "espece") %>%
    mutate(nom = factor(nom, levels = etiq$nom[match(ordre, etiq$espece)]),
           mesure = factor(mesure, levels = c("F1", "Précision", "Rappel")),
           effet = factor(ifelse(modele_B == avec, "Avec effet espèce (M2)", "Sans effet espèce (M0)"),
                          levels = c("Sans effet espèce (M0)", "Avec effet espèce (M2)")))
  # espèces en ordonnée (à gauche), la meilleure en haut ; une colonne par mesure
  z <- z %>% mutate(nom = factor(nom, levels = rev(levels(nom))))
  g <- ggplot(z, aes(valeur, nom, fill = effet)) +
    geom_col(position = position_dodge(0.8), width = 0.75) +
    facet_grid(. ~ mesure) +
    scale_fill_manual(values = c("#BBBBBB", "#009E73"), name = NULL, guide = guide_legend(reverse = TRUE)) +
    scale_x_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) +
    labs(x = NULL, y = NULL,
         title = sprintf("Label %s par espèce : ce qu'ajoute l'effet espèce (découpage %s, tests réunis)", lab, version),
         subtitle = sprintf("Espèces avec au moins %d cas de %s dans les tests, triées par F1 avec effet espèce ; n = nombre de cas",
                            n_min, lab)) +
    theme_minimal(base_size = 11) +
    theme(axis.text.y = element_text(face = "italic"), strip.text = element_text(face = "bold"),
          legend.position = "top", panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
          panel.spacing.x = unit(1, "lines"))
  ggsave(file.path(dir_res, sprintf("fig_especes_%s.png", lab)), g,
         width = 9, height = max(5, 0.30 * length(ordre) + 2), dpi = 200, bg = "white")
  cat("Figure", lab, ":", length(ordre), "espèces\n")
}
cat("Fait. Figures et tableau dans", dir_res, "\n")
