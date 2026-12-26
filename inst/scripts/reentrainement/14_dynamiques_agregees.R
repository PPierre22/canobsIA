###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 14 : dynamiques foliaires agrégées, labels contre prédictions
#              (Mbalmayo, comme le projet Pheno_diversity)
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("14_dynamiques_agregees.R")
#
#   Question : les prédictions du modèle reproduisent-elles les patrons
#   saisonniers de perte de feuilles (D) et de flush (F) obtenus avec les
#   labels de référence, une fois agrégés
#     - à l'échelle de la communauté (tous les arbres suivis, script 2 de
#       Pheno_diversity) ;
#     - à l'échelle des tempéraments foliaires (décidu, sempervirent,
#       incertain, script 3 de Pheno_diversity) ;
#     - à l'échelle de l'espèce ?
#
#   Pour chaque date, comme dans Pheno_diversity :
#     % D = 100 x (couronnes D) / (couronnes observées à cette date)
#     % F = 100 x (couronnes F) / (couronnes observées à cette date)
#   calculés deux fois sur exactement les mêmes couronnes x dates : avec les
#   labels de référence (Full.rds) et avec les classes prédites.
#
#   Prédictions utilisées, dans l'ordre :
#     1. D:/IA_train/modele_13/predictions_croisees.csv (13_predictions_croisees.R) :
#        tous les arbres, chacun prédit par un modèle qui ne l'a jamais vu ;
#     2. sinon D:/IA_train/modele_08c/predictions_test.csv : seulement les
#        jeux de test (pli de test avant 2025, et tous les arbres en 2025).
#
#   Mesures de ressemblance entre deux courbes (référence, prédite) :
#     r         corrélation de Pearson entre les deux séries de dates
#     rho       corrélation de Spearman (rangs)
#     EAM       écart absolu moyen, en points de %
#     biais     moyenne (prédit - référence), en points de %
#     rapport   niveau moyen prédit / niveau moyen de référence
#     pic_j     écart médian (en jours) entre les dates du pic annuel
#
#   Sorties : D:/IA_train/modele_14/
#     courbes_communaute.csv, courbes_temperaments.csv, courbes_especes.csv
#     mesures_communaute_temperaments.csv, mesures_especes.csv,
#     arbres_avec_evenement.csv, temperaments_ref_vs_pred.csv
#     fig_communaute_series.png     séries 2022-2025, référence (plein) / prédit (pointillé)
#     fig_communaute_circulaire.png patron saisonnier circulaire, par année
#     fig_temperaments_series.png   idem par tempérament
#     fig_nuage_ref_pred.png        % prédit contre % de référence, par date
#     fig_especes_correlations.png  corrélation par espèce, avec le nombre d'arbres
#
###############################################################################

library(dplyr)
library(tidyr)
library(ggplot2)

# ── 0. Réglages ──────────────────────────────────────────────────────────────

base       <- "D:/IA_train"
dir_out    <- file.path(base, "modele_14")
dir_pheno  <- "C:/R_projects/Pheno_diversty/2026_pp"      # Full.rds et species_classification.rds
f_croisees <- file.path(base, "modele_13", "predictions_croisees.csv")
f_test     <- file.path(base, "modele_08c", "predictions_test.csv")
version    <- "LDF_DL"            # meilleur découpage (rapport)
modele_B   <- "M2_espece"         # effet espèce
annees     <- 2023:2025           # années complètes, comme Pheno_diversity
n_min_arbres <- 5                 # espèces avec au moins 5 arbres dans le tableau par espèce

dir.create(dir_out, recursive = TRUE, showWarnings = FALSE)

# ── 1. Référence et prédictions, sur les mêmes couronnes x dates ─────────────

Full <- readRDS(file.path(dir_pheno, "Full.rds"))
classif <- readRDS(file.path(dir_pheno, "species_classification.rds"))   # tempéraments de Pheno_diversity
ref <- Full %>%
  filter(site == "Mbalmayo") %>%
  transmute(id = as.character(id), date = as.Date(date), espece = species,
            Genus_Spec, label_ref = PPfoliar) %>%
  left_join(classif %>% select(Genus_Spec = species, temperament = Pheno_sp), by = "Genus_Spec") %>%
  mutate(temperament = ifelse(is.na(temperament), "non classée", temperament))

if (file.exists(f_croisees)) {
  pred <- read.csv(f_croisees, colClasses = c(id = "character"), stringsAsFactors = FALSE)
  source_pred <- "prédictions croisées (tous les arbres)"
} else {
  pred <- read.csv(f_test, colClasses = c(id = "character"), stringsAsFactors = FALSE)
  source_pred <- "jeux de test de 08c seulement"
}
pred <- pred %>% filter(site == "Mbalmayo", version == !!version, modele_B == !!modele_B) %>%
  transmute(id, date = as.Date(date),
            label_pred = recode(predit, DL = "D-L", DF = "D-F"))
cat("Prédictions :", source_pred, "\n")

d <- inner_join(ref, pred, by = c("id", "date")) %>% mutate(annee = as.integer(format(date, "%Y")))
cat(sprintf("Couronnes x dates comparées : %d sur %d de la référence (%d arbres, %d dates)\n",
            nrow(d), nrow(ref), n_distinct(d$id), n_distinct(d$date)))

noms_temp <- c(Decidue = "Décidu", Sempervirent = "Sempervirent", unclear = "Incertain",
               `Semi-decidue` = "Semi-décidu", `non classée` = "Non classée")

# ── 2. Courbes : % D et % F par date ─────────────────────────────────────────

courbes <- function(x, ...) {
  x %>% group_by(..., date) %>%
    summarise(n = n(),
              ref_D = 100 * mean(label_ref == "D", na.rm = TRUE), pred_D = 100 * mean(label_pred == "D"),
              ref_F = 100 * mean(label_ref == "F", na.rm = TRUE), pred_F = 100 * mean(label_pred == "F"),
              .groups = "drop") %>%
    pivot_longer(c(ref_D, pred_D, ref_F, pred_F), names_to = c("source", "phase"), names_sep = "_",
                 values_to = "pct") %>%
    mutate(source = recode(source, ref = "Labels de référence", pred = "Prédictions"),
           phase = recode(phase, D = "Perte de feuilles (D)", F = "Flush (F)"))
}
c_comm <- courbes(d)
c_temp <- courbes(d, temperament) %>% mutate(temperament = noms_temp[temperament])
c_esp  <- courbes(d, espece)
write.csv(c_comm, file.path(dir_out, "courbes_communaute.csv"), row.names = FALSE)
write.csv(c_temp, file.path(dir_out, "courbes_temperaments.csv"), row.names = FALSE)
write.csv(c_esp,  file.path(dir_out, "courbes_especes.csv"), row.names = FALSE)

# ── 3. Mesures de ressemblance ───────────────────────────────────────────────

cor_ok <- function(a, b, m = "pearson") if (length(a) > 2 && sd(a) > 0 && sd(b) > 0) cor(a, b, method = m) else NA
ecart_pic <- function(x) {      # écart médian (jours) entre les dates du pic annuel, années où la référence a un pic
  e <- sapply(split(x, format(x$date, "%Y")), function(z) {
    if (nrow(z) < 4 || max(z$ref) == 0) return(NA)
    as.numeric(abs(z$date[which.max(z$pred)] - z$date[which.max(z$ref)]))
  })
  if (all(is.na(e))) NA else median(e, na.rm = TRUE)
}
mesurer <- function(cb, ...) {
  cb %>% pivot_wider(names_from = source, values_from = pct) %>%
    rename(ref = `Labels de référence`, pred = `Prédictions`) %>%
    group_by(..., phase) %>%
    group_modify(~ tibble(dates = nrow(.x), couronnes_dates = sum(.x$n),
                          r = cor_ok(.x$ref, .x$pred), rho = cor_ok(.x$ref, .x$pred, "spearman"),
                          EAM = mean(abs(.x$pred - .x$ref)), biais = mean(.x$pred - .x$ref),
                          rapport = if (mean(.x$ref) > 0) mean(.x$pred) / mean(.x$ref) else NA,
                          pic_j = ecart_pic(.x))) %>% ungroup()
}
m_ct <- bind_rows(mesurer(c_comm) %>% mutate(echelle = "Communauté"),
                  mesurer(c_temp, temperament) %>% mutate(echelle = temperament)) %>%
  select(echelle, everything(), -any_of("temperament"))
write.csv(m_ct, file.path(dir_out, "mesures_communaute_temperaments.csv"), row.names = FALSE)
print(as.data.frame(m_ct %>% mutate(across(where(is.numeric), ~ round(.x, 2)))))

# Par espèce : avec le nombre d'arbres et d'événements sur lesquels repose la comparaison
eff_esp <- d %>% group_by(espece) %>%
  summarise(arbres = n_distinct(id),
            temperament = noms_temp[first(temperament)],
            n_D_ref = sum(label_ref == "D", na.rm = TRUE), n_D_pred = sum(label_pred == "D"),
            n_F_ref = sum(label_ref == "F", na.rm = TRUE), n_F_pred = sum(label_pred == "F"),
            arbres_D_ref = n_distinct(id[label_ref %in% "D"]), arbres_F_ref = n_distinct(id[label_ref %in% "F"]),
            .groups = "drop")
m_esp <- mesurer(c_esp, espece) %>%
  select(espece, phase, dates, r, EAM, biais, rapport) %>%
  pivot_wider(names_from = phase, values_from = c(r, EAM, biais, rapport), names_glue = "{.value}_{phase}") %>%
  rename_with(~ sub("_Perte de feuilles \\(D\\)$", "_D", sub("_Flush \\(F\\)$", "_F", .x))) %>%
  left_join(eff_esp, by = "espece") %>% filter(arbres >= n_min_arbres) %>% arrange(desc(arbres))
write.csv(m_esp, file.path(dir_out, "mesures_especes.csv"), row.names = FALSE)

# Part des arbres avec au moins un événement par an (statistique du script 2)
ev <- d %>% filter(annee %in% annees) %>% group_by(annee, id) %>%
  summarise(D_ref = any(label_ref %in% "D"), D_pred = any(label_pred == "D"),
            F_ref = any(label_ref %in% "F"), F_pred = any(label_pred == "F"), .groups = "drop") %>%
  group_by(annee) %>% summarise(arbres = n(), across(D_ref:F_pred, ~ round(100 * mean(.x), 1)), .groups = "drop")
write.csv(ev, file.path(dir_out, "arbres_avec_evenement.csv"), row.names = FALSE)
print(as.data.frame(ev))

# Tempéraments recalculés avec les prédictions (même règle que classify_phenology de Pheno_diversity)
classer <- function(x, col, seuil = 0.7) {
  x %>% filter(annee %in% annees) %>% group_by(Genus_Spec, id) %>%
    summarise(cl = { l <- .data[[col]]
                     if (!any(grepl("D", l))) "SEMP" else if (!any(l %in% "D")) "SemiCAD" else "CAD" },
              .groups = "drop") %>%
    group_by(Genus_Spec) %>%
    summarise(n = n(), CAD = mean(cl == "CAD"), SemiCAD = mean(cl == "SemiCAD"), SEMP = mean(cl == "SEMP"),
              .groups = "drop") %>%
    mutate(Pheno_sp = case_when(CAD > seuil & SemiCAD < 1 - seuil ~ "Decidue",
                                SemiCAD > seuil & SEMP < 1 - seuil ~ "Semi-decidue",
                                SEMP > seuil & CAD < 1 - seuil ~ "Sempervirent", TRUE ~ "unclear"))
}
tp <- full_join(classer(d, "label_ref") %>% select(Genus_Spec, n, CAD_ref = CAD, temp_ref = Pheno_sp),
                classer(d, "label_pred") %>% select(Genus_Spec, CAD_pred = CAD, temp_pred = Pheno_sp),
                by = "Genus_Spec")
write.csv(tp, file.path(dir_out, "temperaments_ref_vs_pred.csv"), row.names = FALSE)
cat("\nTempéraments des espèces (lignes : référence, colonnes : prédictions), espèces d'au moins 5 arbres :\n")
print(with(tp[tp$n >= n_min_arbres, ], table(temp_ref, temp_pred)))

# ── 4. Figures ───────────────────────────────────────────────────────────────

col_src <- c("Labels de référence" = "black", "Prédictions" = "#D55E00")
lt_src  <- c("Labels de référence" = "solid", "Prédictions" = "22")
etiq <- function(m) m %>% mutate(txt = sprintf("r = %.2f   EAM = %.1f pts", r, EAM))

# 4a. Communauté, séries 2022-2025
e <- etiq(mesurer(c_comm))
g <- ggplot(c_comm, aes(date, pct, colour = source, linetype = source)) +
  geom_line(linewidth = 0.7) + geom_point(size = 0.8) +
  geom_text(data = e, aes(x = min(c_comm$date), y = Inf, label = txt), inherit.aes = FALSE,
            hjust = 0, vjust = 1.4, size = 3.3) +
  facet_wrap(~ phase, ncol = 1, scales = "free_y") +
  scale_colour_manual(values = col_src, name = NULL) + scale_linetype_manual(values = lt_src, name = NULL) +
  scale_x_date(date_breaks = "3 months", date_labels = "%b\n%Y") +
  labs(x = NULL, y = "% des couronnes observées",
       title = "Communauté de Mbalmayo : patrons de D et de F, labels contre prédictions",
       subtitle = sprintf("%s ; %d arbres, %d dates", source_pred, n_distinct(d$id), n_distinct(d$date))) +
  theme_minimal(base_size = 11) + theme(legend.position = "top", panel.grid.minor = element_blank())
ggsave(file.path(dir_out, "fig_communaute_series.png"), g, width = 10, height = 6.5, dpi = 200, bg = "white")

# 4b. Communauté, patron saisonnier circulaire (comme Pheno_diversity), une couleur par année
col_annees <- c(`2022` = "#999999", `2023` = "#0072B2", `2024` = "#009E73", `2025` = "#CC79A7")
cc <- c_comm %>% mutate(annee = format(date, "%Y"), jour = as.Date(paste0("2035-", format(date, "%m-%d")))) %>%
  filter(as.integer(annee) %in% annees)
g <- ggplot(cc, aes(jour, pct, colour = annee, linetype = source, group = interaction(annee, source))) +
  geom_line(linewidth = 0.9) + coord_polar() +
  facet_wrap(~ phase, scales = "free_y") +
  scale_colour_manual(values = col_annees, name = "Année") +
  scale_linetype_manual(values = lt_src, name = NULL) +
  scale_x_date(date_breaks = "1 month", date_labels = "%b") +
  labs(x = NULL, y = "%", title = "Patron saisonnier de la communauté : labels (plein) et prédictions (pointillé)") +
  theme_minimal(base_size = 11) + theme(legend.position = "bottom")
ggsave(file.path(dir_out, "fig_communaute_circulaire.png"), g, width = 10, height = 5.8, dpi = 200, bg = "white")

# 4c. Tempéraments
ct <- c_temp %>% filter(temperament %in% c("Décidu", "Sempervirent", "Incertain"))
e <- etiq(mesurer(ct, temperament)) %>% filter(temperament %in% unique(ct$temperament))
g <- ggplot(ct, aes(date, pct, colour = source, linetype = source)) +
  geom_line(linewidth = 0.6) +
  geom_text(data = e, aes(x = min(ct$date), y = Inf, label = txt), inherit.aes = FALSE,
            hjust = 0, vjust = 1.4, size = 3) +
  facet_grid(temperament ~ phase, scales = "free_y") +
  scale_colour_manual(values = col_src, name = NULL) + scale_linetype_manual(values = lt_src, name = NULL) +
  scale_x_date(date_breaks = "6 months", date_labels = "%b %Y") +
  labs(x = NULL, y = "% des couronnes observées",
       title = "Patrons de D et de F par tempérament foliaire (classification de Pheno_diversity)") +
  theme_minimal(base_size = 11) + theme(legend.position = "top", panel.grid.minor = element_blank())
ggsave(file.path(dir_out, "fig_temperaments_series.png"), g, width = 10, height = 7.5, dpi = 200, bg = "white")

# 4d. Nuage % prédit contre % de référence, chaque point = une date
nu <- bind_rows(c_comm %>% mutate(echelle = "Communauté"),
                ct %>% mutate(echelle = temperament) %>% select(-temperament)) %>%
  pivot_wider(names_from = source, values_from = pct) %>%
  mutate(echelle = factor(echelle, c("Communauté", "Décidu", "Sempervirent", "Incertain")))
g <- ggplot(nu, aes(`Labels de référence`, `Prédictions`)) +
  geom_abline(slope = 1, intercept = 0, colour = "grey60") +
  geom_point(alpha = 0.7, size = 1.6, colour = "#0072B2") +
  facet_grid(phase ~ echelle, scales = "free") +
  labs(x = "% selon les labels de référence", y = "% selon les prédictions",
       title = "Chaque point est une date ; la droite grise est l'accord parfait") +
  theme_minimal(base_size = 11)
ggsave(file.path(dir_out, "fig_nuage_ref_pred.png"), g, width = 11, height = 5.5, dpi = 200, bg = "white")

# 4e. Corrélation par espèce, avec le nombre d'arbres
me <- m_esp %>% select(espece, arbres, r_D, r_F, n_D_ref, n_F_ref) %>%
  pivot_longer(c(r_D, r_F), names_to = "phase", values_to = "r") %>%
  mutate(n_ev = ifelse(phase == "r_D", n_D_ref, n_F_ref),
         phase = recode(phase, r_D = "Perte de feuilles (D)", r_F = "Flush (F)")) %>%
  filter(!is.na(r))
if (nrow(me)) {
  ordre <- me %>% group_by(espece) %>% summarise(m = max(r)) %>% arrange(m) %>% pull(espece)
  g <- ggplot(me, aes(r, factor(espece, ordre))) +
    geom_vline(xintercept = 0, colour = "grey70") +
    geom_point(aes(size = n_ev, colour = phase), alpha = 0.8) +
    scale_colour_manual(values = c("Perte de feuilles (D)" = "#D55E00", "Flush (F)" = "#009E73"), name = NULL) +
    scale_size_area(max_size = 6, name = "Labels de référence\n(nombre de D ou F)") +
    labs(x = "Corrélation entre le patron de référence et le patron prédit (r)", y = NULL,
         title = sprintf("Par espèce (au moins %d arbres)", n_min_arbres)) +
    theme_minimal(base_size = 11) + theme(axis.text.y = element_text(face = "italic"))
  ggsave(file.path(dir_out, "fig_especes_correlations.png"), g, width = 9,
         height = max(4, 0.22 * length(ordre) + 1.5), dpi = 200, bg = "white")
}
cat("\nFait. Résultats dans", dir_out, "\n")
