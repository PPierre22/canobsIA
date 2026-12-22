## Test : ajouter l'espèce au modèle (D contre le reste, et L/D/F) améliore-t-il la prédiction ?
## Auteur : PPierre22
##
## L'espèce entre comme une indicatrice par espèce, pénalisée par la ridge comme les features.
## C'est l'équivalent d'un effet aléatoire espèce : une espèce bien observée a son propre décalage,
## une espèce rare est ramenée vers 0, et une espèce jamais vue reçoit la prédiction multispécifique.
## Validation spatiale par blocs : les couronnes testées ne sont jamais vues à l'entraînement,
## seule leur espèce peut l'être.
suppressMessages({library(arrow); library(dplyr); library(glmnet); library(pROC)})
src <- readLines("06_modele.R")   # même dossier que ce script
eval(parse(text = src[1:(grep("^resultats <- list\\(\\)", src) - 1)]))
out <- "test_post_extraction"; dir.create(out, showWarnings = FALSE)

d <- compiler("dinov3_vits16") %>% filter(!is.na(label_pur)) %>%
  mutate(espece = ifelse(is.na(espece) | espece == "", "indet", espece))
vars <- grep("^f\\d+$", names(d), value = TRUE)
esp <- model.matrix(~ espece - 1, d); colnames(esp) <- make.names(colnames(esp), unique = TRUE)
d <- bind_cols(d, as.data.frame(esp)); vars_esp <- colnames(esp)
dec <- decoupages(d)

res <- list(); pred <- list()
for (tache in c("D_vs_reste", "L_D_F")) for (cfg in c("features", "features_espece")) for (k in names(dec)) {
  set.seed(1)
  v <- if (cfg == "features") vars else c(vars, vars_esp)
  e <- evaluer(d, v, tache, dec[[k]]$test)
  res[[length(res) + 1]] <- cbind(tache = tache, config = cfg, validation = sub("_[^_]+$", "", k), e$scores)
  pred[[length(pred) + 1]] <- cbind(tache = tache, config = cfg, pli = k, e$pred)
  message(tache, " | ", cfg, " | ", k)
}
r <- bind_rows(res) %>% filter(unite == "couronne_date") %>% group_by(tache, config, validation) %>%
  summarise(across(c(auc, rappel_D, f1_D, rappel_L, rappel_F, exactitude_equilibree), ~ round(mean(.x), 3)),
            .groups = "drop")
print(as.data.frame(r))
write.csv(r, file.path(out, "effet_espece_prediction.csv"), row.names = FALSE)

# Gain selon que l'espèce est bien représentée ou non à l'entraînement (validation spatiale, L/D/F)
p <- bind_rows(pred) %>% filter(tache == "L_D_F", grepl("^spatial", pli)) %>%
  mutate(site = sub(" .*", "", cle), id = sub("^\\S+ (\\S+) .*", "\\1", cle)) %>%
  left_join(distinct(d, site, id, espece, pli_spatial), by = c("site", "id"))
n_tr <- function(sp, k) n_distinct(paste(d$site, d$id)[d$espece == sp & d$pli_spatial != k])
p$n_couronnes_entrainement <- mapply(n_tr, p$espece, p$pli_spatial)
p$groupe <- cut(p$n_couronnes_entrainement, c(-1, 0, 4, 19, Inf),
                labels = c("espèce absente", "1 à 4 couronnes", "5 à 19", "20 et plus"))
p$prevu <- c("L", "D", "F")[max.col(p[, c("L", "D", "F")])]
g <- p %>% group_by(config, groupe) %>%
  summarise(couronnes_dates = n(), n_F = sum(obs == "F"), n_D = sum(obs == "D"),
            rappel_F = round(mean(prevu[obs == "F"] == "F"), 3),
            rappel_D = round(mean(prevu[obs == "D"] == "D"), 3),
            rappel_L = round(mean(prevu[obs == "L"] == "L"), 3), .groups = "drop")
print(as.data.frame(g))
write.csv(g, file.path(out, "effet_espece_par_representation.csv"), row.names = FALSE)
