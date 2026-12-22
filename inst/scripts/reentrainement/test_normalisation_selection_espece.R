## Tests post-extraction sur le pilote (DINOv3) : normalisation, sélection de variables, effet espèce
## Auteur : PPierre22
suppressMessages({library(arrow); library(dplyr); library(glmnet); library(pROC); library(lme4)})
src <- readLines("06_modele.R")   # même dossier que ce script
eval(parse(text = src[1:(grep("^resultats <- list\\(\\)", src) - 1)]))
out <- "test_post_extraction"; dir.create(out, showWarnings = FALSE)

d <- compiler("dinov3_vits16") %>% filter(!is.na(label_pur))
vars <- grep("^f\\d+$", names(d), value = TRUE)
mosa <- paste(d$site, d$date)
X0 <- as.matrix(d[, vars])

# --- 1. Variantes de normalisation, calculées après extraction -------------------------
norm <- list(
  brut = X0,
  z_par_mosaique_par_bande = {X <- X0; for (m in unique(mosa)) { ii <- mosa == m
    X[ii, ] <- scale(X0[ii, ]) }; X},
  minmax_par_mosaique_toutes_bandes = {X <- X0; for (m in unique(mosa)) { ii <- mosa == m
    X[ii, ] <- (X0[ii, ] - min(X0[ii, ])) / (max(X0[ii, ]) - min(X0[ii, ])) }; X})
ALPHA <- 0
ajuster <- function(X, y, groupe, famille) {
  g <- unique(groupe); fid <- sample(rep_len(1:5, length(g)))[match(groupe, g)]
  cv.glmnet(X, y, family = famille, alpha = ALPHA, standardize = TRUE, weights = poids_equilibres(y),
            foldid = fid, type.measure = "deviance", nlambda = 30)
}
dec <- decoupages(d)
res <- list(); nz <- list(); pred_spatial <- NULL
lancer <- function(nom, X, alpha) {
  ALPHA <<- alpha
  dd <- d; dd[, vars] <- X
  for (k in names(dec)) {
    set.seed(1)
    e <- evaluer(dd, vars, "D_vs_reste", dec[[k]]$test)
    res[[length(res) + 1]] <<- cbind(config = nom, validation = sub("_[^_]+$", "", k), pli = k, e$scores)
    if (nom == "ridge_brut" && grepl("^spatial", k)) pred_spatial <<- rbind(pred_spatial, e$pred)
  }
  # nombre de features gardées sur tout le jeu
  set.seed(1)
  y <- factor(ifelse(d$label_pur == "D", "D", "nonD"), levels = c("nonD", "D"))
  f <- ajuster(X, y, d$bloc, "binomial")
  nz[[nom]] <<- sum(coef(f, s = "lambda.1se")[-1] != 0)
  cat(nom, ": fini,", nz[[nom]], "features non nulles\n")
}
lancer("ridge_brut", norm$brut, 0)
lancer("ridge_z_par_mosaique", norm$z_par_mosaique_par_bande, 0)
lancer("ridge_minmax_par_mosaique", norm$minmax_par_mosaique_toutes_bandes, 0)
lancer("lasso_brut", norm$brut, 1)
lancer("elasticnet_brut", norm$brut, 0.5)

r <- bind_rows(res) %>% filter(unite == "couronne_date") %>%
  group_by(config, validation) %>%
  summarise(across(c(auc, rappel_D, precision_D, f1_D, exactitude_equilibree), ~ round(mean(.x), 3)), .groups = "drop") %>%
  mutate(features_non_nulles = unlist(nz)[config])
print(as.data.frame(r))
write.csv(r, file.path(out, "comparaison_normalisation_selection.csv"), row.names = FALSE)

# --- 2. Effet aléatoire espèce sur les prédictions hors pli (validation spatiale) -------
p <- pred_spatial %>% mutate(site = sub(" .*", "", cle), id = sub("^\\S+ (\\S+) .*", "\\1", cle),
                             date = sub(".* ", "", cle)) %>%
  left_join(distinct(couples, site, id, date, espece), by = c("site", "id", "date")) %>%
  mutate(D = as.integer(obs == "D"), score = qlogis(pmin(pmax(p_D, 1e-4), 1 - 1e-4)),
         espece = ifelse(is.na(espece) | espece == "", "indet", espece))
cat("couronnes x dates :", nrow(p), "; D :", sum(p$D), "; espèces :", n_distinct(p$espece), "\n")
m0 <- glm(D ~ score, family = binomial, data = p)
m1 <- glmer(D ~ score + (1 | espece), family = binomial, data = p)
lrt <- anova(m1, m0)
sd_esp <- attr(VarCorr(m1)$espece, "stddev")
icc <- sd_esp^2 / (sd_esp^2 + pi^2 / 3)
cat(sprintf("Effet espèce sur le score du modèle : écart-type %.2f (échelle logit), ICC latent %.2f, LRT p = %.2g\n",
            sd_esp, icc, lrt$`Pr(>Chisq)`[2]))
# AUC avec et sans l'effet espèce (in-sample, indicatif)
cat(sprintf("AUC sans espèce %.3f ; avec espèce %.3f\n",
            auc(p$D, fitted(m0), quiet = TRUE), auc(p$D, fitted(m1), quiet = TRUE)))
re <- ranef(m1)$espece; re$espece <- rownames(re); names(re)[1] <- "intercept"
re <- re %>% left_join(count(p, espece, name = "n") %>% left_join(summarise(group_by(p, espece), nD = sum(D)), by = "espece"), by = "espece") %>%
  arrange(desc(abs(intercept)))
print(head(re, 10))
write.csv(re, file.path(out, "effet_espece_pilote.csv"), row.names = FALSE)

# Même question sur les features elles-mêmes (10 premières composantes principales, moyennes par couronne x date)
pc <- prcomp(X0, scale. = TRUE, rank. = 10)
dc <- cbind(d[, c("site", "id", "date", "espece", "label_pur")], pc$x) %>%
  group_by(site, id, date, espece, label_pur) %>% summarise(across(starts_with("PC"), mean), .groups = "drop") %>%
  mutate(D = as.integer(label_pur == "D"), espece = ifelse(is.na(espece) | espece == "", "indet", espece))
f0 <- glm(reformulate(paste0("PC", 1:10), "D"), family = binomial, data = dc)
f1 <- glmer(reformulate(c(paste0("PC", 1:10), "(1 | espece)"), "D"), family = binomial, data = dc,
            control = glmerControl(optimizer = "bobyqa"))
sd2 <- attr(VarCorr(f1)$espece, "stddev")
cat(sprintf("Effet espèce avec 10 CP : écart-type %.2f, ICC latent %.2f, LRT p = %.2g\n",
            sd2, sd2^2 / (sd2^2 + pi^2 / 3), anova(f1, f0)$`Pr(>Chisq)`[2]))
