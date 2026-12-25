###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Mise à jour complète sur les mosaïques déjà extraites
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio (peut tourner pendant l'extraction 07b, dans une
#   autre session R) :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("lancer_mise_a_jour.R")
#
#   Enchaîne, dans l'ordre :
#     1. 08_entrainement.R    les 3 modèles de features, labels purs (~45 min)
#     2. 10_labels_suspects.R  liste et images des labels à revérifier (~10 min)
#     3. 08c_comparaison.R     4 découpages en classes x 5 modèles d'effets,
#                              tableaux et barplots (~2 h)
#   Si une étape plante, les suivantes tournent quand même ; le résumé final
#   dit ce qui a marché. Le détail de chaque étape s'affiche dans la console.
#
###############################################################################

ici <- c(tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) NULL),
         tryCatch(dirname(rstudioapi::getSourceEditorContext()$path), error = function(e) NULL),
         getwd(), "C:/R_projects/canobsIA_trainData")
ici <- ici[nzchar(ici) & file.exists(file.path(ici, "07_parametres.R"))][1]
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
setwd(ici)

etapes <- c("08_entrainement.R", "10_labels_suspects.R", "08c_comparaison.R")
bilan <- data.frame(etape = etapes, statut = "non lancé", minutes = NA, stringsAsFactors = FALSE)

for (i in seq_along(etapes)) {
  cat("\n\n############", etapes[i], "— début", format(Sys.time(), "%H:%M"), "############\n")
  t0 <- Sys.time()
  r <- tryCatch({ source(file.path(ici, etapes[i]), local = new.env(), encoding = "UTF-8"); "fait" },
                error = function(e) paste("ERREUR :", conditionMessage(e)))
  bilan$statut[i] <- r
  bilan$minutes[i] <- round(as.numeric(difftime(Sys.time(), t0, units = "mins")))
  gc()
}

cat("\n\n============ Bilan ============\n")
print(bilan, row.names = FALSE)
