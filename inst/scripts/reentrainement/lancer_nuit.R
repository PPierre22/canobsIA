###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Mise à jour complète de nuit, sur toutes les mosaïques extraites
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio, puis laisser tourner (environ 5 à 6 h) :
#       setwd("C:/R_projects/canobsIA_trainData")
#       source("lancer_nuit.R")
#
#   Enchaîne, dans l'ordre :
#     1. 13_predictions_croisees.R  modèle « tout combiné » (quantiles + couleur),
#                                   prédictions croisées de tous les arbres,
#                                   découpage L/D/F/D-L et test avec F-L (~2 h 30)
#     2. 14_dynamiques_agregees.R   courbes de la communauté, des tempéraments
#                                   et des espèces, labels vs prédictions (~5 min)
#     3. 08c_comparaison.R          4 découpages x 5 modèles d'effets (~2 h)
#     4. 12_figure_especes.R        F1 par espèce (lit les sorties de 08c, ~2 min)
#     5. 11_figure_decoupage.R      carte des plis spatiaux (~2 min)
#   Si une étape plante, les suivantes tournent quand même (sauf 12, qui a
#   besoin de 08c). Tout ce qui s'affiche est aussi écrit dans
#   D:/IA_train/journal_nuit.txt, et le bilan final dit ce qui a marché.
#   Les étapes longues gardent des caches : une relance reprend où ça s'était
#   arrêté.
#
###############################################################################

ici <- c(tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) NULL),
         tryCatch(dirname(rstudioapi::getSourceEditorContext()$path), error = function(e) NULL),
         getwd(), "C:/R_projects/canobsIA_trainData")
ici <- ici[nzchar(ici) & file.exists(file.path(ici, "07_parametres.R"))][1]
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
setwd(ici)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")   # base

etapes <- c("13_predictions_croisees.R", "14_dynamiques_agregees.R", "08c_comparaison.R",
            "12_figure_especes.R", "11_figure_decoupage.R")
manquants <- etapes[!file.exists(file.path(ici, etapes))]
if (length(manquants)) stop("Scripts introuvables dans ", ici, " : ", paste(manquants, collapse = ", "), call. = FALSE)

f_journal <- file.path(base, "journal_nuit.txt")
zz <- file(f_journal, open = "wt", encoding = "UTF-8")
sink(zz, split = TRUE); sink(zz, type = "message")
# NB : pas de on.exit() ici. Dans un script lancé par source(), on.exit() s'exécute
# dès la fin de la ligne, ce qui fermait le journal tout de suite (journal vide).
# Les sinks sont fermés à la fin du script.
cat("Mise à jour de nuit — début", format(Sys.time(), "%d/%m/%Y %H:%M"), "\n")

bilan <- data.frame(etape = etapes, statut = "non lancé", debut = NA, minutes = NA, stringsAsFactors = FALSE)
for (i in seq_along(etapes)) {
  if (etapes[i] == "12_figure_especes.R" && !startsWith(bilan$statut[bilan$etape == "08c_comparaison.R"], "fait")) {
    bilan$statut[i] <- "sauté (08c a échoué)"; next
  }
  cat("\n\n############", etapes[i], "— début", format(Sys.time(), "%H:%M"), "############\n")
  t0 <- Sys.time(); bilan$debut[i] <- format(t0, "%H:%M")
  r <- tryCatch({ source(file.path(ici, etapes[i]), local = new.env(), encoding = "UTF-8"); "fait" },
                error = function(e) paste("ERREUR :", conditionMessage(e)))
  bilan$statut[i] <- r
  bilan$minutes[i] <- round(as.numeric(difftime(Sys.time(), t0, units = "mins")))
  try(graphics.off(), silent = TRUE)
  gc()
}

cat("\n\n============ Bilan", format(Sys.time(), "%d/%m/%Y %H:%M"), "============\n")
print(bilan, row.names = FALSE)
cat("\nJournal complet :", f_journal, "\n")
sink(type = "message"); sink(); close(zz)
