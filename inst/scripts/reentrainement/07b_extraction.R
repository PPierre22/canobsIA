###############################################################################
#
#   canobsIA | Ré-entraînement du modèle de déciduité
#   Étape 7b : grand calcul des features (149 mosaïques, 3 modèles)
#
#   Auteur : PPierre22
#
#   Lancer, dans RStudio, avec le dossier des scripts comme dossier de travail :
#       source("07b_extraction.R")
#   (après 07_verification_avant_lancement.R, qui doit finir par « Tout est prêt »)
#
#   Chemins et réglages : 07_parametres.R (tout est écrit sur D:).
#
#   Ce que fait le script, mosaïque par mosaïque, dans l'ordre « étalé » :
#     - les 3 modèles d'un coup pour la mosaïque, puis la suivante ;
#     - les points de la grille de Bouamir (2e échantillonnage) sont lus dans
#       le même passage, pour les 24 dates de 2023 (dossier features_grille) ;
#     - les 2 mosaïques du pilote sont reprises de features_pilote (mêmes
#       paramètres), pas recalculées ;
#     - une ligne par mosaïque dans D:/IA_train/journal_extraction.txt.
#
#   ═══════════════════════  PROCÉDURE DE REPRISE  ═══════════════════════════
#
#   Rien n'est perdu quand le calcul s'arrête (plantage, coupure de courant,
#   disque débranché, ordinateur éteint) : chaque mosaïque finie est écrite
#   tout de suite sur D: et n'est jamais refaite. Au pire, on perd la mosaïque
#   en cours (environ 40 min).
#
#   POUR ARRÊTER PROPREMENT (avant de déplacer l'ordinateur) :
#     1. Dans RStudio, bouton rouge « Stop » de la console (ou touche Échap).
#        Attendre le message « Calcul arrêté » (quelques secondes).
#     2. Éjecter le disque D: (icône « Retirer le périphérique en toute
#        sécurité ») avant de le débrancher.
#
#   POUR REPRENDRE :
#     1. Brancher le secteur et le disque (il doit redevenir D:).
#     2. Ouvrir RStudio et relancer :
#            setwd("C:/R_projects/canobsIA_trainData")
#            source("07b_extraction.R")
#        Le script saute tout ce qui est fini et repart de la mosaïque en cours.
#        Rien d'autre à faire : pas de fichier à effacer, pas de réglage.
#
#   SI L'ORDINATEUR A PLANTÉ (écran bleu, RStudio fermé brutalement) :
#     redémarrer l'ordinateur avant de relancer (pour libérer la carte
#     graphique), puis relancer comme ci-dessus.
#
#   Garde-fous intégrés :
#     - le calcul se fait sur la carte graphique ou pas du tout : si elle n'est
#       plus visible (pilote, batterie...), le script s'arrête avec un message
#       au lieu de continuer 50 fois plus lentement sur le processeur ;
#     - si le disque D: disparaît, le script s'arrête avec un message ;
#     - un fichier en cours d'écriture porte l'extension .part et n'est
#       renommé qu'une fois complet : un fichier coupé n'est jamais pris pour
#       un résultat ;
#     - une mosaïque qui échoue est réessayée une fois, puis mise de côté
#       jusqu'au prochain lancement ; 3 mosaïques de suite en échec arrêtent
#       le calcul ;
#     - deux calculs lancés en même temps sont refusés (fichier
#       features/CALCUL_EN_COURS.txt) ;
#     - tant que le calcul tourne, Windows ne se met pas en veille.
#       ATTENTION : fermer le capot peut quand même mettre l'ordinateur en
#       veille (selon les réglages Windows) : laisser le capot ouvert, ou
#       régler « Lorsque je ferme le capot : Ne rien faire » sur secteur.
#
#   Où en est le calcul ? Lire D:/IA_train/journal_extraction.txt, ou :
#       canobsIA::cia_extract_status("D:/IA_train/features/Bouamir")
#
###############################################################################

library(canobsIA)

# Chemins et réglages communs (même dossier que ce script)
# Dossier des scripts : celui du script lancé par source(), celui du script ouvert
# dans RStudio (lancement ligne par ligne), le dossier de travail, ou le dossier habituel
ici <- c(tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) NULL),
         tryCatch(dirname(rstudioapi::getSourceEditorContext()$path), error = function(e) NULL),
         getwd(), "C:/R_projects/canobsIA_trainData")
ici <- ici[nzchar(ici) & file.exists(file.path(ici, "07_parametres.R"))][1]
if (is.na(ici)) stop("07_parametres.R introuvable : faire setwd(\"<dossier des scripts>\") puis relancer.", call. = FALSE)
source(file.path(ici, "07_parametres.R"), encoding = "UTF-8")

# ── 1. Petites fonctions ─────────────────────────────────────────────────────

note <- function(...) {
  msg <- paste0(format(Sys.time(), "%d/%m %H:%M"), "  ", paste0(...))
  cat(msg, "\n")
  try(cat(msg, "\n", file = journal, append = TRUE), silent = TRUE)
}

gpu_visible <- function() {
  i <- tryCatch(suppressMessages(cia_info()), error = function(e) NULL)
  !is.null(i) && isTRUE(i$cuda_available)
}

arret <- function(...) stop(paste0(..., "\n\n  Quand c'est réglé, relancer : source(\"07b_extraction.R\")",
                                   "\n  (ce qui est fini ne sera pas refait)"), call. = FALSE)

# Un autre calcul tourne-t-il déjà sur cette machine ?
verrou_actif <- function(verrou) {
  if (!file.exists(verrou)) return(FALSE)
  v <- readLines(verrou, warn = FALSE)
  pid <- suppressWarnings(as.integer(sub("^pid=", "", grep("^pid=", v, value = TRUE))))
  machine <- sub("^machine=", "", grep("^machine=", v, value = TRUE))
  if (!length(pid) || is.na(pid) || pid == Sys.getpid()) return(FALSE)
  if (!identical(machine, Sys.info()[["nodename"]])) return(TRUE)   # lancé depuis un autre ordinateur
  if (.Platform$OS.type != "windows") return(FALSE)
  tl <- tryCatch(system2("tasklist", c("/FI", shQuote(paste("PID eq", pid), type = "cmd"), "/NH"), stdout = TRUE),
                 error = function(e) character(0))
  any(grepl(paste0("^r\\S*\\s+", pid, "\\s"), tl, ignore.case = TRUE))   # rsession, rsession-utf8, Rterm...
}

# Empêche la mise en veille de Windows tant que ce calcul tourne (rien n'est
# changé dans les réglages : l'effet s'arrête tout seul avec le calcul).
empecher_veille <- function(verrou) {
  if (.Platform$OS.type != "windows") return(invisible(FALSE))
  ps1 <- file.path(tempdir(), "canobsia_pas_de_veille.ps1")
  writeLines(c(
    "param([int]$p, [string]$f)",
    r"($t = Add-Type -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint e);' -Name Veille -Namespace CanobsIA -PassThru)",
    "$null = $t::SetThreadExecutionState([uint32]2147483649)",
    "while ((Test-Path -LiteralPath $f) -and (Get-Process -Id $p -ErrorAction SilentlyContinue)) { Start-Sleep -Seconds 30 }"),
    ps1)
  ok <- tryCatch({
    system2("powershell", c("-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
                            "-File", shQuote(normalizePath(ps1), type = "cmd"), "-p", Sys.getpid(),
                            "-f", shQuote(normalizePath(verrou), type = "cmd")),
            wait = FALSE, stdout = FALSE, stderr = FALSE)
    TRUE
  }, error = function(e) FALSE)
  if (!ok) note("(mise en veille non bloquée : régler Windows pour ne pas se mettre en veille sur secteur)")
  invisible(ok)
}

# ── 2. Le grand calcul ───────────────────────────────────────────────────────

lancer <- function() {
  if (!dir.exists(base)) arret("Le disque externe n'est pas visible (", base, " introuvable). Le brancher.")
  if (!dir.exists(dir_mosa)) arret("Dossier des mosaïques introuvable : ", dir_mosa)
  if (!preparer_grille()) arret("Grille de Bouamir introuvable dans ", dir_grille, " et ", dir_grille_prepare)
  mosa <- liste_mosaiques()
  points_grille <- file.path(dir_grille, "points_grille_Bouamir.gpkg")
  dates_grille  <- readLines(file.path(dir_grille, "dates_grille_Bouamir.txt"))
  stopifnot(length(dates_grille) == 24)
  avec_grille <- function(site, fichier) site == "Bouamir" && date_de(fichier) %in% dates_grille

  # Fichiers de points de l'étape 4 (cherchés dans base et ses sous-dossiers)
  tous <- list.files(base, pattern = "^points_.*\\.gpkg$", recursive = TRUE, full.names = TRUE)
  tous <- tous[!grepl("features|grille|RGB_mosaics", tous)]
  chemin_points <- sapply(unique(mosa$site), function(s) tous[basename(tous) == paste0("points_", s, ".gpkg")][1])
  if (anyNA(chemin_points)) arret("Fichier de points introuvable sous ", base, " : ",
                                  paste(names(chemin_points)[is.na(chemin_points)], collapse = ", "))

  finie <- function(site, fichier) {
    all(sapply(modeles, function(m) fait_un(file.path(dir_feat, site), m, fichier))) &&
      (!avec_grille(site, fichier) ||
         all(sapply(modeles, function(m) fait_un(file.path(dir_feat_grille, "Bouamir"), m, fichier))))
  }

  # Un seul calcul à la fois
  dir.create(dir_feat, recursive = TRUE, showWarnings = FALSE)
  verrou <- file.path(dir_feat, "CALCUL_EN_COURS.txt")
  if (verrou_actif(verrou))
    stop("Un autre calcul tourne déjà (voir ", verrou, "). S'il n'y en a pas (ordinateur redémarré),",
         " supprimer ce fichier et relancer.", call. = FALSE)
  writeLines(c(paste0("pid=", Sys.getpid()), paste0("machine=", Sys.info()[["nodename"]]),
               paste0("debut=", format(Sys.time()))), verrou)
  termine <- FALSE
  on.exit({
    unlink(verrou)
    if (!termine) note("Calcul arrêté. Pour reprendre : source(\"07b_extraction.R\")")
  }, add = TRUE)
  empecher_veille(verrou)

  # La carte graphique est-elle là ?
  if (!gpu_visible())
    arret("La carte graphique (CUDA) n'est pas visible : le calcul ne démarre pas sur le processeur.\n",
          "  Vérifier que l'ordinateur est sur secteur, puis redémarrer l'ordinateur.")

  # Pilote : les 2 mosaïques déjà calculées avec les mêmes paramètres sont reprises
  for (s in unique(mosa$site)) for (m in modeles) {
    src <- file.path(dir_feat_pilote, s, m); dst <- file.path(dir_feat, s, m)
    if (dir.exists(src) && !dir.exists(dst)) {
      dir.create(dirname(dst), recursive = TRUE, showWarnings = FALSE)
      file.copy(src, dirname(dst), recursive = TRUE)
      note("pilote repris : ", s, " / ", m)
    }
  }

  # Mosaïques absentes du disque : signalées, sautées
  present <- file.exists(chemin_mosaique(mosa$site, mosa$fichier))
  if (any(!present)) note("ATTENTION : ", sum(!present), " mosaïque(s) absente(s) de ", dir_mosa, ", sautée(s) : ",
                          paste(mosa$fichier[!present], collapse = ", "))
  mosa <- mosa[present, ]

  n_tot <- nrow(mosa)
  essais <- setNames(integer(n_tot), mosa$fichier)
  durees <- numeric(0)
  echecs_suite <- character(0)       # mosaïques en échec depuis la dernière réussite
  note("Début : ", sum(mapply(finie, mosa$site, mosa$fichier)), " / ", n_tot, " mosaïques déjà faites ; modèles : ",
       paste(modeles, collapse = ", "))

  repeat {
    if (!dir.exists(base)) arret("Le disque externe n'est plus visible (", base, "). Le rebrancher (il doit être D:).")
    a_faire <- mosa[!mapply(finie, mosa$site, mosa$fichier) & essais[mosa$fichier] < max_essais, ]
    if (nrow(a_faire) == 0) break
    s <- a_faire$site[1]; f <- a_faire$fichier[1]
    essais[f] <- essais[f] + 1
    note("début  ", f, if (essais[f] > 1) paste0("  (essai ", essais[f], ")") else "")
    t0 <- Sys.time()
    res <- tryCatch(
      cia_extract(mosaics    = chemin_mosaique(s, f),
                  crowns     = chemin_points[[s]],
                  out_dir    = file.path(dir_feat, s),
                  id_col     = id_col,
                  keep_cols  = keep_cols,
                  backbones  = modeles,
                  weights    = if (any(modeles %in% names(poids))) poids[intersect(modeles, names(poids))] else NULL,
                  device     = "cuda",            # carte graphique obligatoire : jamais de calcul sur le processeur
                  resolution = resolution, precision = precision, dtype = dtype,
                  extra      = if (avec_grille(s, f))
                                 list(list(crowns = points_grille, out_dir = file.path(dir_feat_grille, "Bouamir"),
                                           id_col = "pt_uid", keep_cols = c("id", "id_pt"), dates = dates_grille))),
      error = function(e) e)
    duree <- as.numeric(difftime(Sys.time(), t0, units = "mins"))

    if (finie(s, f)) {
      echecs_suite <- character(0)
      durees <- c(durees, duree)
      n_fait <- sum(mapply(finie, mosa$site, mosa$fichier))
      reste_h <- (n_tot - n_fait) * median(durees) / 60
      note(sprintf("fini   %s en %.0f min  —  %d / %d faites, reste environ %.0f h (fin vers le %s)",
                   f, duree, n_fait, n_tot, reste_h, format(Sys.time() + reste_h * 3600, "%d/%m %Hh")))
    } else {
      echecs_suite <- unique(c(echecs_suite, f))
      msg <- if (inherits(res, "error")) conditionMessage(res) else
        paste(unique(res$error[res$status == "error"]), collapse = " | ")
      note("ÉCHEC  ", f, " : ", substr(msg, 1, 500))
      if (!dir.exists(base)) arret("Le disque externe n'est plus visible (", base, "). Le rebrancher (il doit être D:).")
      if (!gpu_visible())
        arret("La carte graphique (CUDA) n'est plus visible.\n",
              "  Brancher le secteur, redémarrer l'ordinateur.")
      if (length(echecs_suite) >= max_echecs_suite)
        arret(max_echecs_suite, " mosaïques différentes de suite en échec : problème général à régler.\n",
              "  Voir le journal : ", journal)
    }
  }

  # Bilan
  termine <- TRUE
  fin <- mapply(finie, mosa$site, mosa$fichier)
  note("Bilan : ", sum(fin), " / ", n_tot, " mosaïques faites.")
  if (any(!fin)) {
    note("Mises de côté après ", max_essais, " échecs (relancer le script pour les réessayer) : ",
         paste(mosa$fichier[!fin], collapse = ", "))
  } else {
    note("Grand calcul terminé. Étape suivante : 07c_grille_bouamir.R (partie B), puis 06_modele.R.")
  }
  invisible(fin)
}

lancer()

for (s in unique(liste_mosaiques()$site)) if (dir.exists(file.path(dir_feat, s)))
  print(table(cia_extract_status(file.path(dir_feat, s))[, c("backbone", "status")]))
if (dir.exists(file.path(dir_feat_grille, "Bouamir")))
  print(table(cia_extract_status(file.path(dir_feat_grille, "Bouamir"))[, c("backbone", "status")]))
