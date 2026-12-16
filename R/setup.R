# Installation of the Python environment of canobsIA (canobsia, torch, timm, rasterio), in a conda environment
# separate from the one of canobsR: the deep learning stack (torch + CUDA, several GB) stays out of canobsR.
#
# Design rules (same as canobsR::canobs_setup()):
#  - Windows, macOS and Linux; without administrator rights; never modifies an existing environment;
#  - conda-forge packages only (--override-channels) for Python and the geospatial stack;
#  - torch is installed with pip, from the index that matches the GPU (CUDA) or the CPU;
#  - every step prints [OK], [--] or [!!]; the whole output goes to a log file.

# conda-forge part of the environment (same list as inst/python/environment.yml)
# pillow: from conda-forge, otherwise pip installs a wheel of Pillow (dependency of torchvision) whose DLLs conflict
# with those of conda on Windows ("DLL load failed while importing _imaging")
# libblas=*=*openblas + libopenblas pthreads (no OpenMP in OpenBLAS either): numpy / scipy with OpenBLAS, not MKL. MKL loads the OpenMP runtimes of conda-forge
# (libiomp5md.dll + libomp.dll of Library/bin) which conflict with the libiomp5md.dll shipped by torch on Windows
# ("OMP: Error #15", or "WinError 127 ... torch/lib/shm.dll" when numpy is imported before torch).
.cia_conda_pkgs <- c("python=3.12", "numpy", "libblas=*=*openblas", "libopenblas=*=*pthreads*", "rasterio>=1.3", "geopandas", "scikit-learn",
                     "tqdm", "pyyaml", "pip", "truststore", "pillow", "pyarrow")
# packages that must come from conda-forge, never from pip (compiled against the libraries of the environment)
.cia_conda_only <- c("pillow", "numpy", "rasterio", "shapely", "pyproj", "fiona", "pyogrio", "pyarrow")
# pip part, installed after torch
.cia_pip_pkgs <- c("timm>=1.0.20")   # 1.0.20: first timm with DINOv3
.cia_pip_legacy <- c("torchgeo>=0.5,<0.8")

.say <- function(status, ..., log = getOption("canobsIA.setup_log")) {
   tag <- c(ok = "[OK]", no = "[--]", ko = "[!!]", info = "    ", step = "\n==>")[[status]]
   msg <- paste0(tag, " ", paste0(..., collapse = ""))
   message(msg)
   if (!is.null(log)) cat(format(Sys.time(), "%H:%M:%S"), msg, "\n", file = log, append = TRUE)
   invisible(msg)
}

# runs a program; its output goes to the log (and to the console if echo)
.run <- function(cmd, args, echo = FALSE, env = NULL, log = getOption("canobsIA.setup_log")) {
   if (!is.null(log)) cat("\n$", cmd, paste(args, collapse = " "), "\n", file = log, append = TRUE)
   cb <- function(line, proc) {
      if (!is.null(log)) cat(line, "\n", sep = "", file = log, append = TRUE)
      if (isTRUE(echo) && nzchar(trimws(line))) message("      ", substr(trimws(line), 1, 110))
   }
   tryCatch(processx::run(cmd, args, error_on_status = FALSE, env = if (is.null(env)) NULL else c("current", env),
                          stdout_line_callback = cb, stderr_line_callback = cb, windows_hide_window = TRUE),
            error = function(e) list(status = 127L, stdout = "", stderr = conditionMessage(e)))
}

# ---- Miniforge: same approach as canobsR::canobs_setup() (setup.R of canobsR), tested on institutional networks ----
.ascii_no_space <- function(p) !grepl("[^!-~]", p)

# Downloads url to dest. libcurl first; on Windows, then "wininet", which uses the proxy settings of Windows
# (libcurl ignores them: frequent cause of failures on institutional networks). Reasons of failures in the log.
.download <- function(urls, dest, min_size = 1e6) {
   old <- options(timeout = max(3600, getOption("timeout"))); on.exit(options(old), add = TRUE)
   methods <- c("libcurl", if (.is_windows()) "wininet")
   for (u in urls) for (m in methods) {
      ok <- tryCatch(suppressWarnings(utils::download.file(u, dest, mode = "wb", quiet = TRUE, method = m)) == 0,
                     error = function(e) {
                        log <- getOption("canobsIA.setup_log")
                        if (!is.null(log)) cat("download failed (", m, "): ", u, ": ", conditionMessage(e), "\n",
                                               file = log, append = TRUE, sep = "")
                        FALSE
                     })
      if (ok && file.exists(dest) && file.size(dest) >= min_size) return(TRUE)
   }
   FALSE
}

# conda executable (conda.exe on Windows, not conda.bat: it can be run without a shell)
.conda_exe <- function(p) {
   if (is.null(p) || !nzchar(p) || !file.exists(p)) return(NULL)
   if (.is_windows() && grepl("\\.bat$", p, ignore.case = TRUE)) {
      exe <- file.path(dirname(dirname(p)), "Scripts", "conda.exe")
      if (!file.exists(exe)) return(NULL)
      p <- exe
   }
   normalizePath(p, winslash = "/")
}

# same folder as canobsR, so that both packages share one Miniforge
.default_conda_dir <- function() {
   if (.is_windows()) {
      d <- file.path(Sys.getenv("LOCALAPPDATA"), "canobs", "miniforge3")
      # conda packages fail to install under paths with spaces or accents (frequent in Windows user names)
      if (!.ascii_no_space(d) || !nzchar(Sys.getenv("LOCALAPPDATA"))) d <- "C:/canobs-miniforge3"
      gsub("\\\\", "/", d)
   } else path.expand("~/.local/share/canobs/miniforge3")
}

.install_miniforge <- function(path) {
   os <- Sys.info()[["sysname"]]; arch <- Sys.info()[["machine"]]
   arm <- arch %in% c("arm64", "aarch64")
   file <- switch(os,
      Windows = "Miniforge3-Windows-x86_64.exe",
      Darwin = paste0("Miniforge3-MacOSX-", if (arm) "arm64" else "x86_64", ".sh"),
      paste0("Miniforge3-Linux-", if (arm) "aarch64" else "x86_64", ".sh"))
   url <- paste0("https://github.com/conda-forge/miniforge/releases/latest/download/", file)
   inst <- file.path(tempdir(), file)
   .say("info", "download of ", url, " (~90 MB)")
   if (!.download(url, inst, 1e7)) {
      .say("ko", "download of Miniforge failed (no internet access, proxy, firewall?)")
      .say("info", "Download it by hand from https://conda-forge.org/download/ , install it (\"Just Me\"), then run ",
           "cia_setup(conda = \"<miniforge folder>/", if (os == "Windows") "Scripts/conda.exe" else "bin/conda", "\")")
      stop("Download of Miniforge failed.", call. = FALSE)
   }
   if (dir.exists(path) && length(list.files(path))) {
      stop("The folder ", path, " already exists and is not empty: remove it, or give another conda_dir.", call. = FALSE)
   }
   dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
   .say("info", "installation of Miniforge in ", path, " (1-5 min, no administrator rights needed)")
   if (os == "Windows") {
      .run(inst, c("/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=0", "/NoShortcuts=1",
                   "/S", paste0("/D=", gsub("/", "\\\\", path))))
   } else {
      .run("bash", c(inst, "-b", "-p", path))
   }
   conda <- .conda_exe(if (os == "Windows") file.path(path, "Scripts", "conda.exe") else file.path(path, "bin", "conda"))
   if (is.null(conda)) {
      .say("ko", "installation of Miniforge failed (see the log). An antivirus can block it: try again, or install ",
           "Miniforge by hand (https://conda-forge.org/download/).")
      stop("Installation of Miniforge failed.", call. = FALSE)
   }
   conda
}

# conda executable: the one recorded by canobsR (if installed and set up), else the usual places
.find_conda <- function() {
   cand <- character(0)
   if (requireNamespace("canobsR", quietly = TRUE)) {
      cfg <- tryCatch(canobsR::canobs_config(), error = function(e) NULL)
      if (!is.null(cfg$conda)) cand <- c(cand, cfg$conda)
   }
   home <- path.expand("~")
   names <- c("miniforge3", "mambaforge", "miniconda3", "anaconda3", "Miniforge3", "Miniconda3", "Anaconda3")
   if (.is_windows()) {
      la <- Sys.getenv("LOCALAPPDATA")
      roots <- c(file.path(la, "canobs", "miniforge3"), "C:/canobs-miniforge3", file.path(home, names),
                 file.path(la, names), file.path(Sys.getenv("ProgramData", "C:/ProgramData"), names))
      cand <- c(cand, Sys.getenv("CONDA_EXE"), file.path(roots, "Scripts", "conda.exe"), Sys.which("conda"))
   } else {
      roots <- c(path.expand("~/.local/share/canobs/miniforge3"), file.path(home, names), "/opt/miniforge3",
                 "/opt/miniconda3", "/opt/conda")
      cand <- c(cand, Sys.getenv("CONDA_EXE"), file.path(roots, "bin", "conda"), Sys.which("conda"))
   }
   cand <- cand[nzchar(cand) & file.exists(cand)]
   for (c in cand) {
      e <- .conda_exe(c)
      if (!is.null(e)) return(e)
   }
   NULL
}

.conda_env_dir <- function(conda, envname) {
   r <- .run(conda, c("env", "list", "--json"))
   envs <- tryCatch(unlist(jsonlite::fromJSON(r$stdout)$envs), error = function(e) character(0))
   envs <- gsub("\\\\", "/", envs)
   hit <- envs[basename(envs) == envname]
   if (length(hit)) hit[1] else NULL
}

.has_nvidia_gpu <- function() {
   smi <- Sys.which("nvidia-smi")
   if (!nzchar(smi) && .is_windows()) smi <- "C:/Windows/System32/nvidia-smi.exe"
   if (!nzchar(smi) || !file.exists(smi)) return(FALSE)
   r <- .run(smi, "-L")
   r$status == 0 && grepl("GPU", r$stdout)
}

# CA bundle: the certificates of conda (certifi) + the certificate given by the user (e.g. the one of an institution
# whose network inspects HTTPS), so that the sites not inspected stay verifiable too (same as canobsR)
.ca_bundle <- function(cert, conda) {
   root <- dirname(dirname(conda))
   base <- c(file.path(root, "Library", "ssl", "cacert.pem"), file.path(root, "ssl", "cacert.pem"),
             Sys.glob(file.path(root, "Lib", "site-packages", "certifi", "cacert.pem")),
             Sys.glob(file.path(root, "lib", "python3*", "site-packages", "certifi", "cacert.pem")))
   base <- base[file.exists(base)]
   out <- file.path(.cia_config_dir(), "ca_bundle.pem")
   writeLines(c(if (length(base)) readLines(base[1], warn = FALSE), "", readLines(cert, warn = FALSE)), out)
   .say("info", "certificates: ", basename(cert), if (length(base)) " + those of conda", " -> ", out)
   normalizePath(out, winslash = "/")
}

.conda_version <- function(conda) {
   r <- .run(conda, "--version")
   v <- regmatches(r$stdout, regexpr("[0-9]+\\.[0-9]+(\\.[0-9]+)?", r$stdout))
   if (length(v)) v else "0.0"
}

# The few lines of an output of conda or pip that say what went wrong, for the console (all is in the log)
.error_lines <- function(txt, n = 4) {
   l <- trimws(unlist(strsplit(txt, "\n")))
   l <- l[grepl("error|exception|failed|denied|not found|unsatisf|conflict|No matching", l, ignore.case = TRUE) &
          !grepl("^Retrying|notices", l)]
   l <- unique(substr(l, 1, 220))
   utils::tail(l, n)
}

# Explanations of the SSL errors of institutional networks (the IT inspects HTTPS with its own certificate)
.ssl_help <- function(fun = "cia_setup") {
   .say("info", "SSL / certificate errors: the network of your institution probably inspects HTTPS (its certificate ",
        "is not known to conda / pip) or blocks the servers of conda-forge. Options:")
   .say("info", "  - ask the IT for the CA certificate of the institution (.pem or .crt), then ",
        fun, "(ssl_verify = \"C:/path/institution_ca.pem\") (it is remembered for the next runs);")
   .say("info", "  - if canobsR::canobs_setup() worked with such a certificate, cia_setup() reuses it automatically;")
   .say("info", "  - or run ", fun, "() once from another network (the environment then stays installed).")
}

#' Installs the Python environment of canobsIA
#'
#' Creates a conda environment (conda-forge) with Python, rasterio and geopandas, then installs torch (GPU or CPU
#' build), timm and, for the legacy feature maps, torchgeo < 0.8. Uses the conda of canobsR if
#' `canobsR::canobs_setup()` was run, or any conda / Miniforge found on the computer; if there is none, installs
#' Miniforge for the current user, as `canobsR::canobs_setup()` does (same folder: both packages share it), without
#' administrator rights and without changing the PATH.
#'
#' @param envname name of the conda environment.
#' @param conda path of the conda executable. `"auto"`: the conda of canobsR, else one found on this computer, else
#'   Miniforge is installed in `conda_dir`. `"miniforge"`: always the Miniforge of `conda_dir` (installed if absent).
#' @param conda_dir where to install Miniforge. Default: `%LOCALAPPDATA%/canobs/miniforge3` on Windows,
#'   `~/.local/share/canobs/miniforge3` elsewhere (the folder of canobsR), or `C:/canobs-miniforge3` if the Windows
#'   user folder contains spaces or accents.
#' @param ask logical. Asks before installing Miniforge (default: in interactive sessions).
#' @param gpu "auto" (CUDA build of torch if an NVIDIA GPU is found), "cuda" or "cpu".
#' @param torch_index URL of the pip index of torch, or NULL for the default: on Linux the build of PyPI (CUDA
#'   included); on Windows `https://download.pytorch.org/whl/cu128` for a GPU (PyPI only has CPU builds there);
#'   `https://download.pytorch.org/whl/cpu` for the CPU on Windows and Linux. Choose the CUDA version that the
#'   NVIDIA driver supports (see <https://pytorch.org/get-started/locally/>).
#' @param legacy logical. Also installs torchgeo < 0.8, needed by `cia_features(mode = "legacy")`.
#' @param reinstall logical. Removes and recreates the environment.
#' @param ssl_verify certificates used for HTTPS (conda, pip, downloads of the model weights). `"auto"` (default):
#'   the certificate remembered by a previous `cia_setup()` or by `canobsR::canobs_setup()` if any, else the
#'   certificate store of the operating system (it holds the certificates that the IT of an institution installs
#'   when its network inspects HTTPS, the cause of "CondaSSLError ... CERTIFICATE_VERIFY_FAILED"). Or the path of a
#'   CA certificate file (`.pem` or `.crt`, given by the IT), added to the certificates of conda and remembered.
#' @param mirror logical. If conda-forge cannot be reached at `conda.anaconda.org`, try its mirror
#'   `repo.prefix.dev` (same packages).
#' @return The configuration (invisibly), also saved for the next sessions (see [cia_config()]).
#' @export
cia_setup <- function(envname = "canobsia", conda = "auto", conda_dir = NULL, ask = interactive(), gpu = c("auto", "cuda", "cpu"), torch_index = NULL,
                      legacy = TRUE, reinstall = FALSE, ssl_verify = "auto", mirror = TRUE) {
   gpu <- match.arg(gpu)
   dir.create(.cia_config_dir(), recursive = TRUE, showWarnings = FALSE)
   log <- file.path(.cia_config_dir(), paste0("setup_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".log"))
   old <- options(canobsIA.setup_log = log); on.exit(options(old), add = TRUE)
   .say("info", "full log: ", log)
   fail <- function(...) stop(paste0(...), "\nFull log: ", log, call. = FALSE)

   .say("step", "1/4 conda")
   if (is.null(conda_dir)) conda_dir <- .default_conda_dir()
   cbin <- NULL
   if (identical(conda, "miniforge")) {
      cbin <- .conda_exe(file.path(conda_dir, if (.is_windows()) "Scripts/conda.exe" else "bin/conda"))
   } else if (!identical(conda, "auto")) {
      cbin <- .conda_exe(conda)
      if (is.null(cbin)) fail("conda not found at ", conda)
   } else {
      cbin <- .find_conda()
   }
   if (is.null(cbin)) {
      .say("no", if (identical(conda, "miniforge")) "no Miniforge in " else "no conda found on this computer",
           if (identical(conda, "miniforge")) conda_dir)
      if (ask && !isTRUE(utils::askYesNo(paste0("Install Miniforge (conda of conda-forge, ~400 MB on disk) in ",
                                                 conda_dir, "?"))))
         fail("Installation cancelled. cia_setup(conda_dir = ...) installs Miniforge elsewhere; ",
              "cia_setup(conda = ...) uses a conda of your choice.")
      cbin <- .install_miniforge(conda_dir)
   }
   conda <- cbin
   cver <- .conda_version(conda)
   .say("ok", "conda ", cver, ": ", conda)

   # certificates: the one given, else the one remembered by cia_setup() or by canobsR::canobs_setup()
   prev <- cia_config()
   if (identical(ssl_verify, "auto")) {
      cands <- c(prev$ssl_cert, if (requireNamespace("canobsR", quietly = TRUE))
                 tryCatch(canobsR::canobs_config()$ssl_cert, error = function(e) NULL))
      cands <- as.character(unlist(cands))
      cands <- cands[nzchar(cands) & file.exists(cands)]
      if (length(cands)) { ssl_verify <- cands[1]; .say("info", "certificate reused: ", ssl_verify) }
   }
   ssl_cert <- NULL; bundle <- NULL
   if (!identical(ssl_verify, "auto")) {
      if (!file.exists(ssl_verify)) fail("Certificate file not found: ", ssl_verify)
      ssl_cert <- normalizePath(ssl_verify, winslash = "/")
      bundle <- .ca_bundle(ssl_cert, conda)
   }
   # conda: certificate bundle given, else the certificate store of the system (truststore, conda >= 23.9), which
   # holds the certificates that the IT installs on the computers of an institution whose network inspects HTTPS
   ssl_modes <- if (!is.null(bundle)) list(c(CONDA_SSL_VERIFY = bundle))
                else if (numeric_version(cver) >= "23.9") list(c(CONDA_SSL_VERIFY = "truststore"), character(0))
                else list(character(0))
   cenv <- c(CONDA_NUMBER_CHANNEL_NOTICES = "0")

   .say("step", "2/4 Python environment '", envname, "' (conda-forge)")
   envdir <- .conda_env_dir(conda, envname)
   if (!is.null(envdir) && reinstall) {
      .say("info", "removal of ", envdir)
      .run(conda, c("env", "remove", "-y", "-n", envname), env = cenv)
      if (dir.exists(envdir)) unlink(envdir, recursive = TRUE)
      envdir <- NULL
   }
   # runs conda `verb` (create / install) on the environment: conda-forge, then its mirror, with each certificate mode
   conda_pkgs <- function(verb, pkgs = .cia_conda_pkgs, extra = NULL) {
      chans <- c("conda-forge", if (isTRUE(mirror)) "https://repo.prefix.dev/conda-forge")
      r <- list(status = 1L, stdout = "", stderr = ""); ssl_error <- FALSE
      for (ch in chans) {
         for (m in ssl_modes) {
            .say("info", "try: ", if (ch == "conda-forge") "conda-forge (conda.anaconda.org)" else paste("mirror", ch),
                 if (length(m)) paste0(" [certificates: ", m[[1]], "]"), " (a few minutes)")
            r <- .run(conda, c(verb, "-y", "-n", envname, extra, "--override-channels", "-c", ch, pkgs),
                      env = c(cenv, m))
            if (r$status == 0) break
            txt <- paste(r$stdout, r$stderr)
            ssl_error <- ssl_error || grepl("SSL|certificate", txt, ignore.case = TRUE)
            for (l in .error_lines(txt)) .say("info", "  ", l)
            if (verb == "create") .run(conda, c("env", "remove", "-y", "-n", envname), env = cenv)
            if (!grepl("SSL|certificate|truststore|ssl_verify", txt, ignore.case = TRUE)) break
         }
         if (r$status == 0) break
      }
      if (r$status != 0) {
         .say("ko", "conda could not ", if (verb == "create") "create" else "update", " the environment.")
         if (ssl_error) .ssl_help()
         else .say("info", "Frequent causes: no internet / proxy, antivirus, disk full. See the log.")
         fail(if (verb == "create") "Creation" else "Update", " of the Python environment failed",
              if (ssl_error) " (SSL certificate error: see the options above)" else "", ".")
      }
      invisible(r)
   }
   if (is.null(envdir)) {
      conda_pkgs("create")
      envdir <- .conda_env_dir(conda, envname)
      if (is.null(envdir)) fail("conda reported no error, but the environment ", envname, " is not there.")
      .say("ok", "environment created: ", envdir)
   } else {
      .say("ok", "environment already there: ", envdir, " (reinstall = TRUE recreates it)")
      # an environment made by an earlier cia_setup(): packages that pip installed over those of conda-forge (a
      # Pillow wheel next to the DLLs of conda: "DLL load failed while importing _imaging") are given back to conda
      py0 <- .env_python_of(envdir); bad <- character(0)
      if (!is.null(py0)) {
         chk <- paste0("import importlib.metadata as m\n",
                       "for p in ", paste0("('", paste(.cia_conda_only, collapse = "','"), "',)"), ":\n",
                       "    try:\n        d = m.distribution(p)\n",
                       "        if (d.read_text('INSTALLER') or '').strip() == 'pip': print(p)\n",
                       "    except Exception: pass\n")
         r <- .run(py0, c("-c", chk), env = .env_vars(envdir))
         bad <- intersect(trimws(strsplit(r$stdout, "\n")[[1]]), .cia_conda_only)
         if (length(bad)) {
            .say("info", "installed by pip over conda-forge, given back to conda: ", paste(bad, collapse = ", "))
            .run(py0, c("-m", "pip", "uninstall", "-y", bad), env = .env_vars(envdir))
         }
      }
      .say("info", "update of the conda-forge packages")
      conda_pkgs("install")
      # pip may have written over files of conda packages: those are reinstalled from conda-forge
      if (length(bad)) conda_pkgs("install", pkgs = bad, extra = "--force-reinstall")
      .say("ok", "conda-forge packages up to date")
   }
   py <- .env_python_of(envdir)
   if (is.null(py)) fail("No Python in ", envdir, ": run cia_setup(reinstall = TRUE).")

   # pip uses the certificate store of the system (truststore: pip >= 24.2), or the bundle given
   penv <- c(.env_vars(envdir), if (!is.null(bundle)) c(PIP_CERT = bundle, SSL_CERT_FILE = bundle,
                                                        REQUESTS_CA_BUNDLE = bundle))
   pip <- function(what, ...) {
      r <- .run(py, c("-m", "pip", "install", "--upgrade", "--disable-pip-version-check", ...), env = penv)
      if (r$status != 0) {
         txt <- paste(r$stdout, r$stderr)
         .say("ko", "installation of ", what, " failed:")
         for (l in .error_lines(txt)) .say("info", "  ", l)
         if (grepl("SSL|certificate", txt, ignore.case = TRUE)) .ssl_help()
         fail("Installation of ", what, " failed.")
      }
      invisible(r)
   }

   .say("step", "3/4 torch")
   if (gpu == "auto") gpu <- if (.has_nvidia_gpu()) "cuda" else "cpu"
   if (is.null(torch_index)) {
      torch_index <- if (gpu == "cpu" && Sys.info()[["sysname"]] != "Darwin") "https://download.pytorch.org/whl/cpu"
                     else if (gpu == "cuda" && .is_windows()) "https://download.pytorch.org/whl/cu128"
                     else ""
   }
   .say("info", "build ", gpu, if (nzchar(torch_index)) paste0(", index ", torch_index),
        if (gpu == "cuda") " (2-3 GB, 5-20 min)")
   pip("torch", c("torch", "torchvision", if (nzchar(torch_index)) c("--index-url", torch_index)))
   .say("ok", "torch installed")
   pip(paste(c("timm", if (legacy) "torchgeo"), collapse = " and "), c(.cia_pip_pkgs, if (legacy) .cia_pip_legacy))
   .say("ok", "timm", if (legacy) " and torchgeo", " installed")

   cfg <- list(conda = conda, envname = envname, envdir = envdir, python = py, gpu = gpu, torch_index = torch_index,
               ssl_cert = ssl_cert, ca_bundle = bundle, date = format(Sys.time()), log = log)
   saveRDS(cfg, .cia_config_file())

   .say("step", "4/4 check")
   v <- tryCatch(cia_info(), error = function(e) { .say("ko", conditionMessage(e)); NULL })
   if (!is.null(v)) {
      errs <- v[grepl("_error$", names(v)) & !names(v) %in% c("device_error")]
      for (n in names(errs)) .say("ko", "import of ", sub("_error$", "", n), " failed: ", errs[[n]])
      if (length(errs)) .say("info", "Repair: canobsIA::cia_setup() again (it reinstalls the packages from conda-forge), ",
                             "or cia_setup(reinstall = TRUE).")
      .say("ok", "Python ", v$python, ", canobsia ", v$canobsia, ", torch ", v$torch, ", timm ", v$timm)
      if (isTRUE(v$cuda_available)) .say("ok", "GPU: ", paste(v$gpus$name, collapse = ", "))
      else .say(if (gpu == "cuda") "ko" else "no", "no CUDA GPU seen by torch: computations on the CPU (slow)",
                if (gpu == "cuda") ". Try another CUDA build: cia_setup(reinstall = TRUE, torch_index = \"https://download.pytorch.org/whl/cu126\")")
      cfg$versions <- v
      saveRDS(cfg, .cia_config_file())
   }
   st <- tryCatch(cia_selftest(), error = function(e) { .say("ko", conditionMessage(e)); FALSE })
   omp <- tryCatch(.cia_python(c("-c", paste0("import json, canobsia.openmp as o, numpy, torch; ",
                                                "print(json.dumps({'conflict': o.conflict(), 'runtimes': o.loaded()}))")),
                               echo = FALSE), error = function(e) NULL)
   omp <- tryCatch(jsonlite::fromJSON(utils::tail(strsplit(trimws(omp$stdout), "\n")[[1]], 1)), error = function(e) NULL)
   if (is.null(omp)) .say("ko", "numpy + torch cannot be imported together: see canobsIA::cia_openmp_report()")
   else if (isTRUE(omp$conflict)) .say("ko", "two OpenMP runtimes loaded by numpy + torch: ",
                                      paste(basename(omp$runtimes), collapse = ", "), " (see cia_openmp_report())")
   else .say("ok", "OpenMP: ", paste(unique(basename(omp$runtimes)), collapse = ", "))
   .say("ok", "configuration saved in ", .cia_config_file())
   if (!isTRUE(st)) warning("The self-test of the Python environment failed (see above): cia_features() will not work. ",
                            "Run cia_setup() again, or cia_setup(reinstall = TRUE). Log: ", log, call. = FALSE)
   invisible(cfg)
}
