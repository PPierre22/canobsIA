# Installation of the Python environment of canobsIA (canobsia, torch, timm, rasterio), in a conda environment
# separate from the one of canobsR: the deep learning stack (torch + CUDA, several GB) stays out of canobsR.
#
# Design rules (same as canobsR::canobs_setup()):
#  - Windows, macOS and Linux; without administrator rights; never modifies an existing environment;
#  - conda-forge packages only (--override-channels) for Python and the geospatial stack;
#  - torch is installed with pip, from the index that matches the GPU (CUDA) or the CPU;
#  - every step prints [OK], [--] or [!!]; the whole output goes to a log file.

# conda-forge part of the environment (same list as inst/python/environment.yml)
.cia_conda_pkgs <- c("python=3.12", "numpy", "rasterio>=1.3", "geopandas", "scikit-learn", "tqdm", "pyyaml", "pip")
# pip part, installed after torch
.cia_pip_pkgs <- c("timm>=1.0")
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
   cand <- cand[!grepl("\\.bat$", cand, ignore.case = TRUE)]
   if (length(cand)) normalizePath(cand[1], winslash = "/") else NULL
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

#' Installs the Python environment of canobsIA
#'
#' Creates a conda environment (conda-forge) with Python, rasterio and geopandas, then installs torch (GPU or CPU
#' build), timm and, for the legacy feature maps, torchgeo < 0.8. Uses the conda of canobsR if
#' [canobsR::canobs_setup()] was run, or any conda / Miniforge found on the computer.
#'
#' @param envname name of the conda environment.
#' @param conda path of the conda executable, or "auto".
#' @param gpu "auto" (CUDA build of torch if an NVIDIA GPU is found), "cuda" or "cpu".
#' @param torch_index URL of the pip index of torch, or NULL for the default: on Linux the build of PyPI (CUDA
#'   included); on Windows `https://download.pytorch.org/whl/cu128` for a GPU (PyPI only has CPU builds there);
#'   `https://download.pytorch.org/whl/cpu` for the CPU on Windows and Linux. Choose the CUDA version that the
#'   NVIDIA driver supports (see <https://pytorch.org/get-started/locally/>).
#' @param legacy logical. Also installs torchgeo < 0.8, needed by `cia_features(mode = "legacy")`.
#' @param reinstall logical. Removes and recreates the environment.
#' @return The configuration (invisibly), also saved for the next sessions (see [cia_config()]).
#' @export
cia_setup <- function(envname = "canobsia", conda = "auto", gpu = c("auto", "cuda", "cpu"), torch_index = NULL,
                      legacy = TRUE, reinstall = FALSE) {
   gpu <- match.arg(gpu)
   dir.create(.cia_config_dir(), recursive = TRUE, showWarnings = FALSE)
   log <- file.path(.cia_config_dir(), paste0("setup_", format(Sys.time(), "%Y%m%d_%H%M%S"), ".log"))
   old <- options(canobsIA.setup_log = log); on.exit(options(old), add = TRUE)
   .say("info", "full log: ", log)

   .say("step", "conda")
   if (identical(conda, "auto")) conda <- .find_conda()
   if (is.null(conda) || !file.exists(conda)) {
      .say("ko", "no conda found. Run canobsR::canobs_setup() first (it installs Miniforge), or install Miniforge ",
           "(https://conda-forge.org/download/) and give its path: cia_setup(conda = \"...\")")
      stop("conda not found.", call. = FALSE)
   }
   .say("ok", conda)

   .say("step", "environment ", envname)
   envdir <- .conda_env_dir(conda, envname)
   if (!is.null(envdir) && reinstall) {
      .say("info", "removal of ", envdir)
      .run(conda, c("env", "remove", "-y", "-n", envname))
      envdir <- NULL
   }
   if (is.null(envdir)) {
      .say("info", "creation (conda-forge, a few minutes)")
      .run(conda, c("create", "-y", "-n", envname, "--override-channels", "-c", "conda-forge", .cia_conda_pkgs))
      envdir <- .conda_env_dir(conda, envname)
      if (is.null(envdir)) {
         .say("ko", "conda could not create the environment (see the log)")
         stop("Creation of the environment failed.", call. = FALSE)
      }
      .say("ok", "environment created: ", envdir)
   } else .say("ok", "environment already there (reinstall = TRUE recreates it)")
   py <- .env_python_of(envdir)
   if (is.null(py)) stop("No Python in ", envdir, ": run cia_setup(reinstall = TRUE).", call. = FALSE)
   pip <- function(...) .run(py, c("-m", "pip", "install", "--upgrade", ...), env = .env_vars(envdir), echo = FALSE)

   .say("step", "torch")
   if (gpu == "auto") gpu <- if (.has_nvidia_gpu()) "cuda" else "cpu"
   if (is.null(torch_index)) {
      torch_index <- if (gpu == "cpu" && Sys.info()[["sysname"]] != "Darwin") "https://download.pytorch.org/whl/cpu"
                     else if (gpu == "cuda" && .is_windows()) "https://download.pytorch.org/whl/cu128"
                     else ""
   }
   .say("info", "build ", gpu, if (nzchar(torch_index)) paste0(", index ", torch_index), " (several GB for CUDA)")
   r <- pip(c("torch", "torchvision", if (nzchar(torch_index)) c("--index-url", torch_index)))
   if (r$status != 0) {
      .say("ko", "installation of torch failed (see the log). Check the internet access, or choose another ",
           "torch_index (CUDA version supported by the NVIDIA driver).")
      stop("Installation of torch failed.", call. = FALSE)
   }
   .say("ok", "torch installed")

   .say("step", "timm", if (legacy) " and torchgeo (legacy mode)")
   r <- pip(c(.cia_pip_pkgs, if (legacy) .cia_pip_legacy))
   if (r$status != 0) {
      .say("ko", "installation failed (see the log)")
      stop("Installation of timm / torchgeo failed.", call. = FALSE)
   }
   .say("ok", "installed")

   cfg <- list(conda = conda, envname = envname, envdir = envdir, python = py, gpu = gpu,
               torch_index = torch_index, date = Sys.time())
   saveRDS(cfg, .cia_config_file())

   .say("step", "check")
   v <- tryCatch(cia_info(), error = function(e) NULL)
   if (is.null(v)) {
      .say("ko", "python -m canobsia info failed (see the log)")
   } else {
      .say("ok", "Python ", v$python, ", canobsia ", v$canobsia, ", torch ", v$torch, ", timm ", v$timm)
      if (isTRUE(v$cuda_available)) .say("ok", "GPU: ", paste(v$gpus$name, collapse = ", "))
      else .say(if (gpu == "cuda") "ko" else "no", "no CUDA GPU seen by torch: computations on the CPU (slow)")
      cfg$versions <- v
      saveRDS(cfg, .cia_config_file())
   }
   tryCatch(cia_selftest(), error = function(e) .say("ko", conditionMessage(e)))
   invisible(cfg)
}
