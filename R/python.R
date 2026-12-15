# How canobsIA runs its Python code (canobsia), on the model of canobsR (canobspy).
#
# Python always runs in a separate process (python -m canobsia ...), with the conda environment created by
# cia_setup(), never inside the R session (no reticulate):
#  - R (terra, sf) and Python (GDAL / PROJ of conda-forge, CUDA libraries of torch) load different versions of
#    the same libraries: in the same process they can conflict;
#  - a crash of Python (GPU out of memory, CUDA driver) leaves R alive, and Esc / Ctrl+C in R stops the process;
#  - long computations (feature maps of a whole series of mosaics) can be run the same way on a GPU server,
#    without R: python -m canobsia features ...

.cia_config_dir <- function() gsub("\\\\", "/", tools::R_user_dir("canobsIA", which = "config"))
.cia_config_file <- function() file.path(.cia_config_dir(), "config.rds")

#' Configuration saved by cia_setup()
#'
#' @return A list (`conda`, `envname`, `envdir`, `python`, `gpu`, `versions`, ...), or NULL if [cia_setup()] has
#'   never been run on this computer.
#' @export
cia_config <- function() {
   f <- .cia_config_file()
   if (file.exists(f)) readRDS(f) else NULL
}

.is_windows <- function() .Platform$OS.type == "windows"

# python executable of a conda environment folder
.env_python_of <- function(envdir) {
   p <- if (.is_windows()) file.path(envdir, "python.exe") else file.path(envdir, "bin", "python")
   if (file.exists(p)) normalizePath(p, winslash = "/") else NULL
}

# Environment variables of an activated conda environment (what "conda activate" does), for the child process
.env_vars <- function(envdir) {
   envdir <- normalizePath(envdir, winslash = "/", mustWork = FALSE)
   if (.is_windows()) {
      bins <- file.path(envdir, c("", "Library/mingw-w64/bin", "Library/usr/bin", "Library/bin", "Scripts", "bin"))
      share <- file.path(envdir, "Library", "share")
   } else {
      bins <- file.path(envdir, "bin")
      share <- file.path(envdir, "share")
   }
   path <- paste(c(normalizePath(bins, winslash = "\\", mustWork = FALSE), Sys.getenv("PATH")),
                 collapse = .Platform$path.sep)
   v <- c(PATH = path, CONDA_PREFIX = envdir, PYTHONNOUSERSITE = "1", PYTHONIOENCODING = "utf-8",
          PYTHONUNBUFFERED = "1", PYTHONHOME = "",
          # canobsia is run from the R package itself: always the version of the installed canobsIA
          PYTHONPATH = normalizePath(system.file("python", package = "canobsIA"), winslash = "/", mustWork = FALSE))
   for (x in list(c("GDAL_DATA", "gdal"), c("PROJ_DATA", "proj"), c("PROJ_LIB", "proj"))) {
      d <- file.path(share, x[2])
      v[x[1]] <- if (dir.exists(d)) d else ""
   }
   v["GDAL_DRIVER_PATH"] <- ""
   # certificate bundle given to cia_setup() (network that inspects HTTPS): used by the downloads of the weights
   # two OpenMP runtimes (torch of pip: libiomp5md; conda-forge: libomp) in the same process: allowed only on request,
   # after checking with cia_selftest() that the results stay exact (see ?cia_openmp_report)
   if (isTRUE(getOption("canobsIA.openmp_duplicate"))) v["KMP_DUPLICATE_LIB_OK"] <- "TRUE"
   b <- cia_config()$ca_bundle
   if (!is.null(b) && file.exists(b)) v[c("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")] <- b
   v
}

# Runs python of the environment with args; output shown live and appended to `log`; returns processx::run() result
.cia_python <- function(args, python = NULL, envdir = NULL, echo = TRUE, log = NULL, error_on_status = FALSE,
                        timeout = Inf) {
   if (is.null(python)) {
      cfg <- cia_config()
      if (is.null(cfg) || is.null(cfg$python) || !file.exists(cfg$python))
         stop("The Python environment of canobsIA is not installed (or has moved): run canobsIA::cia_setup() once.",
              call. = FALSE)
      python <- cfg$python; envdir <- cfg$envdir
   }
   if (is.null(envdir)) envdir <- if (.is_windows()) dirname(python) else dirname(dirname(python))
   cb <- function(line, proc) {
      if (echo) cat(line, "\n", sep = "")
      if (!is.null(log)) cat(line, "\n", sep = "", file = log, append = TRUE)
   }
   # -P: the current folder is not put first in the search path of the modules (a folder named canobsia in the
   # working directory of R cannot replace the canobsia of the package)
   processx::run(python, c("-u", "-P", args), env = c("current", .env_vars(envdir)), error_on_status = error_on_status,
                 stdout_line_callback = cb, stderr_line_callback = cb, timeout = timeout,
                 windows_hide_window = TRUE, cleanup_tree = TRUE)
}

.canobsia_dir <- function() normalizePath(system.file("python", "canobsia", package = "canobsIA"), winslash = "/",
                                          mustWork = FALSE)
.same_dir <- function(a, b) {
   a <- normalizePath(a, winslash = "/", mustWork = FALSE); b <- normalizePath(b, winslash = "/", mustWork = FALSE)
   if (.is_windows()) tolower(a) == tolower(b) else a == b
}
.check_origin <- function(origin) {
   if (!is.null(origin) && !.same_dir(origin, .canobsia_dir()))
      warning("Python loaded canobsia from ", origin, ", not from the installed canobsIA (", .canobsia_dir(), "): ",
              "another copy of canobsia is found first (PYTHONPATH, or a package installed in the environment).",
              call. = FALSE)
   invisible(TRUE)
}

# Calls canobsia.<module>.<fun>(...) in the Python environment of canobsIA and returns its result (from JSON).
# Arguments are sent as JSON: NULL -> not sent (Python default), length-1 vectors -> scalars, I() or as.list() for lists.
.cia_call <- function(module, fun, ..., .echo = TRUE) {
   args <- list(...)
   args <- args[!vapply(args, is.null, TRUE)]
   fa <- tempfile("cia_args_", fileext = ".json"); fr <- tempfile("cia_res_", fileext = ".json")
   on.exit(unlink(c(fa, fr)), add = TRUE)
   if (length(args)) jsonlite::write_json(args, fa, auto_unbox = TRUE, null = "null", na = "null", digits = NA)
   else writeLines("{}", fa)
   res <- .cia_python(c("-m", "canobsia", "call", module, fun, fa, fr), echo = .echo, log = getOption("canobsIA.log"))
   if (!file.exists(fr)) {
      .stop_openmp(res)
      stop("Python stopped before the end of canobsia.", module, ".", fun, "() (exit status ", res$status,
           "). See the messages above.", call. = FALSE)
   }
   out <- jsonlite::read_json(fr, simplifyVector = FALSE)
   .check_origin(out$origin)
   if (!isTRUE(out$ok)) {
      hint <- if (grepl("ImportError|DLL load failed|ModuleNotFoundError", out$error))
         "\nThe Python environment is incomplete or damaged: run canobsIA::cia_setup() again to repair it."
      stop("canobsia.", module, ".", fun, "(): ", out$error, hint, call. = FALSE)
   }
   out$result
}

# Python stopped by the Intel OpenMP runtime (OMP: Error #15): explanation and what to do
.stop_openmp <- function(res) {
   if (grepl("OMP: Error #15", paste(res$stdout, res$stderr), fixed = TRUE))
      stop("Python was stopped by a conflict of OpenMP runtimes (OMP: Error #15): torch (installed by pip) brings ",
           "libiomp5md.dll and a package of conda-forge brings libomp.dll, and both were started in the same process.\n",
           "  - see which library brings which runtime: canobsIA::cia_openmp_report()\n",
           "  - to allow both (results checked by the self-test): options(canobsIA.openmp_duplicate = TRUE), then ",
           "canobsIA::cia_selftest() before running the computation again.", call. = FALSE)
   invisible(NULL)
}

#' Diagnosis of the OpenMP runtimes (OMP: Error #15)
#'
#' Imports the libraries of the environment one by one (numpy, Pillow, rasterio, torch, timm, scikit-learn,
#' geopandas, torchgeo), runs a small computation with each, and lists the OpenMP runtimes that each one loads. On
#' Windows, torch from pip brings the Intel runtime (libiomp5md.dll); if a conda-forge package brings the LLVM one
#' (libomp.dll) and both start in the same process, Python stops with "OMP: Error #15". The diagnosis allows both
#' runtimes so that it can go to the end.
#'
#' When the conflict is confirmed, `options(canobsIA.openmp_duplicate = TRUE)` allows both runtimes in the
#' computations of canobsIA (variable KMP_DUPLICATE_LIB_OK of the Intel runtime). This is not the default: Intel
#' does not guarantee it. [cia_selftest()] then checks that a feature map of a known image is still exact.
#'
#' @return A list: `steps` (new runtimes at each step), `runtimes`, `conflict` (TRUE if libiomp5md and libomp are
#'   both loaded).
#' @export
cia_openmp_report <- function() {
   old <- options(canobsIA.openmp_duplicate = TRUE); on.exit(options(old), add = TRUE)
   r <- .cia_python(c("-m", "canobsia", "openmp"), echo = TRUE)
   res <- tryCatch(jsonlite::fromJSON(utils::tail(strsplit(trimws(r$stdout), "\n")[[1]], 1)), error = function(e) NULL)
   if (is.null(res)) stop("The diagnosis stopped before the end (see the messages above).", call. = FALSE)
   if (isTRUE(res$conflict)) message("[!!] conflict: Intel (libiomp5md) and LLVM (libomp) OpenMP runtimes both loaded")
   else message("[OK] no conflict of OpenMP runtimes")
   invisible(res)
}

#' Versions of the Python environment of canobsIA
#'
#' Python, canobsia, torch (and its CUDA build), timm, torchgeo, rasterio, and the GPUs seen by torch.
#'
#' @return A list.
#' @export
cia_info <- function() {
   r <- .cia_python(c("-m", "canobsia", "info"), echo = FALSE)
   if (r$status != 0) stop("python -m canobsia info failed:\n", r$stderr, call. = FALSE)
   jsonlite::fromJSON(utils::tail(strsplit(trimws(r$stdout), "\n")[[1]], 1))
}

#' Self-test of the Python environment
#'
#' Computes the feature map of a small synthetic mosaic with an untrained DINOv2 (no download): checks that torch,
#' timm and rasterio work together on the default device.
#'
#' @return TRUE (invisibly) if the test passed; an error otherwise.
#' @export
cia_selftest <- function() {
   r <- .cia_python(c("-m", "canobsia", "selftest"), echo = FALSE)
   if (r$status != 0) .stop_openmp(r)
   res <- tryCatch(jsonlite::fromJSON(utils::tail(strsplit(trimws(r$stdout), "\n")[[1]], 1)), error = function(e) NULL)
   if (is.null(res) || !isTRUE(res$ok))
      stop("Self-test of canobsia failed: ", if (!is.null(res$error)) res$error else paste0("\n", r$stdout, r$stderr),
           call. = FALSE)
   message("[OK] canobsia self-test passed on ", res$device, " (", res$seconds, " s; exact values checked",
           if (isTRUE(res$openmp_conflict)) ", two OpenMP runtimes allowed" else "", ")")
   invisible(TRUE)
}
