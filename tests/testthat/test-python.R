test_that("the Python package is shipped with the R package", {
   expect_true(file.exists(system.file("python", "canobsia", "__main__.py", package = "canobsIA")))
})

test_that("the environment variables point to the shipped canobsia", {
   v <- canobsIA:::.env_vars(tempdir())
   expect_true(grepl("python", v[["PYTHONPATH"]]))
   expect_equal(v[["PYTHONNOUSERSITE"]], "1")
})

test_that("feature maps of a synthetic mosaic (needs cia_setup())", {
   skip_if(is.null(cia_config()), "Python environment not installed")
   skip_on_cran()
   expect_true(cia_selftest())
})
