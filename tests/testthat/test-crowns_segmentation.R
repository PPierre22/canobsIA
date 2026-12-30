test_that("CanopyRS is asked for when it is not installed", {
   tmp <- tempfile("cfg"); dir.create(tmp)
   old <- Sys.getenv("R_USER_CONFIG_DIR", NA); Sys.setenv(R_USER_CONFIG_DIR = tmp)
   on.exit(if (is.na(old)) Sys.unsetenv("R_USER_CONFIG_DIR") else Sys.setenv(R_USER_CONFIG_DIR = old))
   expect_error(cia_crowns_segmentation(tempfile(), tempdir()), "cia_canopyrs_setup")
   expect_error(cia_canopyrs_setup(), "Choose the folder")
})

test_that("the vote refuses failed mosaics and folders without crowns", {
   tmp <- tempfile("vote"); dir.create(tmp)
   d <- data.frame(mosaic = c("a.tif", "b.tif"), output = c("a", "b"), status = c("ok", "error: x"))
   expect_error(cia_crowns_vote(d, file.path(tmp, "v.gpkg")), "b.tif")
   expect_error(cia_crowns_vote(tmp, file.path(tmp, "v.gpkg")), "No file")
})
