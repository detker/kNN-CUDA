run_pipeline <- function(
  data_path = "data.csv",
  lib_path = "libpipe.so",
  K = 3,
  batch_n = 128
) {
  if (!requireNamespace("readr", quietly = TRUE)) {
    stop("Package 'readr' is required but not installed.")
  }
  library(readr)

  if (!is.loaded("launch")) {
    dyn.load(lib_path)
  }

  data <- read_csv(data_path, col_names = FALSE, show_col_types = FALSE)
  mat <- as.matrix(data)
  mat <- t(mat)

  D <- as.integer(nrow(mat))
  N <- as.integer(ncol(mat))
  BATCH_M <- N
  BATCH_N <- as.integer(batch_n)

  RESULT <- matrix(as.double(0), ncol = BATCH_M, nrow = K)

  RESULT <- .Call(
    'launch',
    r_data = mat,
    r_N = N,
    r_D = D,
    r_K = as.integer(K),
    r_BATCH_M = BATCH_M,
    r_BATCH_N = BATCH_N,
    r_RESULT = RESULT
  )

  RESULT <- t(RESULT)

  return(RESULT)
}


result <- run_pipeline(
  data_path = "data.csv",
  lib_path = "libpipe.so",
  K = 3,
  batch_n = 128
)
print(result)

