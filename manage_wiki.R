
# Update wiki .md files and push to github
# ----------------------------------------

# create md files from Rmd files
path <- "../casi/solutions"
files <- list.files(path = path, pattern = ".Rmd$", full.names = TRUE, recursive = TRUE)
mdfiles <- sapply(files, rmarkdown::render, quiet = TRUE, output_format = "github_document")
dependencies <- paste0(tools::file_path_sans_ext(files), "_files")

all_files <- c(mdfiles, dependencies)
newnames <- file.path(getwd(), basename(all_files))
file.rename(all_files, newnames)

# commit and push
system("git add -A")
system("git commit -m 'programmatically update wiki'")
system("git push")
