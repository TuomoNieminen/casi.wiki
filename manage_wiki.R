
# Update wiki .md files and push to github
# ----------------------------------------

# create md files from Rmd files
path <- c("../casi/solutions", "../casi/exercises")
files <- list.files(path = path, pattern = ".Rmd$", full.names = TRUE, recursive = TRUE)
mdfiles <- sapply(files, rmarkdown::render, quiet = TRUE, output_format = "github_document")

# move files
file.rename(mdfiles, file.path(getwd(), basename(mdfiles)))

dependencies <- paste0(tools::file_path_sans_ext(files), "_files")
dependencies <- dependencies[dir.exists(dependencies)]
for(dep in dependencies) {
  target <- file.path(getwd(), basename(dep))
  unlink(target, recursive = TRUE)
  system( paste0("mv -if -v ", dep, "/*", "  ", target))
  unlink(dep, recursive = TRUE)
}

# commit and push
system("git add -A")
system("git commit -m 'programmatically update wiki'")
system("git push")
