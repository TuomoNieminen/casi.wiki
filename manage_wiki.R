
# Update wiki .md files and push to github
# ----------------------------------------

# create md files from Rmd files
files <- list.files(path = "../casi/solutions", pattern = ".Rmd$", full.names = TRUE, recursive = TRUE)
mdfiles <- sapply(files, rmarkdown::render, quiet = TRUE, output_dir = getwd(), output_format = "github_document")

# commit and push
system("git add -A")
system("git commit -m 'programmatically update wiki'")
system("git push")
