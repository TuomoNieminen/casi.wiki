# This script knits .Rmd files to .md files and git pushes the changes.


# Create table of contents for .md files
# ----------------------------------------------

# add a table of contents to an md file
add_toc <- function(mdfile) {
  con <- file(mdfile, "r+")
  lines <- readLines(con)
  toc <- create_toc(lines)
  writeLines(c(toc, "\n", lines), con = con)
  close(con)
  invisible(toc)
}

# create a character vector of table of contents
create_toc <- function(lines) {
  lines <- lines[grepl("^#*# ", lines)]
  depths <- nchar(stringr::str_extract(lines, "^#*#"))
  offset <- min(depths)
  sapply(lines, create_tocline, offset = offset)
}
# Create a single line for a table of contents:
# The line is indented with double whitespace 
# for every "#" character at the front of the line, 
# minus offset (= smallest header in toc)
# "<INDENT>* [header_name](#header-name)"
create_tocline <- function(line, offset) {
  depth <- nchar(stringr::str_extract(line, "^#*#"))
  ident <- paste(rep("  ", depth - offset), collapse ="")
  header <- trimws(gsub("^#*#", "", line))
  link <- tolower(stringr::str_replace(header, " ", "-"))
  paste0(ident, "* " ,"[", header, "]", "(#", link, ")")
}


# Update wiki .md files and push to github
# ----------------------------------------

# create md files from Rmd files
files <- list.files(path = "../casi/solutions", pattern = ".Rmd$", full.names = TRUE, recursive = TRUE)
mdfiles <- sapply(files, knitr::knit, quiet = TRUE)
for(mdfile in mdfiles)
  add_toc(mdfile)

# commit and push
system("git add -A")
system("git commit -m 'programmatically update wiki'")
system("git push")
