#!/usr/bin/env Rscript
library(reticulate)
args = commandArgs(trailingOnly=TRUE)
if (length(args) != 4) {
  stop("Usage: run_AttSBM.r attributes.npy network.npy initial_labels.npy predictions.npy")
}

script_arg = commandArgs(trailingOnly=FALSE)
script_path = sub("^--file=", "", script_arg[grep("^--file=", script_arg)])
source(file.path(dirname(normalizePath(script_path)), "..", "AttributedSBM", "FitAttribute.R"))

np <- import("numpy")
print(args)
# data reading
att <- np$load(args[1])
net <- np$load(args[2])
z_init <- np$load(args[3])
Out <- FitAttribute(net,att,0,z_init)
np$save(args[4], Out$Comm)
