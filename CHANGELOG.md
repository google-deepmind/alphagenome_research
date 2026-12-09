# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0]

### Added

-   Support for Python 3.14 and corresponding CI presubmit checks.
-   Activation checkpointing (`hk.remat`) for intermediate AlphaGenome blocks.

### Changed

-   **Breaking:** Restructured `alphagenome_research` into top-level `v1/`
    (`model`, `io`, `evals`, `finetuning`, `protos`) and `common/` (`genome`,
    `splicing`, `one_hot_encoder`, `gene_mask_extractor`) subpackages.
-   Merged stranded tracks for gene-centric variant scores to match default
    AlphaGenome API behavior.
-   Modernized `.pylintrc` and updated type annotations.

## [0.3.0]

### Added

-   Support indel stitching in AlphaGenome variant prediction and enable it by
    default.
-   Support calculating variant score quantiles.
-   Export `.pyi` files for generated protocol buffers.

### Changed

-   Improvements for fine-tuning (per-head loss weights, target smoothing,
    splicing ROPE initialization and BatchNorm training mode)
-   Migrate to use `FastaExtractor` from `alphagenome`.
-   Use `variant.start` to calculate the middle of the center mask.
-   Fix negative strand bug for `score_interval` and `score_variant`.
-   Update type annotations and fix typing errors.

## [0.2.0]

### Added

-   Non-zero mean computation to fine-tuning notebook.
-   Gene LFC loss for GenomeTracksHead.
-   Align alternate predictions for splice junctions when making indel
    predictions.

### Changed

-   Fix splice-site and splice-site usage scoring to use the correct gene mask
    extractor.
-   Only consider splice sites that are within a gene body, and overlaps with
    the provided variant.
-   Pass requested outputs to the model prediction call, significantly reducing
    roofline memory consumption by eliding redundant computation.
-   Pad gene masks in gene scoring. This reduces the number of jit
    recompilations for different numbers of genes.

## [0.1.0]

### Added

-   Add code and notebook example for fine-tuning AlphaGenome.
-   Better support for loading pre-trained model with different heads and
    metadata.

### Changed

-   Various fixes to better align predictions with the AlphaGenome API (e.g.
    metadata column names).
-   Fixed variant extraction to correctly insert variants on the negative
    strand.

## [0.0.1]

Initial release.
