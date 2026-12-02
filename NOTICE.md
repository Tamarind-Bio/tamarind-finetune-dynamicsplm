# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/DynamicsPLM-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| DynamicsPLM (kalifadan/DynamicsPLM @ 778714a7) | MIT, Copyright (c) 2023 westlake-repl | https://github.com/kalifadan/DynamicsPLM | vendored subset in `dynamicsplm/` (see `dynamicsplm/VENDORED.md`); licence text in `third_party/DynamicsPLM-LICENSE-MIT.txt` |
| SaProt 650M weights (westlake-repl/SaProt_650M_AF2) | MIT (Hugging Face model tag) | https://huggingface.co/westlake-repl/SaProt_650M_AF2 | weights; not stored in this repository |
| BioEmu (microsoft/bioemu) | MIT (Hugging Face model tag; the code's licence is from the built-in image's Dockerfile comment, not queried) | https://huggingface.co/microsoft/bioemu | weights; not stored in this repository |
| AlphaFold2 parameters | CC-BY-4.0 (attribution required; google-deepmind/alphafold README) | https://github.com/google-deepmind/alphafold | weights; not stored in this repository |
| foldseek (steineggerlab/foldseek) | GPL-3.0 | https://github.com/steineggerlab/foldseek | OPEN: used as a separate executable in the image, not linked or vendored; needs a human look before this repo or image is public |
