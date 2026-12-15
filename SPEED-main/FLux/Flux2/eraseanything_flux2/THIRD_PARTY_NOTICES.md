# Third-Party Notices

This package adapts the training structure and loss definitions from:

- EraseAnything, `tomguluson92/eraseanything`
- Source commit: `67d8c0bd5b153ff0e394b45e893b6671bc40e30b`
- Upstream license: Apache License 2.0

FLUX.2 loading, latent packing, scheduler, LoRA serialization, and attention
processor interfaces are adapted from Hugging Face Diffusers:

- Diffusers, `huggingface/diffusers`
- Reference version: `0.39.0`
- Upstream license: Apache License 2.0

The vendored `diffusers/` and `peft/` trees from EraseAnything are intentionally
not copied into this package.
