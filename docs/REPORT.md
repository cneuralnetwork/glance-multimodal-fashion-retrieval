# Glance submission report source notes

The final submission document is generated from `docs/submission.tex` into `output/pdf/glance_multimodal_fashion_retrieval.pdf`.

The report intentionally distinguishes:

- the measured 22-query, 700-image Fashionpedia validation benchmark;
- the completed 1,000-image full-corpus indexing workflow; and
- the five synthetic, disclosed official-prompt probes, which are only an acceptance check.

The measured benchmark uses official garment categories and palette-derived colors. It does not claim
human-audited context/location performance. Baseline and post-LoRA result files live in
`artifacts/evaluation/` and the completed adapter manifest lives in
`artifacts/fashionclip-lora-5000-e1/`.
