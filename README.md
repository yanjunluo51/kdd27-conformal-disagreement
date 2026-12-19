# Conformal Risk Control for Cross-Model Disagreement in LLM-Based Decisions

Code, frozen model outputs, and the extended appendix for the KDD 2027 Research Track paper of the same title.

## Contents

| Path | Content |
|---|---|
| `extended_appendix.pdf` | Extended Appendix A–H, cited in the paper. Unprefixed table, figure, section, and equation numbers in it refer to the main paper. |
| `extended_appendix_source/` | LaTeX source of the extended appendix, with its figures and bibliography. Run pdflatex, bibtex, and pdflatex twice to rebuild the PDF. |
| `artifact/` | Main reproducibility package. It reproduces the firm-panel and simulation analyses, the RewardBench 2 audits with all 99 subensembles, and the RewardBench v1 audit (Sections 3–5 and Extended Appendices A–G). |
| `review_analyses/` | Analyses added during review (Tables 7 and 8 of the paper and Extended Appendix H). |
| `run_all.sh` | One command for every analysis above. |

## Reproduction

```bash
PYTHON=python3 ./run_all.sh
```

The chain makes no model or API calls. It needs Python 3.9 or newer with numpy, scipy, matplotlib, and pytest.
The locked environment is in `artifact/ENVIRONMENT.md`. The scripts in `artifact/` exit with a nonzero status
when a reproduced value differs from its locked expected value.

## Data availability

- Frozen model outputs for the firm panel, the RewardBench audits, and the pinned Vertex AI runs are included.
- Firm-level financial attributes derive from licensed CSMAR data and are withheld. The firm files list only
  pseudonymized identifiers and sampling strata, which every reported analysis uses.
  `artifact/DATA_STATEMENT.md` gives the sampling design and the source-pool digest.
- The raw text of model responses is withheld because it restates the firm attributes. The parsed scores are included.
- RewardBench upstream score files are not redistributed. Their revisions and SHA-256 digests are recorded, and
  `artifact/scripts/rewardbench2_gold.py --download` rebuilds the RewardBench 2 votes from the public files.
  `artifact/scripts/rewardbench2_single_on_selected.py --download` recomputes the single-model comparison of Extended Appendix C.

Code is released under the MIT License in `artifact/LICENSE_CODE`.
Data and archived outputs remain subject to `artifact/DATA_STATEMENT.md` and the upstream terms.
