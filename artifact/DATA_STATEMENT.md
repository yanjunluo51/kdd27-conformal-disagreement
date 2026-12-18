# Data statement

## Frozen outputs

All model outputs in this package were collected before analysis and are
treated as immutable inputs. The reproduction script performs no API calls.
Model aliases correspond to the four model families stated in the manuscript.

## Pseudonymization

Exchange-listed company codes and names were replaced by `F001`--`F075`. The
real-adoption stress-test identifiers were replaced by `R001`--`R024`, and the
larger observed-adoption side-audit identifiers by `V001`--`V030`. No reverse
mapping is distributed.

The firm files list only the pseudonymized identifiers, sampling strata, and
observed-adoption labels. The financial attributes shown to the models derive
from licensed CSMAR data and are withheld. The package contains no author names,
affiliations, email addresses, personal paths, API credentials, repository
accounts, acknowledgments, or funding identifiers.

The 75-firm panel is quota-designed rather than representative. A fixed proxy
`z(log assets) + industry weight + z(ROA) - z(leverage)` was computed in a
636-firm emissions-intensive-sector pool using source-pool moments of that
pool. The panel retains the 25 highest and 25 lowest proxy values and the
minimum-spread contiguous 25-firm window among the remaining ranks.
`sampling_stratum` retains the historical internal names for these high-proxy,
low-proxy, and close-call construction groups. They are not outcome labels.

The licensed 636-firm source and derived pool are not redistributed. The
artifact instead publishes the exact standardization moments, six industry
weights, eligibility and selection rules, and SHA-256 digest of the author's
frozen derived pool in `data/sampling_design.json`. It also provides
`scripts/prepare_firm_panel.py`, which reconstructs the selection for a licensed
user who supplies a compatible pool. The public package therefore reproduces
all analyses on the selected panel from frozen outputs and documents the
source-to-panel construction. Checking the panel attributes, source-pool
membership, or ranking requires licensed data. The proxy is
not a gold label for engineering CCUS readiness.

## Redistribution

The licensed CSMAR source data, the derived 636-firm pool, and the firm-level
financial attributes of the released panels are not redistributed.

## RewardBench 2 derived data

The package does not redistribute RewardBench response text or the large
per-candidate score files. It includes only derived binary model votes, global
prompt-level split assignments, prompt identifiers, and gold preference labels
needed to reproduce the reported audits. The 1,763 prompts outside the official
`Ties` subset undergo one independently seeded global pseudorandom permutation
and are split once before pair expansion; correlated pairs
are aggregated to one loss per prompt for CRC calibration. The source dataset,
immutable revision, eight file paths,
and SHA-256 digests are recorded in `outputs/rewardbench2_panel8_gold.json`; the
four-model sensitivity is recorded separately in `outputs/rewardbench2_gold.json`. Users may
re-download the upstream files under their original terms with
`scripts/rewardbench2_gold.py --download`.

All 99 even subensembles are evaluated on the same 2,632 held-out pairs. The
benchmark's gold structure is used upstream to construct the gold-versus-
rejected pairs. For each fixed pair collection and subensemble, the CRC
threshold is selected solely from cross-model instability; the `gold_label`
field is not an input to threshold selection. Gold labels are used after
threshold selection only to evaluate accuracy and error among selected pairs
and to compute the reported accuracy comparators. Thus the label-free step is
threshold calibration, not pair construction. The subensemble output audits
ensemble sensitivity within the frozen eight-model pool; it is not a search
for a favorable ensemble and does not validate the reference-fitted score map
used in the firm experiment.
