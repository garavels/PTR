# Thesis edit changelog

Edits target the 30-page-excluding-bibliography brief. Compile is clean
(no unresolved references; all citations resolve under `abbrvnat`).

## Page-count outcome (after content cuts, no typography hacks)

PDF total: **44 pages**. Layout breakdown (from `thesis.log`):

| Block                                  | Pages       | Span |
|----------------------------------------|-------------|------|
| Front matter (title, abstract, TOC)    | i–iv (4)    | Roman |
| Ch 1 Introduction                      | 1–2         | 2    |
| Ch 2 Related Work                      | 3–7         | 5    |
| Ch 3 Assumptions                       | 8–10        | 3    |
| Ch 4 Experiments and Results (merged)  | 11–18       | 8    |
| Ch 5 Discussion                        | 19–21       | 3    |
| Ch 6 Conclusion                        | 22          | 1    |
| **Body subtotal (Ch 1–6)**             | **1–22**    | **22** |
| Appendix A (OpenOOD generic benchmark) | 23–33       | 11   |
| Appendix B (auxiliary tables/figures)  | 34–36       | 3    |
| Bibliography                           | 37–39       | 3    |
| Trailing                               | 40          | 1    |

Reading "30 pages excluding bibliography" as **body chapters only**: target met
at **22 pages**. Reading it as **body + appendix**: 36 pages, 6 over. Reading
it as **total minus bibliography**: ~37 pages, 7 over (counts the Roman front
matter). No further content cuts have been made beyond those listed below; if
the stricter reading is wanted, see "Suggested next cuts" at the end.

## Removed sections

- §2.1.4 "Gap addressed by the thesis" — deleted entire subsection
- §2.2.3 "Gap addressed by the thesis" — deleted entire subsection
- §2.3 "Safety and OOD for Autonomous Driving" — collapsed from 4 subsections
  (canonical datasets, anomaly/corner-case datasets, taxonomies, distribution
  shift in driving agents) to a single CODA-focused paragraph titled
  "Safety datasets and CODA"
- §2.5 trailing "Gap addressed by the thesis" paragraph — deleted
- §2.6 "Embodied-AI Safety" — best motivation sentences pulled into the
  Introduction; section trimmed to a compact passage on Filos et al.\ and
  safe-RL
- §2.7 "Priority Search" — deleted entire section (including the closest-prior-art
  paragraph, which is folded into the new §2.7 Positioning)
- §2.8 "Positioning" — compressed from a 48-line four-literature breakdown
  to a single ~10-line paragraph; renumbered as the chapter's closing §2.7
- Front-matter "Data and Code Availability" chapter — deleted entire chapter
- Introduction roadmap paragraph — deleted; the chapter now opens with
  motivation and ends with the thesis statement plus method scope, no
  structural roadmap

## Merged / restructured

- **Ch 4 (Tests) and Ch 5 (Results) merged into a single Chapter 4
  "Experiments and Results"** with sections:
  - §4.1 Proxy real-data scale test (single tight subsection, ~30 lines)
  - §4.2 CODA: dataset and severity split (with the explicit "thesis-authored
    split" note added)
  - §4.3 CODA: main comparison (headline 12-method table, score-distribution
    figure, paragraph on $K$-ablation)
  - §4.4 CODA: per-factor structure (merged Fig. 5.2 + Fig. 5.3 into one
    side-by-side figure)
  - §4.5 Joint-tail extension (Heffernan–Tawn): negative result,
    ~3-row table
  - §4.6 Calibration robustness: one-paragraph summary, full per-variant
    detail relocated to Appendix B
  - §4.7 Robustness: factor stability + linear probe + ID-size summary +
    backbone ablation, with full tables relocated to Appendix B

- The synthetic 2D proof of concept (old §4.1 + §5.1) is now a single
  paragraph in Appendix B (§B.1 "Synthetic 2D sanity check"), not part of the
  empirical claims.

## Front-matter rewrites

- **Abstract** rewritten and shortened (~150 words). New abstract names both
  EVT scoring variants explicitly: label-free one-sided marginal vs.
  polarity-aware two-sided (which uses labelled OOD calibration). Tones down
  the supervised-vs-unsupervised comparison and acknowledges the asymmetry.
- **Introduction** rewritten to (i) motivate the work via Amodei et al.'s
  "silent and unpredictable bad decision" framing, pulled in from old §2.6,
  and (ii) name both EVT variants. The chapter-by-chapter roadmap is removed.
- **Introduction label** added: `\label{ch:intro}`.

## Literature corrections in Chapter 2

- §2.1.1 (foundational era): Hendrycks et al. 2022 (`hendrycks2022scaling`)
  moved out of the foundational paragraph into §2.1.2 (the post-hoc
  feature-space wave), where it sits next to ASH / GEN.
- §2.1.2 (post-hoc wave): OpenOOD benchmark (`yang2022openood`,
  `zhang2023openoodv15`) and the Yang IJCV survey (`yang2024survey`) are no
  longer woven into the chronological method narrative; they now form a
  closing synthesis sentence at the end of the subsection.
- §2.2.2 EVT paragraph: Clifton et al.\ now precedes Vignotto / Engelke,
  with Clifton described as multivariate / multimodal EVT and Vignotto as
  later distance-based GPD/GEV.
- §2.4.2 FA citation: the historical references (Spearman 1904,
  Thurstone 1947) have been removed from the body and replaced with the
  modern probabilistic FA formulation (Tipping & Bishop 1999, Bishop PRML
  2006); both new entries added to `refs.bib`.
- §2.5 wording: "workhorse quantifiers" → "canonical scalable epistemic-UQ
  baselines widely used in AD perception".

## Statistical wording / supervision honesty

- The merged Chapter 4 opens with an explicit list distinguishing the two
  scorer variants and flags that any comparison of the polarity-aware
  variant against post-hoc baselines is not like-for-like (the EVT scorer
  uses labelled OOD calibration; the baselines do not).
- The §4.7 backbone-ablation paragraph repeats this caveat, calling the
  variant "polarity-aware (supervised calibration)" and stating that
  "the AUROC numbers below should be read against the post-hoc baselines
  with that caveat in mind".
- The conclusion's fifth finding has been updated to call the polarity
  comparison "not like-for-like".
- "Theoretically correct primitive" (formerly in §2.8) — removed (whole
  paragraph deleted as part of §2.8 compression).
- "Causally meaningful latent structure" (formerly in §5.2) — removed in
  the rewrite.
- "Correct choice" (formerly in §5.4.1) — removed; the H–T section now
  closes with "the simpler per-factor marginal scorer is preferred for
  deployment at this sample size".
- The abstract no longer hangs significance on "non-overlapping bootstrap
  confidence intervals" alone: the headline DeLong $p < 10^{-7}$ is kept,
  the polarity-aware comparison is described qualitatively, and the
  abstract names the labelled-vs-unlabelled asymmetry directly.
- The §4.3 main-comparison paragraph adds an explicit sentence noting that
  the bootstrap CIs reflect test-set sampling variability only, with
  across-seed variability characterised separately in §4.7.

## Figure / table cleanup

- Figures 5.2 and 5.3 merged into a single figure `fig:coda-factor`
  (side-by-side: danger ratios on the left, Factor 1 image strip on the
  right). The body text uses the **one-sided right-tail** danger ratio
  ($4.9\times$ for Factor 1) consistently. The merged caption explicitly
  states that the bar chart shows the **two-sided polarity-invariant
  ratio** (the value used by the backbone-ablation analysis), while the
  body uses the one-sided ratio used by the label-free baseline scorer.
  This resolves the previous figure-vs-text mismatch by labelling each
  variant rather than re-running plots, but **see Open numerical issues**
  below: ideally the figure should be regenerated to match.
- All tables use `[!htbp]` placement; no float-only pages remain in the
  body chapters.
- No `\clearpage` / `\newpage` / `\pagebreak` in the source (verified
  empty grep).

## Material relocated to Appendix B

A new appendix "Auxiliary tables and figures" (`app:aux`) houses:

- §B.1 Synthetic 2D sanity check (one-paragraph summary)
- §B.2 Calibration-variant details (KS sweep, PWM estimator,
  $|\xi|$-weighting commentary)
- §B.3 Factor-stability full Tucker congruence matrix (Table
  `tab:congruence`)
- §B.4 ID-size sensitivity full table (Table `tab:idsize`)
- §B.5 Backbone ablation full tables and figures: full backbone × method
  AUROC matrix (Table `tab:heatmap`), top-three factors per backbone
  (Table `tab:topfactors`), per-factor polarity (Table `tab:polarity`),
  per-backbone danger-ratios figure (Figure `fig:backbone-danger`).

Body Chapter 4 now keeps only the headline backbone table (per-backbone
AUROC vs.\ best baseline) and the backbone heatmap figure (priority 8:
keep heatmap, drop full-matrix table from main text).

## Bibliography compression

- Bibliography style: `plainnat` → `abbrvnat`.
- 12 unused `.bib` entries removed: `huang2021mos`, `breitenstein2020cornercase`,
  `heidecker2021corner`, `spearman1904`, `thurstone1947`, `yu2020bdd100k`,
  `caesar2020nuscenes`, `sun2022shift`, `geiger2013kitti`,
  `blum2019fishyscapes`, `lert2024language`, `zongur2025activation`.
- 2 entries added: `tipping1999ppca`, `bishop2006prml`.
- `url = {...}` field stripped from every entry that has another locator
  (`journal`, `booktitle`, `volume`, `pages`, or `doi`); preserved on
  entries lacking any of those (typically arXiv-only references like
  `amodei2016concrete`, `ndiour2020subspace`, `lindemann2023conformal`).
- Venue names abbreviated consistently: NeurIPS, ICLR, ICML, CVPR, ICCV,
  ECCV, IROS, KDD, IJCV, TPAMI, JMLR, JRSS-B.
- Final `.bib`: 47 entries (down from 57).

## Compile status

`pdflatex` × 2 → `bibtex` → `pdflatex` × 2: **clean**. No undefined
references, no undefined citations, no overfull-box errors of substance.
Two harmless hyperref Unicode warnings (math-shift in a chapter title /
caption); one BibTeX font-protrusion warning. PDF: 44 pages.

## Open numerical issues (need user resolution)

These are flagged but not silently "fixed":

1. **Figure `fig:coda-factor`** (formerly Figs 5.2 + 5.3). The bar chart in
   `coda_danger_ratios.pdf` and the inspection panel in
   `coda_factor1_inspect_styled.pdf` were generated from the **two-sided
   polarity-invariant** danger ratio (Factor 1 ≈ $1.89\times$). The body
   text in §4.4 uses the **one-sided right-tail** ratio (Factor 1 = $4.9\times$),
   matching Table `tab:congruence` in Appendix B. The merged caption
   labels both variants explicitly so the document is internally
   consistent, but the cleanest fix is to regenerate the two figure PDFs
   from the one-sided ratio so that the bar heights match the body number.
   Source: `plan3_directional_risk/scale_test.py` and `plan3_directional_risk/coda_factor_inspect.py`
   (verify path; regenerate with `--polarity=one_sided` or equivalent).

2. **Polarity-aware two-sided EVT NLL backbone numbers** (Table
   `tab:backbone`, lines 758–767 of `thesis.tex`) come from the
   2026-04-19 corrected run per CLAUDE.md. The current text is consistent
   with that run; if the values have moved since, regenerate.

3. **Calibration variant numbers** (§4.6) carried over from the original
   thesis text; if the run script has been edited since, re-evaluate.

## Suggested next cuts (only if 30-page-total interpretation applies)

If "30 pages excluding bibliography" must include the appendices, ~6 more
pages need to come out. Candidates, easiest to hardest:

1. Drop §B.1 synthetic sanity-check paragraph entirely (~0.3 page).
2. Drop §B.2 calibration-variant details into a one-line note in §4.6
   (~0.5 page).
3. Compress Appendix A (OpenOOD) §A.1 Setup and §A.6 Reading (currently
   ~3 pages of prose) to ~1 page (~2 page saving).
4. Drop §B.3 Tucker congruence full matrix; report only the min / median
   in the body §4.7 (~0.3 page).
5. Drop the per-backbone polarity table (Table `tab:polarity`) from
   Appendix B if not load-bearing for the argument (~0.3 page).
6. Drop the per-backbone danger-ratio figure (`fig:backbone-danger`)
   from Appendix B; the per-seed-stability claim survives in the body
   text (~0.5 page).

Doing 1, 2, 4, 5, 6 yields roughly the 6-page saving needed. Item 3
should be done last because it's higher-value content.
