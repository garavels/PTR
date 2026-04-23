# Literature Review

**Thesis:** Directional Tail Risk for Safe Out-of-Distribution Detection in
Embodied AI.

**Scope.** This review organises the prior work that the thesis stands on and
against. It is deliberately narrative rather than exhaustive: each subsection
picks the load-bearing citations for a theme and ends by making explicit the
gap that the thesis fills. Six themes are covered in order: (1) out-of-
distribution detection, (2) Extreme Value Theory in machine learning, (3)
safety and OOD for autonomous driving, (4) factor- and subspace-based OOD,
(5) direction-aware and asymmetric uncertainty, (6) embodied-AI safety under
distribution shift. The section immediately before the positioning paragraph
records what a targeted priority search did and did not find.

Search method was narrative rather than PRISMA: the scope is a PhD
introductory review, not a systematic meta-analysis, and the relevant
literature is small enough to cover without formal screening. Citations are
collected in `refs.bib`; BibTeX keys match in-text tags of the form
`[key]`.

---

## 1. Out-of-Distribution Detection

### 1.1 The foundational scalar-score era

Modern OOD detection begins with the maximum-softmax-probability (MSP)
baseline of Hendrycks and Gimpel [hendrycks2017baseline], which observed that
correctly classified in-distribution (ID) samples tend to receive higher peak
softmax probabilities than unseen inputs, and proposed thresholding
$\max_c p(y=c\mid x)$ as a zero-cost detector. MSP is still the default point
of comparison for every post-hoc method a decade later.

ODIN [liang2018odin] improved on MSP by pairing temperature scaling with a
small input perturbation along the gradient of the peak logit, exploiting the
observation that these two steps widen the softmax gap between ID and OOD at
no extra training cost. Lee et al. [lee2018mahalanobis] reframed the problem
in feature space: they fit class-conditional Gaussians to the penultimate
activations and scored each test sample by its minimum Mahalanobis distance
to a class centroid. This was the first post-hoc method to outperform MSP on
near-OOD tasks and established the feature-space tradition that the present
thesis extends.

Liu et al. [liu2020energy] pointed out that softmax confidence is miscalibrated
under overconfidence and proposed the energy score
$E(x) = -T\log\sum_c e^{f_c(x)/T}$, which is directly proportional to the
unnormalised log-density under a Gibbs interpretation of the classifier and
therefore behaves more like a density score than MSP. Hendrycks et al.
[hendrycks2022scaling] showed on a large-scale ImageNet-class setting that a
yet simpler detector --- the maximum logit $\max_c f_c(x)$ --- beats MSP and is
a stronger default in multi-label and segmentation regimes.

### 1.2 The post-hoc feature-space wave (2021--2023)

A second wave of methods kept the pretrained classifier fixed and sought
smarter ways to read out OOD evidence from its penultimate features.

ReAct [sun2021react] rectifies activations at an upper bound $c$ before
computing the OOD score, reducing the overconfidence caused by a small number
of outlier units and sharpening ID--OOD separation. Deep $k$-nearest-neighbour
scoring [sun2022knn] replaces the parametric Gaussian of Mahalanobis with a
non-parametric distance to the $k$-th nearest training feature, relaxing the
per-class covariance assumption and dominating Mahalanobis on ImageNet scale.
Ren et al. [ren2021rmd] proposed Relative Mahalanobis Distance (RMD), which
subtracts a global Gaussian fit to all ID data from each class-specific
Mahalanobis distance, partially correcting the scale drift that otherwise
penalises classes with tight covariance.

ViM [wang2022vim] is the feature-space method closest in spirit to the
present work: it constructs a virtual logit from the residual of the test
feature against the principal subspace of the ID training features, then
concatenates this virtual logit with the real logits before applying softmax.
ViM was the first widely cited method to argue that the *null-space* of ID
features carries OOD evidence that pure logit- or pure feature-based scorers
miss. ASH [djurisic2023ash] is complementary: it shapes the activation vector
at inference by zeroing a top fraction of entries and rescaling the rest,
producing state-of-the-art ImageNet OOD at essentially zero compute overhead.
GEN [liu2023gen] proposes a generalised entropy score on top of any softmax
classifier and layers cleanly with feature-based methods. OpenOOD
[yang2022openood; zhang2023openoodv15] aggregates over 50 such detectors into
a unified benchmark, and the recent IJCV survey [yang2024survey] gives the
authoritative taxonomy of the generalised-OOD problem (distinguishing it from
anomaly detection, novelty detection, open-set recognition, and outlier
detection proper).

### 1.3 Training-time OOD

Training-time approaches modify the classifier to separate knowns from
unknowns explicitly. Vyas et al. [vyas2018leaveout] build an ensemble of
self-supervised leave-out classifiers and use their disagreement as an OOD
score. DeVries and Taylor [devries2018confidence] train an auxiliary
confidence head that is penalised for claiming confidence it cannot back up.
Dhamija et al. [dhamija2018agnostophobia] introduce Entropic Open-Set and
Objectosphere losses, which explicitly push unknown-class features toward the
origin so that known features occupy a shell of bounded-norm activations.
Hendrycks et al. [hendrycks2019oe] (Outlier Exposure) uses auxiliary
outlier data at training time to shape the softmax.

### 1.4 Open-set recognition

Open-set recognition [scheirer2013openset; bendale2016openmax] predates OOD
detection as such and provides the conceptual framing for handling unknown
classes at test time. OpenMax [bendale2016openmax] introduced the insight
that the *tail* of the class-conditional distance distribution is the natural
statistic for rejection and fit Weibull tails to per-class mean-activation
distances. The Extreme Value Machine [rudd2017evm] generalises this idea
into a classifier that fits per-class Weibull tails to pairwise distances,
providing the first mass-produced link between OOD detection and formal
Extreme Value Theory.

### 1.5 Gap addressed by the thesis

Every detector cited above reduces the position of the test sample in feature
space to a *single scalar* (softmax, energy, max-logit, Mahalanobis, KNN,
ViM residual, ASH magnitude, GEN entropy, class-Weibull rejection). Two
samples that are equidistant from the ID mean are assigned identical anomaly
scores regardless of the *direction* in which they deviate, so the detector
cannot distinguish a semantically benign shift (brighter sky, unfamiliar
vegetation) from a semantically dangerous one (concrete barrier, fallen
pole). This thesis keeps the post-hoc setting, but replaces the scalar
summary with a vector of per-factor tail probabilities, and shows
empirically that this vector carries the direction information that every
prior post-hoc scorer discards.

---

## 2. Extreme Value Theory in Machine Learning

### 2.1 Classical foundations

Extreme Value Theory is the statistical theory of rare events. Its two
load-bearing results are the Fisher--Tippett--Gnedenko theorem, which
classifies the possible non-degenerate limits of the maximum of iid samples,
and the Pickands--Balkema--de Haan theorem [pickands1975; balkemadehaan1974],
which states that the conditional distribution of exceedances above a
sufficiently high threshold converges to a Generalised Pareto Distribution
(GPD) regardless of the parent distribution, under mild regularity
conditions. The Peaks-Over-Threshold (POT) methodology, canonised in Coles'
textbook [coles2001extremes], operationalises this result: pick a threshold,
fit a GPD with shape $\xi$ and scale $\sigma$ to the exceedances, and use the
fitted tail for inference on rare-event probabilities. The multivariate
extension used in the thesis is the conditional-extremes approach of
Heffernan and Tawn [heffernan2004conditional], which models the joint tail
by conditioning on one component being large and fitting a semi-parametric
regression to the others; this is what the synthetic two-dimensional
simulation in Chapter~3 uses as its data-generating process.

### 2.2 EVT in anomaly and OOD detection

Three lineages use EVT inside a machine-learning pipeline.

**Streaming univariate anomaly detection.** Siffer et al. [siffer2017spot]
fit a GPD to the upper tail of a univariate stream in real time, yielding
SPOT and DSPOT: online thresholds that control a user-specified false-alarm
rate without requiring a distributional assumption. SPOT is the canonical
reference for EVT as a *thresholding* technology, but it is univariate and
carries no information about *which* feature was extreme.

**Per-class tail modelling for open-set classification.** OpenMax
[bendale2016openmax] fits a Weibull tail to each class's mean-activation
distances; the Extreme Value Machine [rudd2017evm] generalises the
construction with per-class Weibull tails over pairwise sample distances.
Both use the tail as a *rejection* device: a test sample is judged unknown
if it lies beyond the fitted tail of every known class. The tail is therefore
*per class*, not *per direction in feature space*.

**Univariate GPD-on-deep-features classifiers.** Vignotto and Engelke
[vignotto2020gpd] propose a GPD classifier for anomaly detection that fits a
univariate GPD to a chosen score statistic; Clifton et al. [clifton2014gpd]
extend the GPD to novelty detection in high-dimensional spaces by fitting a
single univariate GPD to the log-likelihood of samples under a learned density
model. These papers establish GPD as a credible tail-fitting primitive for
neural-feature detectors but do not fit the GPD *per axis* of a latent
decomposition.

### 2.3 Gap addressed by the thesis

No prior OOD detector fits a GPD **per latent factor** of a feature-analysis
decomposition. The Extreme Value Machine fits tails per class, not per
direction; SPOT fits one tail to one univariate stream; Vignotto--Engelke and
Clifton et al. fit one tail to one derived score. The thesis's construction
--- factor analysis of penultimate features, followed by polarity-aware
two-sided GPD fits on each factor independently, followed by a
negative-log-likelihood aggregation --- is, to the best of our search, novel.
This is the most discriminating technical point of the thesis.

---

## 3. Safety and OOD for Autonomous Driving

### 3.1 Canonical datasets

Autonomous-driving perception is benchmarked on a small set of canonical
datasets. KITTI [geiger2013kitti] is the historical reference; BDD100K
[yu2020bdd100k] provides 100,000 videos with diverse weather, geography,
and time-of-day, making it the standard for domain-shift studies.
nuScenes [caesar2020nuscenes] adds a full sensor suite (six cameras, five
radars, one lidar) with 360-degree coverage and is now the default
in-distribution corpus for safety-critical studies. SHIFT
[sun2022shift] is a synthetic dataset engineered for continuous domain
adaptation, varying weather, time of day, and vehicle density along
controllable axes. These four corpora collectively cover the ID side of the
safety benchmark ecosystem.

### 3.2 Anomaly and corner-case datasets

A parallel line of work has produced datasets specifically built to contain
*anomalies* a perception system should flag. Lost-and-Found
[pinggera2016lostandfound] introduced small road hazards (cardboard boxes,
crates, lost cargo) on German roads and is the historical benchmark for
pixel-wise road-obstacle detection. Fishyscapes [blum2019fishyscapes;
blum2021fishyscapes] extends Cityscapes with overlaid anomalous objects and
uses Lost-and-Found as a realistic hazard test set. RoadAnomaly
[lis2019roadanomaly] collects rare objects (animals, rocks, cones) in
on-road scenes. StreetHazards and the combined-anomalous-object segmentation
(CAOS) benchmark [hendrycks2022scaling] aggregate and scale these up.
SegmentMeIfYouCan (SMIYC) [chan2021smiyc] is the definitive modern
benchmark, providing both anomalous-object and road-obstacle tracks with
standardised evaluation.

CODA [li2022coda] is the real-world corner-case dataset used in the thesis.
It curates 1,500 driving scenes with 30+ novel object categories and provides
the critical annotation-tiered split --- common, safe-but-unusual, physically
dangerous --- that makes the safe-vs-fatal evaluation in Chapter~5 possible.
CODA is the first real-data benchmark that distinguishes these tiers at the
frame level. Bogdoll et al.'s survey [bogdoll2022anomalysurvey] gives an
authoritative taxonomy of anomaly-detection methods in this space and
groups them by sensing modality and detection paradigm.

### 3.3 Corner-case taxonomies

Breitenstein et al. [breitenstein2020cornercase] systematise what counts as
a *corner case* for automated-driving perception and propose a layered
taxonomy that increases in abstraction from pixel-level noise through
collective anomalies to contextual scene-level surprises. Heidecker et al.
extend this with sensor, content, and temporal layers. These taxonomies
provide the *vocabulary* for describing corner cases but do not propose
detectors that are aware of corner-case *severity*.

### 3.4 Distribution shift in driving agents

Filos et al. [filos2020adarip] train Bayesian imitative planners on nuScenes,
detect OOD scenes with epistemic uncertainty, and fall back to an adaptive
robust planner. Their CARNOVEL benchmark is one of the few in the
autonomous-driving literature to explicitly bundle distribution shifts of
different *severity* into a single evaluation suite.

### 3.5 Gap addressed by the thesis

The driving OOD literature is dominated by two paradigms: (i) anomaly
*segmentation* on Cityscapes-like road scenes (Fishyscapes, SMIYC, RoadAnomaly,
StreetHazards), and (ii) scalar scene-level OOD scoring (Filos et al.
and followers). Both paradigms treat every anomaly as equally worth flagging
*given* that it crosses a score threshold. None explicitly distinguish
*safe* anomalies (weather, lighting, unusual but non-threatening objects)
from *fatal* anomalies (physical obstacles in the trajectory) at the method
level. CODA [li2022coda] provides the three-tier labels that make this
evaluation possible; this thesis is the first to use them to drive a
*direction-aware* OOD detector rather than merely to report scalar AUROC on
a single OOD pool.

---

## 4. Factor Analysis and Subspace Structure for OOD

### 4.1 Principal-subspace methods

The idea that ID features occupy a structured low-dimensional subspace and
that OOD features project differently has been explored repeatedly. ViM
[wang2022vim] uses the residual of a test feature against the top-$k$
principal components of the ID features as a virtual logit. NuSA
[cook2020nusa] formalises the dual view: the *null-space* projection of an
ID feature is trained to be small, and a large null-space projection flags
an outlier. Ndiour et al. [ndiour2020subspace] apply dimensionality-reduction
techniques to deep features and fit density models on the lower-dimensional
embedding, arguing that this mitigates the curse of dimensionality in
feature-based OOD. More recent work [zongur2025activation] studies
activation subspaces as first-class objects for OOD detection.

### 4.2 Factor analysis as a decomposition

Factor Analysis (FA) [spearman1904; thurstone1947] decomposes a random
vector into a low-rank combination of latent factors plus isotropic noise,
and is the natural linear model for "features plus nuisance variance".
Unlike PCA, FA separates signal covariance from a per-feature noise
component, which is relevant when the penultimate layer of a vision backbone
produces features with strongly heteroscedastic per-coordinate variance.

### 4.3 Gap addressed by the thesis

Principal-subspace methods (ViM, NuSA, Ndiour) reduce the subspace evidence
to a *single* scalar (residual norm, null-space magnitude, log-likelihood
under a single density). They therefore share the direction-blind limitation
of scalar detectors: a large residual in a semantically benign direction is
treated identically to a large residual in a safety-relevant direction.
This thesis retains the subspace-decomposition motif from ViM and NuSA but
fits a full *tail model per factor* rather than collapsing the factor scores
into a single norm. The Factor-3 analysis in Chapter~5 --- which interprets
the top-danger factor as an organic-vs-engineered axis --- demonstrates
that the per-factor representation is also interpretable, not merely
performant.

---

## 5. Direction-Aware and Asymmetric Uncertainty

### 5.1 Uncertainty decomposition

Kendall and Gal [kendallgal2017uncertainty] established the now-canonical
decomposition of predictive uncertainty into aleatoric (data-noise) and
epistemic (model) components, and showed how to train Bayesian CNNs that
expose both. Their framework is orthogonal to the present work: it asks
*how confident the model is*, not *in which direction the input is unusual*.
Deep ensembles [lakshminarayanan2017ensembles] and MC-Dropout
[gal2016dropout] give cheap approximations to epistemic uncertainty and have
become the workhorse uncertainty quantifiers in autonomous-driving pipelines.

### 5.2 Conformal prediction in autonomous driving

Recent work [doula2024arcp; lindemann2023conformal] wraps conformal
prediction around perception stacks to obtain distribution-free coverage
guarantees on perception errors. Conformal prediction gives *magnitude*
guarantees: the prediction set has coverage at least $1-\alpha$ under
exchangeability. It does not distinguish the semantic character of the
failure.

### 5.3 Asymmetric risk and corner-case relevance

The closest prior art on *severity-aware* anomaly handling is the corner-case
relevance literature: recent ICCV/CVPR workshop papers explicitly ask
"what really counts?" for semantic segmentation and propose relevance scores
that weight corner cases by their safety impact. These contributions operate
at the evaluation-metric level, not the detector level. Heidecker et al.'s
application-driven conceptualisation of corner cases [heidecker2021corner]
likewise argues that corner cases should be classified by consequence, but
stops short of proposing a consequence-aware detector.

### 5.4 Gap addressed by the thesis

The uncertainty and conformal literatures answer *how uncertain is the
model?* but not *which axis of the feature space is the input unusual in?*.
The corner-case-relevance literature names the problem but treats it as an
evaluation concern rather than a modelling target. Directional tail risk is,
to our knowledge, the first post-hoc detector whose output variable is a
*vector of per-direction tail exceedance probabilities*, and therefore the
first to let downstream planners read off *which* axis an input is extreme
in rather than merely *how* extreme it is.

---

## 6. Embodied-AI Safety Under Distribution Shift

### 6.1 Foundational framing

The canonical statement of the distribution-shift problem for deployed
agents is Amodei et al.'s *Concrete Problems in AI Safety* [amodei2016concrete],
which lists *robustness to distributional shift* as one of five concrete
research problems and explicitly motivates the "silent and unpredictable bad
decision" failure mode that directional detectors are designed to prevent.

### 6.2 Safety-aware imitation and planning

Filos et al. [filos2020adarip] train imitative planners that fall back to a
robust controller when OOD is detected; their CARNOVEL benchmark remains the
closest analogue to the safe-vs-fatal evaluation in the present thesis. More
recent work layers vision-language models [HERMES; LLM-driving] on top of
this pattern, using language as a richer OOD signal, but still treats all
OOD as a single category.

### 6.3 Safe reinforcement learning and exploration

The broader safe-RL literature --- ActSafe [as2024actsafe], HASARD
[tomilin2024hasard], and the safe-exploration formulations surveyed by
[garciafernandez2015safeRL] --- addresses *how to act* under uncertainty
about constraint satisfaction. This is orthogonal but complementary to the
present thesis: a direction-aware detector is the upstream perception-side
input that a safe planner would use to decide *when* to slow down,
*when* to hand over, or *when* to ignore the anomaly.

### 6.4 Gap addressed by the thesis

Embodied-AI safety literature frames the problem (distributional shift,
silent failures, safe fallback) but leaves the perception-side detector as a
black-box scalar. By providing a perception-side detector whose output
variable is semantically interpretable --- a vector of per-factor tail
exceedance probabilities, with identifiable per-factor meaning --- this
thesis provides the primitive that a downstream safe planner needs in order
to make *differentiated* safety decisions.

---

## 7. Priority Search

Targeted searches were run on the specific combinations most likely to
*pre-empt* the thesis's contribution. The queries and their outcomes:

1. **"per-factor GPD OOD detection neural network"** --- no prior match.
   The only hit combining "GPD" and "OOD" is Vignotto--Engelke's univariate
   GPD classifier [vignotto2020gpd], which fits one tail to one score.
2. **"extreme value theory out-of-distribution detection driving CODA
   2023--2025"** --- no prior match. CODA has been used for vanilla OOD and
   for language-enhanced OOD [lert2024language], but not for EVT-based OOD.
3. **"direction-aware latent OOD per-axis tail"** --- no prior match beyond
   ViM's principal-residual score, which collapses the residual to a scalar.
4. **"asymmetric anomaly severity autonomous driving"** --- hits are
   evaluation-side (corner-case relevance scores, trajectory-prediction
   safety metrics), not detector-side.
5. **"factor analysis tail anomaly detection deep learning"** --- hits are
   time-series-focused (DAGMM family) and do not fit per-axis GPDs.

The priority search is therefore clean: no prior work fits per-factor
Generalised Pareto tails to a factor-analysis decomposition of deep features,
and no prior work uses the resulting direction-aware vector to separate safe
from fatal OOD on driving data. This matches the thesis's headline claim.

---

## 8. Positioning Paragraph

*Suggested paste into the thesis introduction:*

> This thesis sits at the confluence of three mature literatures and one
> under-studied question. Post-hoc OOD detection has matured from scalar
> softmax confidence [hendrycks2017baseline] through feature-space distances
> [lee2018mahalanobis; sun2022knn] to subspace-residual scores [wang2022vim;
> cook2020nusa], but every detector in this line reduces the position of a
> test sample to a single scalar and therefore discards information about
> *which* direction in feature space the sample is extreme in. Extreme Value
> Theory has been used in open-set recognition [bendale2016openmax;
> rudd2017evm] and in streaming univariate anomaly detection [siffer2017spot],
> but always on a per-class or a single-score tail rather than on a per-
> direction decomposition of a latent space. Autonomous-driving benchmarks
> have converged on a mature anomaly-segmentation ecosystem
> [blum2021fishyscapes; chan2021smiyc] and, with CODA [li2022coda], on the
> first real-data corpus that separates *safe-but-unusual* from *physically
> dangerous* anomalies. The under-studied question is whether a detector
> that is *direction-aware* in feature space can separate these two
> anomaly tiers where scalar detectors cannot. This thesis answers yes: by
> fitting a Generalised Pareto tail to each axis of a Factor-Analysis
> decomposition of the penultimate features, by aggregating the per-factor
> tail evidence with a polarity-aware two-sided EVT negative log-likelihood,
> and by validating the resulting detector against eleven modern post-hoc
> baselines across four backbones on CODA, we show that directional tail
> risk is both the theoretically correct primitive and empirically the
> strongest detector for safe OOD detection in embodied AI.

---

## 9. Summary of Citations Used

The full BibTeX entries are in `refs.bib` and are grouped there by section
for editing convenience. Counts by section:

- **§1 (OOD foundations & post-hoc):** 15 entries.
- **§2 (EVT in ML):** 7 entries.
- **§3 (AV safety & benchmarks):** 13 entries.
- **§4 (Subspace / factor):** 5 entries.
- **§5 (Direction-aware & uncertainty):** 4 entries.
- **§6 (Embodied-AI safety):** 4 entries.
