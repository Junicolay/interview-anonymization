# Switchboard hard trial protocols

## Current experimental strategy

- **A · Aggazzotti-aligned** (`protocol_aggazzotti/`) supports the initial frozen baseline reproduction. Its 717 shared calls preclude strict training isolation.
- **D · Balanced Strict** (`protocol_balanced/`) is the main protocol. Fit on D train, choose prompts and hyperparameters on D development, and compare all locked methods including frozen baselines on the same D test trials.
- **D-long** (`protocol_balanced_long/`) uses a fixed subset of D for controlled source budgets. Both episodes must have 75 or more spoken segments and at least 300 words within their first 75 segments. Filter D candidates and selected pairs without redrawing negatives, changing orientation or rebalancing.
- **B and C** remain archived in place under `protocol_v2/` and `protocol_v2_long/`. Notebook 16 records their original construction. The decision in [16b](notebooks/16b_switchboard_split_optimization.ipynb) supersedes its training recommendations.

## Regeneration

After notebook 16, run `python -m scripts.balance_switchboard` from the root. The script checks A's hashes, searches from A's seed-42 assignments, regenerates both protocols under `data/results/switchboard/`, and rejects differing existing files. Run 16b to inspect the frozen outputs and replay the search. Use the versions recorded in config.json. Floating-point changes or different random sampling implementations can affect the greedy trajectory.

Each config pins its parent config and input checksums, code, seeds and output SHA-256 digests. D-long inherits D's full assignment table. Use the protocol's own episodes, ordered source_segments and primary trials to select data. An assigned speaker may have no eligible episodes. D also records search.csv. Both protocols include candidate pairs before sampling or inherited filtering, coverage.csv, exposure.csv and diagnostics.csv. Generated data stays local and outside Git.

Both sides of every selected pair are checked against the original Aggazzotti matcher at 5, 15, 25, 45, 75 and full. D retains shorter prefixes without padding. All D-long sides reach every numeric scale. Equal segment counts still allow different word counts and durations.

## Search and decision

The local search swaps nonadjacent speakers between groups while keeping 220/110/110 assigned. Each accepted allocation drops every crossing call. At each of 500 steps, sample 3,000 proposals. The objective sums over all groups, rewarding retained episodes and penalizing discrepancies in standardized means, cumulative frequencies at corpus deciles and group volume. Weights 2.5 and 1.5 ramp up over 240 steps. Recompute total retained volume for every proposal, including its effect on the third partition's target. No model outcomes enter the search.

Test seeds 42–53. Require at most 5% spread (max/min minus one) across partition medians of full segments and words, both per episode and per repeated trial side. Seeds 46, 47 and 48 pass. Seeds 46 and 47 tie at 800 calls, so the earlier seed **46** wins. Seed 42 still controls hard matching and sampling. The corrected seed 49 retains 821 calls but its worst gap is 6.25%. The superseded seed-49 pilot used stale targets and scored only two groups. Relative to that pilot, D loses 3 eligible speakers, 15 calls, 30 episodes and 590 trials. Its worst median gap falls from 4.94% to 3.84%. D-long loses 306 trials relative to the pilot subset.

## Coverage and distributions

Counts before and after trial selection distinguish all eligible material from unique speakers and episodes appearing in selected pairs. No speakers or conversations cross splits within either protocol.

| Protocol | Split | Speakers eligible / used | Episodes eligible / used | Calls | Topics | Positive | Negative | Trials |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D | train | 215 / 215 | 904 / 904 | 452 | 66 | 2,904 | 2,904 | 5,808 |
| D | development | 110 / 106 | 358 / 354 | 179 | 58 | 715 | 715 | 1,430 |
| D | test | 110 / 109 | 338 / 337 | 169 | 54 | 673 | 673 | 1,346 |
| D | all | 435 / 430 | 1,600 / 1,595 | 800 | 66 | 4,292 | 4,292 | 8,584 |
| D-long | train | 162 / 157 | 527 / 522 | 327 | 61 | 1,179 | 1,051 | 2,230 |
| D-long | development | 81 / 72 | 203 / 194 | 130 | 54 | 289 | 243 | 532 |
| D-long | test | 75 / 72 | 191 / 188 | 117 | 52 | 308 | 218 | 526 |
| D-long | all | 318 / 301 | 921 / 904 | 574 | 66 | 1,776 | 1,512 | 3,288 |

Eligible episode lengths below show P10 / median / P90. Topic TV is total variation from A's full episode topic distribution.

| Protocol | Split | Segments | Words | Topic TV |
|---|---|---:|---:|---:|
| D | train | 49 / 84.5 / 154.7 | 313 / 567.5 / 1020.2 | .119 |
| D | development | 48.7 / 83 / 150.9 | 302.7 / 546.5 / 1019.3 | .183 |
| D | test | 45 / 83 / 158.3 | 330.4 / 550.5 / 1079.5 | .221 |
| D-long | train | 80 / 107 / 171.4 | 476.6 / 702 / 1157 | .183 |
| D-long | development | 80 / 107 / 170.2 | 453.4 / 725 / 1152.4 | .251 |
| D-long | test | 79 / 108 / 180 | 482 / 738 / 1232 | .265 |

Maximum pairwise Wasserstein distances across eligible episode distributions are 3.62 segments and 29.04 words for D, 4.17 segments and 44.28 words for D-long. See diagnostics.csv for each pair and repeated trial-side statistics.

## Overlap and limitations

Earlier eligible test speakers reappear under different roles. Counts are intersections with eligible speakers, in train / development / test order.

| Earlier test | D | D-long |
|---|---:|---:|
| A | 40 / 25 / 42 | 36 / 20 / 30 |
| B | 20 / 15 / 24 | 19 / 14 / 21 |
| C | 17 / 11 / 18 | 17 / 11 / 18 |
| Seed-49 pilot | 25 / 38 / 47 | 19 / 32 / 34 |

D-long preserves D roles. Keep A test outcomes out of development and avoid transferring fitted models between incompatible splits. The heuristic has no global optimality guarantee and uses corpus-wide metadata including test lengths. The median screen applies only to full D lengths. Prefixes, topics and demographics can differ. Recorded male shares among D eligible speakers are 49.3%, 64.5% and 46.4%. D-long favors longer speech and has unequal class counts. Trials reuse episodes and speakers, so independent-trial uncertainty estimates can mislead.

## Historical A, B and C construction

All three protocols use the same seed-42 speaker assignments under `data/results/switchboard/`. Notebook 16 section 16 reports counts and actual exposure at 5, 15, 25, 45, 75 and full by split. Counts below cover eligible speakers and episodes. Shared calls count distinct conversations represented in multiple partitions.

| Protocol | Speakers | Calls | Shared calls | Episodes | Candidate + / − | Selected | Test pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Aggazzotti-aligned | 440 | 1,155 | 717 | 2,310 | 9,969 / 19,311 | 19,938 | 4,624 |
| B · Strict v2 | 302 | 438 | 0 | 876 | 1,627 / 4,201 | 3,254 | 280 |
| C · Strict long | 218 | 314 | 0 | 504 | 590 / 1,345 | 1,135 | 157 |

- **Initial frozen baseline** uses A, `protocol_aggazzotti/`. This is the existing `paper` control. Each speaker contributes their own side to exactly one partition. The original splitter draws 110 test speakers, then 110 development speakers from the remainder, leaving 220 for train. The `strict_status` field records what B would exclude. All A rows are usable.
No speakers overlap across partitions. In A, 717 calls (62.1%) cross partitions. Shared dialogue creates statistical dependence and can contaminate training or calibration through the other caller. Overlap alone does not establish training leakage for a fixed pretrained model evaluated without test-dependent calibration, prompt tuning or model selection. Keep baseline test outcomes out of future development decisions. A and B reuse some test material. Differences across cohorts cannot establish model improvement.

A is a methodological reproduction on Switchboard. It uses the released hard matchers with seeded negative undersampling up to the positive count in each partition. This is a local choice for approximate balance. The original matcher keeps shorter prefixes. The Fisher corpus, utterance boundaries, sampling parameters and published numerical results are not replicated.

## Reference methods

Notebook 16 targets the **hard** condition of the [2025 anonymization paper, §5.1 and Fig. 1](https://arxiv.org/pdf/2510.12780). The [2024 attribution paper, §3 and Table 1](https://aclanthology.org/2024.tacl-1.49.pdf) reports Fisher test counts of 956 positive / 957 negative for base, 959 / 985 for hard and 959 / 558 for harder. The 2025 paper reports the same hard counts and explicitly describes negative undersampling. Neither these counts nor the public defaults establish the exact historical seed, input ordering or sampler settings.

## Sources

- [speech-attribution at 0ac64dc](https://github.com/caggazzotti/speech-attribution/tree/0ac64dc12c621dc3973d559e9e29acf1a9991283) is an unmodified snapshot under `external/speech-attribution`, including [Apache 2.0 license](external/speech-attribution/LICENSE) and CITATION.cff. See [split_datasets.py](external/speech-attribution/scripts/split_datasets.py), [create_trials.py](external/speech-attribution/scripts/create_trials.py), [add_transcripts_to_trials.py](external/speech-attribution/scripts/add_transcripts_to_trials.py) and [defaults](external/speech-attribution/config.yaml).
- [long-form-speech-anonymization at eec1577](https://github.com/caggazzotti/long-form-speech-anonymization/tree/eec1577790a22022b5cbebce55f0b4e45157ba5d) supplies [data instructions](external/long-form-speech-anonymization/DATA.md), [scale configuration](external/long-form-speech-anonymization/config.yaml) and [matching](external/long-form-speech-anonymization/scripts/content_anonymization/match_trials.py). See [existing audit](AGGAZZOTTI_AUDIT.md) for licensing limitations.

## Method comparison

D means required dataset adaptation, T required extension for future training, U unnecessary deviation removed, Q unresolved methodological question. Rows marked aligned follow the chosen reference.

| Component | Aggazzotti | Current implementation (v1) | Strict implementation (v2) | Justification |
|---|---|---|---|---|
| Speaker split | Paper 50/25/25. Released seed 1, test .25 then validation .25 of remainder | Two NumPy draws, 60/20/20, seed 42 | Upstream draw over sorted caller IDs, test .25 then validation 1/3 of remainder | U. Match reported proportions before filtering. Keep seed 42 for local reproducibility |
| Isolation | Speaker split can separate sides of one call | Optimize then discard crossings | Discard every crossing including unscored partners | T. Future training must never see the other side of an evaluation dialogue |
| Assignment | Random | Weighted swaps | Random, swaps diagnostic only | U. Length skew outweighs coverage gain |
| Eligibility | Multi-call positives, broader negative pool | Two topics per speaker and 300 words in first 75 spoken segments | All known-topic spoken sides, including singleton negatives | U. Positive matching itself enforces two topics |
| Base positive | Same speaker, different calls, any topic. Code permits gender and topic caps | Absent | Documented only | Aligned with 2025 hard focus |
| Base negative | Different speakers and calls in paper. Code checks speaker only, any topic | Absent | Documented only | Q. Paper and code differ |
| Hard positive | Same speaker across calls and topics | Same rule via combinations | Upstream matcher on unique speaker-call rows | U. Remove duplicate enumeration |
| Hard negative | Different speakers, same assigned topic | Excluded same call | Upstream matcher includes both call types | U. Within-split pairing cannot leak across partitions |
| Harder negative | Different speakers on same call, paired with hard positives | Excluded | Identifiable subset of hard negatives | Aligned. No separate evaluation |
| Topic limits | Hard positive caps per topic default to 120/60/60. Base negative uses 160/80/80 | No caps | Nonbinding positive cap of n² for n sides | Q. Fisher limits are arbitrary in config. Retain coverage and measure concentration |
| Reuse | Hard negative default forward windows 8/12/10 including anchor, base 2. These limit neighbors, not total appearances | All allowed pairs | Full window n, then upstream random sampling | Q. A narrow window depends on Fisher record order and SwDA topic density |
| Sampling | Approximately balanced hard sets. Default hard sample sizes unset, harder train capped at 2,000 | All 7,423 pairs | Keep all positives, draw up to that many negatives without replacement per split | Q. Parity operationalizes approximate balance without a fixed Fisher quota. Exact historical sampler unknown |
| Sex | Base positive f/m limits 5,000 each, hard reports counts only | Ignored | Map SwDA sex metadata to f/m and report ordered pairs | D. No gender quota or inference |
| Direction | First original, second transformed in 2025 | Lexical ID order | Seeded input permutation, keep upstream orientation and canonicalize ID only | D. Avoid always assigning low IDs to the first role. A/B encode caller roles only |
| Speech unit | 2024 human Fisher transcripts. 2025 Whisper medium on indexed utterance audio | Human SwDA dialogue-act segments | Same, numeric turn then segment within speaker-call | D. Clean markup and keep speech including fillers. Equal counts do not imply equal duration or words |
| Introductions | 2024 drops first five per speaker. Long-form DATA.md specifies none | Kept | Kept | Aligned with long-form pipeline. Names may remain |
| Normalization | Trial utils.normalize_text on each ordered line | Existing SwDA adapter | Same upstream function after SwDA cleaning | D. No ASR generation or response processing |
| Length | Matcher skips missing sides and independently takes first 5/15/25/45/75 or all lines | Fixed minimum, every prefix complete | Keep shorter sequences, full uncapped | U. Same pairs at every scale, no padding |

## Allocation audit

`allocate_speakers` replaces the v1 splitter with an in-memory PIN table and the released function. `partition_calls` keeps just the training isolation check and stable episode IDs. `build_trials` translates metadata to the authors' temporary JSON inputs and maps their outputs back to episodes. Sorted sides are shuffled with seed 42 per partition. The upstream Python sampler is seeded per partition and its prior RNG state restored.

`reduce_crossings` remains solely to reproduce the comparison. Each eligible side of speaker s gives its call weight 1 / eligible calls of s. Maximize the sum of weights on internal calls, equivalent up to a constant to mean speaker retention. Starting from the draw, greedily move auxiliary callers to their best strictly better partition, then swap the eligible pair giving greatest gain above 1e-12 while fixing eligible group sizes. Repeat until no improving swap exists. Sorted IDs break swap ties. This local search sees only caller links, degrees and assignments. No outcome, length, topic label or future score enters the objective. V1 eligibility itself selected on length and topics.

Replaying archived v1 assignments reproduced the optimized mapping. After eligibility rechecks, filtering alone gave 132 speakers, 312 calls and 2,761 pairs. Optimization gave 193, 556 and 7,423. Median segment counts in train/development/test changed from 113.5/116/106 to 112/91.5/129. The new comparison below holds the expanded cohort and pairing policy fixed. Speaker and call counts are unique across partitions. The defaults row applies only the released split defaults.

| Split on v2 pool | Speakers | Calls | Positives | Candidate negatives | Selected pairs |
|---|---:|---:|---:|---:|---:|
| Released draw | 440 | 1,155 | 9,969 | 21,298 | 19,678 |
| Paper proportions | 440 | 1,155 | 9,969 | 19,311 | 19,938 |
| Random with whole calls | 302 | 438 | 1,627 | 4,201 | 3,254 |
| Optimized with whole calls | 440 | 843 | 4,834 | 11,497 | 9,668 |

In train/development/test order, optimization improves topic total variation from the full side pool from .149/.327/.350 to .122/.209/.181. Median calls per speaker move from 3/2/2 to 3/3/2.5. However median segments move from 78/88.5/100.5 to 69/107/108 and words from 535/645/598 to 464.5/725/709. The optimizer introduces a substantial length shift. B used random filtering despite residual topic imbalance and smaller splits. These are descriptive checks for one draw, with no guarantee of equivalent distributions.

## Archived strict v2 manifests

Run notebook 16 top to bottom with the cached ConvoKit corpus. It verifies both original sides of every selected pair against the released matcher at all six scales. Under `data/results/switchboard/protocol_v2/`, config.json records pins, input and output hashes. Existing differing outputs block replacement. Keep v1 separate.

| Primary split | Eligible speakers / calls | Used speakers / calls | Positive | Negative | Same-call negative |
|---|---:|---:|---:|---:|---:|
| Train | 174 / 294 | 168 / 292 | 1,306 | 1,306 | 95 |
| Development | 69 / 77 | 64 / 76 | 181 | 181 | 44 |
| Test | 59 / 67 | 57 / 67 | 140 | 140 | 39 |
| Total | 302 / 438 | 289 / 435 | 1,627 | 1,627 | 178 |

Use trials.csv for the strict protocol. candidates.csv contains 5,828 pairs before sampling. V1 had 2,279 positives and 5,144 negatives, including 6,924 train pairs. Retaining all candidates would overweight negatives and frequent topics. Sampling still leaves one training speaker in 195 trials and one topic in 239. Pairs share source material and cannot be treated as independent observations. Same-call negatives share dialogue context and comprise 39/140 test negatives. At 75 segments, 2,030 pairs have a short side. V1 and v2 differ in cohort, assignment, orientation and sampling, so their results would not isolate a model effect.

## Archived B and C length comparison

At 75 utterances, 2,030 of 3,254 reference trials have a short side, including 766 with two short sides. In test alone, 106 of 280 fall short. Of the 174 test pairs reaching 75 on both sides, 157 also meet the word floor (81 positive and 76 negative).

The archived comparison used v2 as the strict reference and kept the same 1,135 long-scale pairs across all six conditions. This retains 34.9% of reference trials and favors longer conversations. The median full transcript per trial side rises from 80 to 113 utterances. Differences between cohorts can reflect selection. The source threshold guarantees neither a minimum length for future generated text nor identical word counts across speakers.

Notebook 16 sections 11–14 derive `protocol_v2_long/` from verified `protocol_v2/` manifests. Require 75 spoken source segments and at least 300 words within that prefix independently on both sides. Filter existing pairs without redrawing negatives or changing assignments. The subset retains 504 episodes from 218 speakers, including 130 eligible for positives. Of these, 204 speakers appear in the retained trials. See coverage.csv and exposure.csv for both cohorts by split. The subset config pins the reference config hash.
