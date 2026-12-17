# Switchboard hard trial protocols

## Experimental strategy

All three protocols use the same seed-42 speaker assignments under `data/results/switchboard/`. Notebook 16 section 16 reports counts and actual exposure at 5, 15, 25, 45, 75 and full by split. Counts below cover eligible speakers and episodes. Shared calls count distinct conversations represented in multiple partitions.

| Protocol | Speakers | Calls | Shared calls | Episodes | Candidate + / − | Selected | Test pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Aggazzotti-aligned | 440 | 1,155 | 717 | 2,310 | 9,969 / 19,311 | 19,938 | 4,624 |
| B · Strict v2 | 302 | 438 | 0 | 876 | 1,627 / 4,201 | 3,254 | 280 |
| C · Strict long | 218 | 314 | 0 | 504 | 590 / 1,345 | 1,135 | 157 |

- **Initial frozen baseline** uses A, `protocol_aggazzotti/`. This is the existing `paper` control. Each speaker contributes their own side to exactly one partition. The original splitter draws 110 test speakers, then 110 development speakers from the remainder, leaving 220 for train. The `strict_status` field records what B would exclude. All A rows are usable.
- **Future SFT and GRPO** use B, `protocol_v2/`. Fit on strict train, tune on strict development and reserve strict test for final comparisons. Run all methods, including frozen Aggazzotti baselines, on the same strict test pairs.
- **Controlled length comparisons** use C, `protocol_v2_long/`, with identical selected pairs at all scales. Compare every method on the same long test subset.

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

In train/development/test order, optimization improves topic total variation from the full side pool from .149/.327/.350 to .122/.209/.181. Median calls per speaker move from 3/2/2 to 3/3/2.5. However median segments move from 78/88.5/100.5 to 69/107/108 and words from 535/645/598 to 464.5/725/709. The optimizer introduces a substantial length shift. For B, use random filtering despite residual topic imbalance and smaller splits. These are descriptive checks for one draw, with no guarantee of equivalent distributions.

## Reading the strict v2 manifests

Run notebook 16 top to bottom with the cached ConvoKit corpus. It verifies both original sides of every selected pair against the released matcher at all six scales. Under `data/results/switchboard/protocol_v2/`, config.json records pins, input and output hashes. Existing differing outputs block replacement. Keep v1 separate.

| Primary split | Eligible speakers / calls | Used speakers / calls | Positive | Negative | Same-call negative |
|---|---:|---:|---:|---:|---:|
| Train | 174 / 294 | 168 / 292 | 1,306 | 1,306 | 95 |
| Development | 69 / 77 | 64 / 76 | 181 | 181 | 44 |
| Test | 59 / 67 | 57 / 67 | 140 | 140 | 39 |
| Total | 302 / 438 | 289 / 435 | 1,627 | 1,627 | 178 |

Use trials.csv for the strict protocol. candidates.csv contains 5,828 pairs before sampling. V1 had 2,279 positives and 5,144 negatives, including 6,924 train pairs. Retaining all candidates would overweight negatives and frequent topics. Sampling still leaves one training speaker in 195 trials and one topic in 239. Pairs share source material and cannot be treated as independent observations. Same-call negatives share dialogue context and comprise 39/140 test negatives. At 75 segments, 2,030 pairs have a short side. V1 and v2 differ in cohort, assignment, orientation and sampling, so their results would not isolate a model effect.

## Interpreting the long-scale comparison

At 75 utterances, 2,030 of 3,254 reference trials have a short side, including 766 with two short sides. In test alone, 106 of 280 fall short. Of the 174 test pairs reaching 75 on both sides, 157 also meet the word floor (81 positive and 76 negative).

Use v2 as the strict reference. For a controlled comparison of source budgets, keep the same 1,135 long-scale pairs across all six conditions. This retains 34.9% of reference trials and favors longer conversations. The median full transcript per trial side rises from 80 to 113 utterances. Differences between cohorts can reflect selection. The source threshold guarantees neither a minimum length for future generated text nor identical word counts across speakers.

Notebook 16 sections 11–14 derive `protocol_v2_long/` from verified `protocol_v2/` manifests. Require 75 spoken source segments and at least 300 words within that prefix independently on both sides. Filter existing pairs without redrawing negatives or changing assignments. The subset retains 504 episodes from 218 speakers, including 130 eligible for positives. Of these, 204 speakers appear in the retained trials. See coverage.csv and exposure.csv for both cohorts by split. The subset config pins the reference config hash.
