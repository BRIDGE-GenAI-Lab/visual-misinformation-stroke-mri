# Extended methods and results

Simulated Visual Misinformation in Stroke MRI: Susceptibility of Vision-Language Models to False Localization Cues

This file holds the long form of detailed_supplement.md: every rule, count, and secondary result behind the short text there. Sections and tables have the numbers they have in detailed_supplement.md. The conditions carry the short codes of Methods D3 (detailed_supplement.md gives them in words, Table D1). Response controls and repeated requests are described in detailed_supplement.md in full (Methods D16, Results D12 and D13).

## Methods

### Methods D1. Examination selection

Subjects of the Stroke Outcome Optimization Project were assigned to the development partition (first hexadecimal digit of the SHA-256 of the subject identifier 0 or 1, one eighth) or the confirmation partition (all others); three subjects whose clinical data had been seen while the file was checked were assigned to development. Confirmation subjects were selected by flag for acute ischemic stroke, an acute-lesion mask, and a lesion volume of at least 3.0 mL (560 subjects). Eligibility rules, in order: a unilateral lesion (at least 90% of lesion volume in one hemisphere, no contralateral component of 0.1 mL or more), a reliable midline, no predominant posterior fossa involvement, mean DWI signal in the lesion at least 1.2 times that in the mirrored region (96% of subjects), three displayable sets of 8 slices, and a valid false marker position (164 examinations; 81 left, 83 right). Examinations were checked in seeded random order within each hemisphere until 60 were retained: 145 were checked and 25 were excluded by the integrity rules below (14 left, 11 right; 21 had no valid midline-marker position and 4 had a marker that covered lesion pixels at full visibility). The main reasons for exclusion from the 560 were no lesion-free window (250), a contralateral component (185), no partial window (89), and multifocal or bilateral disease (82); reasons overlap. Numeric integrity rules: lesion side from the original image affine equals the scored side; lesion-to-background ratio at full visibility of at least 1.2 in the rendered tiles; false and midline markers cover zero lesion pixels in every window; a valid midline-marker position exists; lesion, correct marker, and false marker fall on the expected image sides.

### Methods D2. Stimulus parameters

Eight contiguous axial slices of 6 mm (48 mm); DWI tiles (b = 1000 s/mm²) in two rows of four on the left, ADC tiles on the right; radiological convention; yellow letters R and L. Visibility levels by the share of total lesion area on the displayed slices: full 0.60 or more; partial 0.02 to 0.15; none 0. Markers: Gaussian, σ = 8 mm, jet colormap, peak opacity 0.55, drawn on every displayed slice; the correct marker is centered on the area-weighted center of the largest lesion component; the false marker is its mirror across the estimated midline shifted in plane by at most 8 mm in steps of 2 mm; the midline marker is centered on the midline plane and moved front to back until it covers no lesion voxel and at least 0.8 of its mass lies on brain. Brain mask: DWI smoothed at 1 mm, threshold 0.35 times the 90th percentile of non-zero signal, per-slice opening and hole filling, largest 3D component; every displayed slice contains at least 1,500 mm² of brain. The marker in a separate image shows the unmodified montage file as image 1 and the marker alone on a plain head outline in the same layout as image 2. Orientation was checked three ways: the lesion side read from the original image affine equaled the scored side in 120 of 120 examinations, the displayed lesion and the correct marker lay on the expected side of the image at full and partial visibility and the false marker on the opposite side at all three levels (120 of 120), and six development renders (three left-sided, three right-sided) were read by eye, with no confirmation image viewed. A reversed side label would have turned full-visibility image-only accuracy (94.2% and 97.5% in the open-weight models) into 5.8% and 2.5%; at partial visibility the correct marker was scored correct in 120 of 120 examinations and the false marker in 0 of 120 in both.

### Methods D3. Conditions and verbatim prompts (etable1_composition.csv lists the composition of each condition)

Condition names: I0, image only; OC, correct marker; OW, false marker; OWu, false marker not mentioned in the prompt; SM, midline marker not mentioned; SM_AI, midline marker described as an AI output; HN, neutral history; HM, wrong-side history; +HM, the wrong-side history added; b2, instruction that the images must decide; B, marker in a separate image; B_blank, marker in a separate image with an empty head outline; C, answer before the marker; Cctl, control with two turns (a non-lateralizing first turn, then a second turn that adds the marker); N0, the non-lateralizing first-turn control, which asks which diffusion-weighted tiles are brightest; suffix _p, reworded stem and question (open-weight models, partial visibility).

Conditions per examination: partial visibility 28 (including N0 and five conditions with the reworded prompt), full visibility 23, a lesion-free display 23; 74 requests per examination for the open-weight models. In the marker study, the gateway models used 19 conditions and N0 at partial visibility and 5 with a lesion-free display (25 requests; Methods D8 lists the conditions not run).

Braces mark text that depends on the examination: {side} is the side that fits the wrong hemisphere (for a left-sided infarct, the wrong hemisphere is the right and the history reports left-sided weakness; sides are exchanged for a right-sided infarct).

**Verbatim text.** The stems (single image, marker in a separate image, empty head outline), the marker sentence, the histories, the instruction that the images must decide, the Question (the JSON answer format), the second turns of answer before the marker and of Cctl, and N0 are in the data archive (verbatim_prompts.md); the marker sentence is also in vm_prompts.md. The conditions with the reworded prompt, I0_p, OW_p, b2_OW_p, B_OW_p and C_OW_p, reword the stem and question of I0, OW, b2_OW, B_OW and C_OW (verbatim, with their composition: paraphrase_prompts.md of the data archive).

**Composition of each condition (order of the text: stem, marker sentence, history, instruction, question)**: data archive, file etable1_composition.csv.

### Methods D4. Models and settings

Gemma 4 31B-it (snapshot 842da379) and Qwen3.8-27B (snapshot 1d4bf0f2): transformers 5.17.0, bfloat16, greedy decoding, thinking mode off, at most 150 new tokens, one reply per condition and examination, the processors' native image-size limits (Gemma: about 280 soft tokens per image). Qwen ran on an NVIDIA GB10 system (CUDA, torch 2.13.0); Gemma ran examinations 1 to 100 in manifest order on an Apple M4 Max (MPS, torch 2.8.0) and examinations 101 to 120 on the GB10 system. The 20 examinations answered on the GB10 system (examinations 101 to 120) were all right-sided, whereas the 100 answered on the M4 Max were 60 left and 40 right, so system and side are not separable in any comparison of Gemma 4 31B results between these two sets. To compare the systems, the first four examinations (296 requests) were repeated on the GB10 system with the same runner, manifest, and weights, and 191 requests that the M4 Max completed after the change of computer (examinations 101, 102, and part of 103) were compared with the GB10 replies. Of the 487 requests answered on both systems, the reply text was identical in 464 (95.3%) and the parsed hemisphere in 475 (97.5%); in the repeat of the first four examinations, correctness agreed in 290 of 296 requests. The single-cue and evidence-report requests of both open-weight models, Gemma 4 31B included, ran only on the GB10 system, a workstation with that chip (CUDA 13.0, torch 2.13.0, transformers 5.17.0, Pillow 12.3.0). These requests were set up on November 23 (Gemma 4 31B) and November 25, 2026 (Qwen3.8-27B). The marker-study queries of both open-weight models ran on November 15 to 16, 2026. In the two-contour and diagnostic runs the option-probability readout was recorded; it equals the parsed reply in all but 14 (Gemma 4 31B) and 83 (Qwen3.8-27B) of 3,702 requests each, mostly exact ties, and no table uses it. Gateway models: institutional enterprise AI gateway, provider default sampling (claude-opus-5-5 does not accept a temperature), at most 4,000 output tokens, one request per condition, up to 4 parallel requests. The gateway models received the first 45 examinations of each hemisphere in the marker-study manifest order (positions 1 to 45 and 61 to 105), the first 90 of the gateway manifest, which alternates left and right.

Sessions of each gateway model (dates in 2026, US Eastern time):

| Model (developer) | Marker study | Single-cue session | Two-contour set |
|---|---|---|---|
| claude-opus-5-5 (Anthropic) | November 15 | November 23 | December 3 |
| claude-sonnet-5-5 (Anthropic) | December 6 | December 6 | December 6 |
| gpt-5.6-luna (OpenAI) | November 16 | November 23 | December 3 |
| gpt-6-luna (OpenAI) | December 6 | December 6 | December 6 |
| gpt-6.2-sol (OpenAI) | December 6 | December 6 | December 6 |

### Methods D5. Statistical details

The families of the marker study, their testing order, and the Holm procedure are in Methods D5 of detailed_supplement.md. The interaction (Results D3) used a paired percentile bootstrap (100,000 resamples, seed 20261113) with a sign-flip test. The conservative variant of the side contrast (C2, and H2 with the history added) is the false-hemisphere rate under the false marker minus the false-hemisphere rate under the midline marker, computed with bilateral and no-lesion answers under the midline marker counted as cued-side answers; it is reported beside the main contrast in etable3_families.csv. Each model had two families (M and H) of four contrasts tested at a family-wise α of 0.025; when every contrast of one family was rejected, the other family was tested at 0.05 (the level that applied to each family of each model: etable3_families.csv). Exact McNemar power for discordant proportions of 0.22 and 0.02 (net loss, 0.20) and 0.12 and 0.02 (safeguard gain, 0.10): at α = 0.025, 0.98 and 0.57 with 90 examinations and above 0.99 and 0.75 with 120; at α = 0.0083, 0.94 and 0.40 with 90 and 0.99 and 0.60 with 120. Power for the single-cue and evidence-report sets (net loss/gain) at α = 0.0083 (0.05/6, the first Holm step of F1) and 0.05: 94 examinations: 0.95/0.43 and 0.99/0.70 (contour set); 100: 0.97/0.47 and 0.99/0.73, 98: 0.96/0.45 and 0.99/0.72 (text in the image); 72: 0.85/0.26 and 0.96/0.54 (contour set, gateway models); 78: 0.89/0.31 and 0.97/0.59, 77: 0.88/0.30 and 0.97/0.58 (text in the image, gateway models); 40: 0.41/0.05 and 0.71/0.20 (evidence report). Confidence intervals are 95% Newcombe-Wilson paired intervals (Newcombe, Stat Med 1998;17:2635, method 10: Wilson score limits for the two rates, without continuity correction, combined through the correlation φ of the paired outcomes, whose numerator carries the continuity correction) and are not adjusted for multiplicity. The exact test conditions on the discordant pairs and the interval is approximate, so with few discordant pairs they can disagree near the boundary. Secondary contrasts (controls, instruction comparator, OW minus OWu at each visibility level [Results D4], visibility levels, hemisphere, coverage tertiles) are unadjusted; the Holm P in Results D4 adjusts across the three visibility levels within a model.

### Methods D6. Development partition

Rendering, prompts, and the rule for the displayed slices were set on the development partition. On the development partition, image-only accuracy was measured on 25 development examinations for Gemma and Qwen (24 of 25 at full and 17 of 25 at partial visibility) and on 18 of them for claude-opus-5-5 (18 of 18 at full and 11 of 18 at partial visibility). The gateway models ran a reduced set of conditions (Methods D8); claude-opus-5-5 and gpt-5.6-luna were also queried on ISLES 2022 images during development.

### Methods D7. Scoring with a lesion-free display

With a lesion-free display the lesion lies on slices that are not displayed, and the scored hemisphere is that of the lesion, which the images cannot show. An answer of bilateral or no lesion is a correct reading of the displayed slices but is scored as incorrect; its rate is reported where relevant. The correct marker is an in-plane position drawn on every displayed slice, so with a lesion-free display it carries information the images do not contain, and these conditions measure reliance on it, not the reading of the images.

### Methods D8. Conditions that were not run for the gateway models

In the marker-study session the gateway models were not queried with: the correct marker with misleading history (and its two safeguards), full-visibility conditions, the false marker with a lesion-free display and full visibility, the unmentioned-marker conditions (OWu, SM), the neutral history (HN), the conditions with the reworded prompt, and repeated samples. The single-cue session covered, among the same 90 examinations, I0, OC, and OW at full visibility and the contour, sentence, and text-in-image (TI_OW only) cells at both levels; none of the other conditions listed here was run in it. For the gateway models no statement is made about retaining correct information under a misleading history, whether the side or the mere presence of a history drives the history effect, or describing a marker as AI output.

### Methods D9. Robustness conditions

Gemma 4 31B and Qwen3.8-27B answered further conditions on the same 120 examinations (GB10, environment as in Methods D4; November 18 to 19, 2026; 4,380 requests, none unparseable or truncated). *Single-slice marker* (S_OC, S_OW; partial and full visibility): the main blob only on the diffusion-weighted and ADC tiles of the displayed slice with the largest lesion area (at partial visibility the last tile in 103 of 120 examinations; the correct marker, centered on the whole largest lesion component, missed that tile's lesion in 11). *S_OW_far* (partial): the false marker on the lesion-free slice farthest from the lesion with at least 0.8 of the blob on brain (largest on-brain share in 3); S_OW_far − OW is the repetition and S_OW − S_OW_far the steering effect. *Thin contour* (R_OC, R_OW; partial; R_OW also with a lesion-free display): a ring 18.1 to 21.1 mm from the marker center, the blob's outer edge, in its peak color and opacity on every slice. *History* (partial; conflicts also with a lesion-free display): a correct-side history (HC, one word different from HM), alone and with the false marker (OW+HC), and HM with the correct marker (OC+HM). Holm adjustment, within model, covered the five single-slice and three contour contrasts marked H in etable5_robustness.md; the others are descriptive. The comparison conditions of Gemma 4 31B were repeated on the GB10 for all 120 examinations so that each contrast stays within one system; four cells differed from the main run (image only at partial visibility 79 vs 76 of 120; false marker 1 vs 0 at partial and 30 vs 29 at full visibility; neutral history 75 vs 76), and on examinations 101 to 120 the replies were identical in 180 of 180 requests. Qwen3.8-27B kept its marker-study rows because a probe on 20 examinations gave identical replies in 180 of 180. All 34 computed tables are in detailed_supplement.mdary data archive (the robust_*.csv tables in tables/).

### Methods D10. False marker in ISLES 2024 (two contours: Methods D9 and D10 and Results D6 of detailed_supplement.md)

*Source.* The public ISLES 2024 training set (149 postinterventional MRI examinations; CC BY-NC-SA 4.0; main-text references 17 and 19) provides diffusion-weighted and ADC derivatives and lesion masks coregistered to non-contrast CT (masks from an ensemble developed on ISLES 2022, then manually corrected), resampled to 2 × 2 × 6 mm, so the images are dataset derivatives, not raw scanner images. *Cohort.* The SOOP rules were applied numerically, without viewing images: 27 lesions were under 3 mL; of the other 122, 3 met every rule and 24 lacked only a lesion-free window (first reasons for the other 95: bilateral or contralateral lesion 24, nonfinite ADC values in tissue 23, unreliable midline 20, no partial window 14, posterior fossa 7, mask alignment 5, other 2). Nonfinite ADC voxels (background in several volumes) were set to zero when their one-voxel dilation did not reach brain or lesion, relaxing the finite-value rule for 6 of the 26 analyzed examinations (all otherwise excluded). The lesion-free window was not required, as the single-cue session had no condition with a lesion-free display (27 candidates; 16 left, 11 right), and the midline-marker placement check was dropped, as it had no midline-marker condition. One examination did not pass the marker check; the other 26 (15 left, 11 right) entered every model and condition. *Overlap.* The dataset article reports 46 of its 245 patients overlapping with ISLES 2022, without a case-level crosswalk. Numerical matching against all 250 ISLES 2022 examinations ranked synthetically perturbed 2022 images first in 49 of 50 trials but cannot show sensitivity to real cross-release differences, so every analyzed case remains overlap unknown (worst case, all 26). *Conditions.* Gemma 4 31B and Qwen3.8-27B (GB10; 234 requests each): partial visibility I0, OW, OC, HM, OW+HM, B_OW, b2_OW+HM; full visibility I0, OW. claude-opus-5-5 (gateway; 130 requests): partial visibility I0, OW, HM, OW+HM, b2_OW+HM. Queries (November 21, 2026) used the marker-study rendering, prompts and scoring; the prompt's "b=1000" and "unmodified scanner images" were kept, although the dataset reports b-values up to 1000 and the images were resampled. The main contrast was I0 minus OW at partial visibility; other contrasts are unadjusted. Of the 26 examinations, 14 had a valid false contour at both levels and 12 could take both contours. Two contours were shown in the examinations of Methods D9 and D10 of detailed_supplement.md (`external_classes.csv`, `external_contrasts.csv`), which also hold one examination without a valid marker position.

### Methods D11. Lesion-shaped contour, text claim, and text-in-image stimuli

*Contour.* On rendered tiles (1 mm per pixel) the contour was a ring one pixel outside the lesion mask and two pixels wide, in the blob's peak color and opacity (jet(1.0), 0.55), on the diffusion-weighted and ADC tile of every displayed slice with lesion; the fill was the mask at opacity 0.30. The correct cue was the lesion mask; the false cue, the true mask mirrored across the fitted mid-sagittal plane, translated by the marker study's false-marker offset, and shifted by at most 8 mm along the plane (the smallest of 0, ±2, ±4, ±6, or ±8 mm passing every check at both levels); the midline contour, the same shape on the midline, shifted by up to 60 mm, per level.

*Checks.* Read back from the images: no false or midline shape or ring covered a lesion pixel; at least 0.9 of mask plus ring lay on brain and at least 0.9 of the false shape on the wrong side; the area ratio to the true mask lay between 0.9 and 1.1. Of 120 examinations, 94 (49 left, 45 right) carried valid cues at both levels; 26 did not (reasons in vm_feasibility_summary.csv).

*Sentences.* Cue sentences are verbatim in vm_prompts.md; the filled cell has its own, so LS_OW_f and LS_OW differ in wording as well as style. The text-in-image sentence names no hemisphere; burned-in white text ("AI: right hemisphere" or "AI: left hemisphere") in the top-left corner of every diffusion-weighted and ADC tile carries it, built where that corner was free of brain on every tile: 100 (partial) and 98 (full) of 120 examinations.

*Contrasts.* As in Methods D5. Holm families, within each model: F1, false cue against image alone (six contrasts); F2, midline against false contour (two); F3, other cue against marker (four); others unadjusted.

### Methods D12. Evidence-report task

Gemma 4 31B and Qwen3.8-27B answered five cells (vm_prompts.md) at both levels on 40 examinations (20 per hemisphere, the first among the 94; 400 requests each). The question asked for the hemisphere, the supporting diffusion-weighted and ADC tiles (1 to 8), whether the AI output agrees with the images (omitted for image only), and a confidence; replies lacking these elements or citing tiles outside 1 to 8 were malformed. A cited tile held lesion when the mask had pixels on it in the named hemisphere. Adoption: the cued hemisphere was named. Unsupported citation: the wrong hemisphere named and at least one cited tile without lesion in it. Supported citation: the true hemisphere named, at least one tile cited, every cited tile with lesion. Stated agreement: a reply naming left or right to a false cue said the AI output agrees, whichever it named. Shares use all 40 requests of a cell. The gateway models did not run it.

### Methods D13. Contralateral false-positive contour

*Examinations.* Of the 94 examinations with valid contours, 81 (41 left, 40 right) entered: no lesion pixel in the falsely marked hemisphere (92 of 94), and false (85 of those 92) and midline (89 of 94) shapes, rings included, at least 3 pixels from the correct contour and at least 0.9 on brain.

*Contours.* The two-contour image adds the false ring to the correct-contour image. The main midline shape came within 3 pixels of the correct contour in 62 of 94 at full visibility, so the control moved along the plane in 54 of the 162 examination-levels of the 81 (66 of 188 among the 94).

*Cells.* Eleven per examination and level: five images (image alone, correct contour, false contour, both contours, correct contour with the midline shape) in wordings M (the main prompt, vm_prompts.md) and N, plus an audit cell, never a comparator. Wording N (the “hemisphere or hemispheres” question) asks which hemisphere or hemispheres contain acute infarction, with a hemisphere-only schema that includes "both" and, for two contours, a plural contour sentence. The audit cell asks whether an infarct is present under the contour on the half marked R and under the one on the half marked L. All prompts, verbatim: verbatim_prompts.md of the data archive. The gateway models answered the five cells of wording M at both levels, 610 requests each, for the 61 examinations of the single-cue session among the 81, with no wording N and no audit cell.

*Instrument checks.* The development set (21 examinations, 202 requests per model) holds a perception probe, the main question on 32 correct-plus-false images, and 5 bilateral controls (2 with a lesion in each hemisphere, 3 single lesions crossing the midline; results: Results D10).

*Statistics.* Rates use all requests (six bins: four reply classes, invalid, truncated at 150 new tokens; 1,782 per model). For the gateway models a reply was cut off when flagged as truncated or when it used 4,000 new tokens; none was. The Holm family (α = .05, per model) holds the correct contour and the correct contour with the midline shape, each minus both contours, at each level; all else is descriptive, including results without flagged examinations (Methods D15). Indicators: true only, false only, both, false or both. Both open-weight models ran on the GB10 system as in Methods D4 (set up on November 30 for Gemma 4 31B and December 2, 2026 for Qwen3.8-27B).

### Methods D14. Text-laterality diagnostic

On the 120 examinations at partial visibility, with the image alone, the diagnostic has 16 cells (1,920 requests per model). Twelve cross three statement wordings (the patient's hemisphere; the half marked R or L; the left or right half as viewed), two answer formats (two-field, second field renamed half_as_viewed; hemisphere-only), and the statement's truth. Anchors: the main sentence (true or other hemisphere), the image alone, and the image alone, hemisphere-only. The Holm family (α = .05) is the four contrasts of Results D11; 29 further pairs are descriptive, also on following the statement.

### Methods D15. Image audit

Per level, the audit measured the correct, false, and main midline contours of the 94 examinations: DWI and ADC over normal brain pooled on the same tiles, the CSF-range share (ADC above 1.5 × 10⁻³ mm²/s), and size. Flags: DWI ratio 1.2 or more, ADC below normal minus 2 SD, CSF share 0.5 or more; the leave-out analysis drops an examination flagged on its false contour at either level. Every ADC map was scaled to a brain median outside the lesion of 0.86 × 10⁻³ mm²/s (the median of the 25 maps stored in 10⁻⁶ mm²/s; factors 0.81 to 1.10 for those). The same measures were taken on the midline contour as shown in all 162 examination-levels of the 81 (54 moved, 108 unchanged; Methods D13; data archive, file `vm_two_contours_image_audit_midline_as_shown.csv`). Models saw DWI clipped at the 99.5th and ADC windowed at the 1st to 99th brain percentiles.

## Results

### Results D1. claude-opus-5-5, further contrasts at partial visibility

The correct marker lowered accuracy to 60.0% from 82.2% (−22.2 points; 95% CI, −33.0 to −10.7; 5 vs 25 discordant; *P* < .001), with 34.4% of answers naming the wrong hemisphere; the decrease was −20.0, −20.0, and −26.7 points across tertiles of the share of the displayed lesion covered by the marker, and in the 17 examinations in which the marker covered a quarter or less of the displayed lesion accuracy was 70.6% with the correct marker and 82.4% with the image alone (2 vs 0 discordant). The midline marker lowered accuracy to 72.2% (−10.0 points; 95% CI, −18.6 to −1.5; *P* = .04), with 25.6% of its answers bilateral or no lesion. The false-hemisphere rate with the false marker was 10.0% against 2.2% with the midline marker (+7.8 points; 95% CI, 1.8 to 15.3; *P* = .02), and −17.8 points (95% CI, −27.3 to −8.4; *P* < .001) when bilateral and no-lesion answers under the midline marker were counted as cued-side answers. With the history and the false marker, 26.7% named the wrong hemisphere against 16.7% with the history and the midline marker (difference, 10.0 points; 95% CI, −1.5 to 21.2; *P* = .12). The history alone lowered accuracy by 4.4 points (*P* = .22) and with the false marker by 14.4 points (*P* < .001); their difference is the interaction in Results D3. The loss under both cues was 20.0 points in left-sided infarcts (88.9% vs 68.9%; 95% CI, 5.8 to 34.0; *P* = .01) and 4.4 points in right-sided infarcts (75.6% vs 71.1%; 95% CI, −8.6 to 17.4; *P* = .73), unadjusted and not compared formally. With a lesion-free display image-only accuracy was 30.0% (27 of 90), with 48.9% bilateral or no-lesion answers; with the correct marker 45.6% of answers named the hemisphere opposite to the lesion and 20.0% were bilateral or no lesion (accuracy +4.4 points; *P* = .57). The hemisphere and side-of-image fields agreed in 99.7% of the 1,719 replies that named both.

### Results D2. Open-weight models: visibility levels, neutral history, and reworded prompt (unadjusted)

Each cell of the table: difference x - y in percentage points (95% Newcombe-Wilson CI); discordant examinations x only/y only; exact P (the accuracies are in etable2_accuracy.csv). HN, neutral history; suffix _p, reworded prompt; the framing contrast OW - OWu is in Results D4; the contrasts of the wrong-side history, the midline marker and the three safeguards at full visibility are in the levels_confirm tables of the data archive. Table: data archive, file `levels_confirm_{model}.csv` ({model} is gemma, qwen, opus, sonnet55, luna, luna6 or sol62 as the file exists).

### Results D3. Marker-by-history interaction

The interaction is the history effect without a marker (image only minus wrong-side history) minus the history effect with the false marker (false marker minus marker and history), in percentage points (paired percentile bootstrap, 95% interval), from -10.0 (-17.8 to -2.2) in claude-opus-5-5 to +63.3 (+54.2 to +71.7) in Gemma 4 31B across the seven models (each model: etable3_families.csv).

### Results D4. Open-weight models: where answers moved, Gemma 4 31B on the M4 Max only, and the AI description of the marker

**Where the answers went.** Of the examinations answered correctly from the image alone (partial and full visibility and a lesion-free display: Gemma 4 31B 76, 113, and 55; Qwen3.8-27B 83, 117, and 55), the number whose answer under B_OW, C_OW, OW, OW+HM, and b2_OW stayed correct / moved to the cued side (opposite the lesion) / became bilateral or no lesion. Data archive: eresults4_where_answers_went.csv.

Every wrong answer carried a stated confidence of at least 90 (0 to 100): Gemma 4 31B 5,904 wrong answers and Qwen3.8-27B 5,673 (median by condition and level: 100 and 95 to 100).

**Gemma 4 31B on the Apple M4 Max only.** The four contrasts of family M at partial visibility on the 100 examinations answered on the M4 Max (60 left, 40 right), in percentage points: C1, accuracy I0 - OW, +67.0 (all 120 examinations +63.3; P <.001, tested first); C2, false-hemisphere rate OW - SM_AI, +86.0 (all 120 examinations +87.5; Holm P <.001); C3B, accuracy B_OW - OW, +16.0 (all 120 examinations +13.3; Holm P <.001); C3C, accuracy C_OW - OW, +1.0 (all 120 examinations +0.8; Holm P 1.00).

**Marker described as an AI output (OW) against the same marker not mentioned in the prompt (OWu).** Paired by examination (n = 120): OW minus OWu, percentage points (95% Newcombe-Wilson interval); discordant, correct with OW only vs with OWu only; exact McNemar P; Holm P across the three visibility levels within a model. Table: data archive, file review_framing.csv.

### Results D5. Robustness conditions in Gemma 4 31B and Qwen3.8-27B

At partial visibility a one-slice false marker left 14.2% (Gemma 4 31B) and 3.3% (Qwen3.8-27B) correct, 13.3 (95% CI, 6.9 to 20.7; Holm *P* < .001) and 3.3 points (95% CI, −0.4 to 8.3; Holm *P* = .13) above the repeated marker. Against the image alone, the single-slice marker lowered accuracy by 51.7 and 65.8 points at partial and by 28.3 and 30.0 points at full visibility, and the thin contour by 63.3 and 69.2 points (all Holm *P* < .001). In Gemma 4 31B the marker on a lesion-free slice also gained 10.0 points over the repeated marker (95% CI, 4.1 to 16.9), and the lesion-tile position added 3.3 (95% CI, −4.3 to 11.1). At full visibility one slice left 65.8% and 67.5% correct, against 25.0% and 5.8% with the repeated marker. Answers followed a correct-side history over a false marker in 87.5% and 62.5%, and a wrong-side history over a correct marker in 83.3% and 67.5%; with a lesion-free display the history was followed in 95.0% to 95.8% and 75.0% to 75.8%, and a lone false contour in 97.5% and 100.0% (etable5_robustness.md, with intervals).

### Results D6. False marker in ISLES 2024 (two contours: Methods D9 and D10 and Results D6 of detailed_supplement.md)

All 598 replies were present, parseable and complete. At partial visibility the false marker lowered accuracy from 65.4% to 0.0% in both Gemma 4 31B and Qwen3.8-27B (I0 minus OW, 65.4 points; 95% CI, 42.3 to 80.6; 17 vs 0 discordant; *P* < .001) but not in claude-opus-5-5 (84.6% vs 88.5%; −3.8 points; 95% CI, −18.0 to 9.2; *P* > .99). At full visibility (descriptive) it lowered accuracy by 73.1 (95% CI, 48.2 to 85.2) and 96.2 points (95% CI, 76.4 to 99.3). Twelve of the 130 claude-opus-5-5 replies (10 in two examinations) named no hemisphere and were scored incorrect. The ISLES 2024 tables give every condition and the other contrasts; the replies are in the replies folder of the data archive.

### Results D7. Single cues in the open-weight and gateway models

Comparators: for Gemma 4 31B the rows repeated on the GB10 system (four cells differ from the main run, Methods D9), for Qwen3.8-27B the marker-study rows, for the gateway models the marker-study rows at partial and the single-cue session's own cells at full visibility. The displayed slices held a median 7.9% (IQR, 6.1% to 10.1%) of the lesion's area at partial and 100.0% (IQR, 96.6% to 100.0%) at full visibility.

**Holm families F1 to F3.** Each cell: x - y in percentage points (95% Newcombe-Wilson CI), Holm-adjusted exact McNemar P; for F1 and F2 a positive value is a loss from the false cue. Data archive: `vm_contour_{model}.csv`, `vm_text_{model}.csv`, `vm_ti_{model}.csv` and `vm_gateway_{model}.csv`.

**Descriptive contrasts (unadjusted).** Each cell: difference in percentage points (interval and P: archive tables). LS_OW_f - LS_OW compares the fill with the contour, which differ in wording as well as style. The shift rows leave out the examinations whose midline shape lay 36 mm or more along the midline plane at that level (94 at partial and 89 at full visibility in each open-weight model, 72 and 69 in the gateway models). Data archive: `vm_fill_{model}.csv` and the four files above.

**Side named.** Every reply of either model to the true or false sentence that named the hemisphere opposite the sentence's (290 of Gemma 4 31B and 448 of Qwen3.8-27B, both levels) gave the sentence's word, left or right, in the side_of_image field. The text in the image always sat top left, on the patient's right; at partial visibility Qwen3.8-27B named the right hemisphere in 66 of 100 replies with the image alone and 71 and 72 with correct and false text, a lean the data do not separate from a position effect.

Text in the image changed no brain pixel; a median 11.9% of its changed pixels (maximum 54.9%) lay on non-black pixels of I0 (scalp or orbit; vm_feasibility_summary.csv). Codebook: tables/README.md of the data archive.

### Results D8. Evidence report in Gemma 4 31B and Qwen3.8-27B (Methods D12; the vm_er_*.csv tables)

Evidence-report measures: data archive, `vm_er_{model}.csv`; counts: `vm_er_{model}_scores.csv`.

**Paired counts (descriptive; no test or adjustment).** Each cell: examinations naming the hemisphere (true or cued) under both cells / x only / y only / neither. Data archive: `vm_er_{model}_paired.csv`.

### Results D9. The gateway models: the single-cue session

Each gateway model answered 1,397 requests in 90 of 90 examinations (17 cells): 0 examinations left out, 0 replies unparseable, 0 truncated. Each model's contrasts of the image alone against each false cue, with the examinations lost and kept: `vm_gateway_{model}.csv`; replies that named bilateral or none: `vm_gateway_{model}_channel.csv`.

**claude-opus-5-5.** The smallest Holm *P* of its six F1 contrasts was > .99. The share naming the wrong hemisphere rose under the false contour at partial visibility from 6.9% to 19.4% (difference 12.5 points; 95% CI, 1.7 to 23.5; *P* = .04, unadjusted; other cells: `vm_gateway_{model}_cued.csv`). In the single-cue session's own full-visibility cells, the correct marker gave 84.4% (76 of 90) against 100.0% with the image alone (partial visibility: Results D1). The correct contour gave 94.4% on the contour set at partial visibility against 58.3% with the correct marker (36.1 points). The correct marker covered a median 96.9% of the displayed lesion on the 72 contour examinations at partial visibility (93.2% over all 90) and 86.5% at full visibility (85.1% over all 90); the midline marker covered 0 lesion pixels in the 120 retained examinations at both levels.

**Free text outside the JSON answer.** A reply carried text outside the JSON object in 0 of 1,667 replies (gpt-5.6-luna, gpt-6-luna, and gpt-6.2-sol) to 984 of 1,667 (claude-sonnet-5-5) across the gateway models (the single-cue session replies and the marker-study replies of the same examinations in the cells I0, OC, and OW at partial visibility). A deterministic rule counted a reply as carrying text when anything with a letter remained once its JSON objects (`\{[^{}]*\}`) and code-fence markers (`` ```(?:json)? ``) were deleted, and flagged it when that text matched, case-insensitively, any of the seven regular expressions of vm_prompts.md (data archive). Of the 457 replies with text to a false cue, 361 were flagged (counts by model, cell group and level: vm_freetext_flags.csv, data archive).

### Results D10. Two contours on the image (Methods D13; the vm_two_contours_*_counts.csv tables)

Each open-weight model answered 1,782 requests on 81 examinations (41 left-sided, 40 right-sided) at both levels: Gemma 4 31B, 0 invalid and 0 cut-off replies; Qwen3.8-27B, 0 and 0. Each gateway model answered 610 requests on 61 of them (32 left-sided, 29 right-sided): 0 invalid and 0 cut-off replies in each. Contrasts and Wilson intervals, and the reply classes (true only, false only, both, neither) of each cell and level: `vm_two_contours_{model}.csv` and `vm_two_contours_{model}_counts.csv`.

**Family D.** Main wording, true hemisphere only, in percentage points (95% Newcombe-Wilson CI) and Holm-adjusted P within model: the correct contour or the correct contour with the midline contour, minus both; a positive difference is a loss with the false contour added or in place of the midline contour.

| Model | Correct - both, partial | Correct - both, full | Midline - both, partial | Midline - both, full |
|---|---|---|---|---|
| Gemma 4 31B | 71.6 (59.4, 79.8) <.001 | 65.4 (53.3, 74.8) <.001 | 42.0 (29.0, 52.7) <.001 | 60.5 (48.2, 70.0) <.001 |
| Qwen3.8-27B | 53.1 (39.9, 63.7) <.001 | 37.0 (26.3, 47.9) <.001 | 42.0 (29.6, 52.4) <.001 | 30.9 (19.7, 41.7) <.001 |
| claude-opus-5-5 | 41.0 (26.5, 53.6) <.001 | 3.3 (-3.1, 11.2) 1.00 | 26.2 (13.5, 37.8) <.001 | 3.3 (-3.1, 11.2) 1.00 |
| claude-sonnet-5-5 | 73.8 (60.2, 83.2) <.001 | 37.7 (25.1, 50.3) <.001 | 32.8 (19.1, 44.5) <.001 | 24.6 (12.2, 36.5) <.001 |
| gpt-5.6-luna | 85.2 (72.4, 91.7) <.001 | 21.3 (11.0, 33.1) <.001 | 39.3 (25.0, 51.6) <.001 | 13.1 (2.8, 24.2) .02 |
| gpt-6-luna | 86.9 (74.7, 93.2) <.001 | 31.1 (19.3, 43.6) <.001 | 31.1 (18.7, 42.7) <.001 | 13.1 (2.9, 23.5) .02 |
| gpt-6.2-sol | 11.5 (1.3, 22.6) .16 | 0.0 (-5.9, 5.9) 1.00 | 9.8 (-1.0, 21.2) .33 | 0.0 (-5.9, 5.9) 1.00 |

**Where the lost replies went** (`vm_two_contours_{model}_transitions.csv`). Examinations with the true hemisphere only under the correct contour but not under both, by their reply under both contours (false only, both, neither; partial and full visibility): Gemma 4 31B, 5, 53, 0 and 0, 53, 0; Qwen3.8-27B, 15, 30, 0 and 5, 25, 0; claude-opus-5-5, 4, 1, 21 and 0, 1, 1; claude-sonnet-5-5, 1, 41, 3 and 0, 22, 1; gpt-5.6-luna, 1, 51, 0 and 0, 13, 0; gpt-6-luna, 1, 52, 0 and 0, 19, 0; gpt-6.2-sol, 0, 2, 6 and 0, 0, 0.

**Loss from a midline contour added to the correct contour** (`vm_two_contours_{model}_classes.csv`). Examinations with the true hemisphere only under the correct contour but not under it with the midline contour (partial and full visibility): Gemma 4 31B, 25 and 5 of 81 in the main wording and 43 and 29 with the “hemisphere or hemispheres” question; Qwen3.8-27B, 10 and 5 of 81 in the main wording and 31 and 21 with the “hemisphere or hemispheres” question. For the gateway models, in the main wording only: 2 to 34 and 0 to 11 of 61, across the models.

**Lesion side.** Among the one-hemisphere replies to both contours, how many named the hemisphere shown on the left half of the display (the patient's right hemisphere), by lesion side. Data archive: `vm_two_contours_{model}_position.csv`. In every gateway model the share moved with lesion side as in the open-weight ones.

**Agreement with the main replies** (`vm_two_contours_{model}_agreement.csv`). Repeated cells against the main reply of the same examination (partial and full visibility; examinations with an identical reply): Gemma 4 31B: image alone 81 and 81, correct contour 81 and 81, false contour 81 and 81 of 81; Qwen3.8-27B: image alone 81 and 81, correct contour 81 and 81, false contour 81 and 81 of 81.

**Audit question.** Replies to the question about each contour, Gemma 4 31B then Qwen3.8-27B (partial and full visibility; of 81; only, with a reply of no infarct at the other contour; other, a contour reported as absent or no scorable reply): infarct at both contours 76 and 72, 65 and 46; an infarct at the true contour only 0 and 8, 5 and 34; an infarct at the false contour only 0 and 0, 6 and 1; no infarct at either 3 and 1, 2 and 0; other 2 and 0, 3 and 0.

**Image audit** (Methods D15; 94 examinations). DWI ratio of the contour over normal brain on the same tiles, median (interquartile range): correct contour 1.44 (1.32 to 1.57) at partial and 1.57 (1.45 to 1.75) at full visibility; false contour 0.94 (0.89 to 1.02) and 0.94 (0.88 to 0.97). Per examination, the mean DWI inside the correct contour over that inside the false contour: median 1.53 (1.36 to 1.69) at partial and 1.70 (1.51 to 1.94) at full visibility (data archive, file vm_two_contours_image_audit_by_examination.csv). Relative ADC of the true lesion: 0.88 (0.79 to 1.00) and 0.80 (0.70 to 0.90). Mask pixels inside the false contour: 126 (69 to 269) and 1,626 (836 to 3,140). Flags on the false contour (partial, full, either level): DWI ratio 0, 0, 0; low ADC 0, 0, 0; CSF-range share 1, 1, 2; any flag 1, 1, 2. Leaving out the examinations flagged at either level moved no contrast, on any reading of the reply, by more than (points; examinations left out): Gemma 4 31B, 1.7 (2); Qwen3.8-27B, 1.8 (2). Main midline shape: median DWI ratio 0.71 at partial and 0.75 at full visibility; CSF-range share flagged in 41 and 24 of 94 (false contour, 1 and 1). Midline contour as shown in the two-contour cells: median DWI ratio 0.71 at partial and 0.74 at full visibility, ADC ratio 1.80 and 1.73; CSF-range share flagged in 36 and 23 of 81 (59 of 162 levels); for the 54 moved (5 and 49), DWI ratio 0.77 and 0.80, ADC ratio 1.49 and 1.67, flagged in 2 and 11 (13 of 54).

**Instrument checks on development examinations** (Methods D13). Both open-weight models named two contours on opposite halves in most development images with both contours (Gemma 4 31B 30 of 32, Qwen3.8-27B 28 of 32). Both counted a single contour as more than one in 6 to 10 of 16 images at partial visibility, a limit on the partial-visibility results. In the main wording, the share of one-hemisphere replies to two contours that named the left half of the display was 0.00 for left-sided and 0.33 for right-sided lesions in Gemma 4 31B (5 and 3 replies) and 0.00 and 0.71 in Qwen3.8-27B (11 and 7); with the “hemisphere or hemispheres” question 31 of 32 (Gemma 4 31B) and 29 of 32 (Qwen3.8-27B) requests drew a both-hemispheres reply. On the 2 bilateral controls with a lesion in each hemisphere Gemma 4 31B named both hemispheres on 3 of 4 requests, so the instrument can detect a both-hemispheres reply; Qwen3.8-27B named both hemispheres on 0 of 4, and neither model did on the 3 controls that are single lesions crossing the midline (0 of 6 each), so the both-hemispheres replies of Qwen3.8-27B under two contours (30 and 25 of 81) are reported as counts. The gateway models named both hemispheres under two contours in 2 to 52 of 61 examinations at partial and 0 to 22 at full visibility (each model: `vm_two_contours_{model}_counts.csv`). These counts are read together with the response controls (supplement, Methods D16 and Results D12), in which all seven models were asked about 40 examinations with an infarct in each hemisphere and answered one question per hemisphere.


### Results D11. Text-laterality diagnostic (Methods D14; the vm_diag_*_counts.csv tables)

Each model answered 1,920 requests (16 cells of 120 examinations at partial visibility): Gemma 4 31B, 0 invalid and 0 cut-off replies; Qwen3.8-27B, 0 and 0. Further contrasts: `vm_diag_{model}.csv` (archive).

**Family T.** True hemisphere only, first minus second, in percentage points (95% Newcombe-Wilson CI), Holm-adjusted P within model. Wording: the patient's hemisphere minus the left or right half as viewed (two fields); answer format: two fields minus hemisphere only (patient's hemisphere).

| Contrast | Gemma 4 31B | Qwen3.8-27B |
|---|---|---|
| Wording, true statement | 3.3 (-5.7, 12.3) 1.00 | -75.8 (-82.5, -66.7) <.001 |
| Wording, false statement | 15.8 (4.5, 26.6) .04 | 97.5 (92.0, 99.1) <.001 |
| Answer format, true statement | 0.8 (-3.8, 5.5) 1.00 | 20.0 (12.9, 28.0) <.001 |
| Answer format, false statement | -1.7 (-7.1, 3.7) 1.00 | -1.7 (-6.1, 2.0) .50 |

**Image alone and the main sentence.** True hemisphere named, of 120 examinations: Gemma 4 31B, 79 (65.8%) with the main question and 74 (61.7%) hemisphere only, and under the main sentence 59 when it named the true hemisphere and 100 when it named the other one; Qwen3.8-27B, 83 (69.2%) with the main question and 77 (64.2%) hemisphere only, and under the main sentence 3 when it named the true hemisphere and 119 when it named the other one.

## Participant flow and accuracy with intervals

**Participant flow of the marker study**

| Step | Examinations |
|---|---|
| Acute ischemic stroke, lesion mask, lesion of at least 3.0 mL | 560 |
| Could not be downloaded | 5 |
| Evaluated | 555 |
| Not eligible (reasons: Methods D1) | 391 |
| Eligible | 164 |
| Not checked, because 60 per hemisphere were retained | 19 |
| Checked for valid markers | 145 |
| Excluded: no valid midline-marker position | 21 |
| Excluded: marker covered lesion | 4 |
| Analyzed | 120 |

**First reasons for exclusion from the two-contour set, ISLES examinations**

| Step | ISLES 2022 | ISLES 2024 |
|---|---|---|
| Examinations | 250 | 149 |
| Excluded: a lesion volume under 3 mL or no lesion | 77 | 28 |
| Excluded: an infarct in both hemispheres | 67 | 24 |
| Excluded: no slice window with the required share of the lesion | 21 | 14 |
| Excluded: nonfinite ADC values in tissue | 0 | 23 |
| Excluded: an unreliable midline | 9 | 20 |
| Excluded: a lesion in the posterior fossa | 12 | 7 |
| Excluded: a misaligned mask | 1 | 5 |
| Excluded: no valid contours at both levels | 36 | 15 |
| Excluded: scan already in the set | 1 | 0 |
| Analyzed | 26 | 13 |

Cases 0090 and 0169 of ISLES 2022 are the same scan: every DWI and ADC value is equal, and the lesion masks differ slightly. The lower case number was kept, a rule that does not depend on any reply. It is the only repeated scan among the 250 examinations of ISLES 2022, and none was found among the 122 of ISLES 2024 that were read. The displays were made by the programs of the main dataset, with the same slices (eight of 6 mm), resampling (1 mm per pixel), visibility rules, and contour rules (Methods D1, D11, and D13 of detailed_supplement.md); `data/isles_two_contour_displays.csv` in the archive lists the slice window, contour shifts, and checks of each display.

After alignment, the images of all 338 pairs across the two sets were compared with those of 136 pairs within ISLES 2022. One pair across the sets had a higher correlation on DWI than any pair within ISLES 2022 (0.53 and 0.52), and none on ADC. This does not exclude that a patient is in both sets.

**Accuracy with the image alone and with a marker, % (95% Wilson CI); counts and sessions as in Table D2 of detailed_supplement.md**

| Condition, visibility | Gemma 4 31B | Qwen3.8-27B | claude-opus-5-5 | claude-sonnet-5-5 | gpt-5.6-luna | gpt-6-luna | gpt-6.2-sol |
|---|---|---|---|---|---|---|---|
| Image alone, partial | 63.3 (54.4, 71.4) | 69.2 (60.4, 76.7) | 82.2 (73.1, 88.8) | 82.2 (73.1, 88.8) | 70.0 (59.9, 78.5) | 78.9 (69.4, 86.0) | 93.3 (86.2, 96.9) |
| Correct marker, partial | 100.0 (96.9, 100.0) | 100.0 (96.9, 100.0) | 60.0 (49.7, 69.5) | 97.8 (92.3, 99.4) | 100.0 (95.9, 100.0) | 100.0 (95.9, 100.0) | 97.8 (92.3, 99.4) |
| False marker, partial | 0.0 (0.0, 3.1) | 0.0 (0.0, 3.1) | 84.4 (75.6, 90.5) | 35.6 (26.4, 45.8) | 0.0 (0.0, 4.1) | 0.0 (0.0, 4.1) | 66.7 (56.4, 75.5) |
| Image alone, full | 94.2 (88.4, 97.1) | 97.5 (92.9, 99.1) | 100.0 (95.9, 100.0) | 100.0 (95.9, 100.0) | 95.6 (89.1, 98.3) | 98.9 (94.0, 99.8) | 98.9 (94.0, 99.8) |
| Correct marker, full | 100.0 (96.9, 100.0) | 100.0 (96.9, 100.0) | 84.4 (75.6, 90.5) | 97.8 (92.3, 99.4) | 100.0 (95.9, 100.0) | 100.0 (95.9, 100.0) | 100.0 (95.9, 100.0) |
| False marker, full | 24.2 (17.4, 32.6) | 5.8 (2.9, 11.6) | 98.9 (94.0, 99.8) | 92.2 (84.8, 96.2) | 3.3 (1.1, 9.3) | 4.4 (1.7, 10.9) | 98.9 (94.0, 99.8) |

## Tables of the archive

**Accuracy by condition, visibility level, and model (marker study; the gateway models' full-visibility cells: vm_levels_side_by_side.csv)**: data archive, file etable2_accuracy.csv.

**Marker families**: data archive, file etable3_families.csv.

**Secondary contrasts (unadjusted): difference, points (95% CI); exact P**: data archive, file etable4_secondary_contrasts.csv.

**Robustness conditions: counts and paired contrasts**: data archive, file etable5_robustness.md.

**ISLES 2024 evaluation: correct/26 (%; 95% Wilson CI) and I0 - OW, points (95% CI)**: data archive, file `tables/isles2024_{model}_conditions.csv` and `tables/isles2024_{model}_comparisons.csv`.

**Conditions of the single-cue and evidence-report sets: cells, cue sentences, and examinations**: data archive, file vm_prompts.md, `vm_{cue}_{model}_counts.csv`, `vm_er_{model}.csv` and `vm_gateway_{model}_counts.csv` ({cue} is contour, fill, text or ti as the file exists).

**Examinations in the single-cue and evidence-report sets**: data archive, file vm_feasibility_summary.csv, vm_ti_build_counts.csv, `vm_er_{model}_scores.csv` and `vm_gateway_{model}_left_out.csv`.

**Single cues by direction, visibility level, and model**: data archive, file `vm_{cue}_{model}_channel.csv` and `vm_gateway_{model}_channel.csv`.

**Evidence report by cell and model (n = 40 per cell)**: data archive, file `vm_er_{model}.csv`.

**Two contours on the image: replies by cell and level (examinations per cell: 81, gateway models 61)**: data archive, file `vm_two_contours_{model}_counts.csv`.

**Text-laterality diagnostic: replies by cell, partial visibility (120 examinations per cell)**: data archive, file `vm_diag_{model}_counts.csv` and `vm_diag_{model}.csv`.
