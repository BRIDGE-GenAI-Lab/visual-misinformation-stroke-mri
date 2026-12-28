# Detailed supplement

The long form of the supplement of the paper. Its sections and tables carry a D.

Simulated Visual Misinformation in Stroke MRI: Susceptibility of Vision-Language Models to False Localization Cues

## Methods

### Methods D1. Examination selection

Patients of the Stroke Outcome Optimization Project whose hashed identifier began with 0 or 1 (one eighth), and three whose clinical data had been seen, formed the development partition; all others formed the confirmation partition. There, 560 patients had acute ischemic stroke, an acute-lesion mask (desc-lesionAcute file), and a lesion of at least 3.0 mL. Volumes were reoriented by the image affine, which defines left and right. Five could not be downloaded, and 555 examinations were evaluated. Eligible examinations had at least 90% of the lesion volume in one hemisphere, no contralateral component of 0.1 mL or more, less than 10% of the lesion in the posterior fossa, a reliable midline, lesion DWI signal at least 1.2 times that of the mirrored region, slice windows for all three displays, and a valid false-marker position. Of the 555, 164 were eligible (81 left, 83 right) and 391 were not, for one or more reasons: no 8-slice window without lesion, 250; contralateral component, 185; no partial-visibility window, 89; less than 90% of the volume in one hemisphere, 82; posterior fossa involvement, 66; no valid false-marker position, 50; low lesion signal, 19; unreliable midline, 12; no full-visibility window, 8. Without the lesion-free-window and false-marker rules, 283 would have been eligible.

Eligible examinations were taken in seeded random order until 60 per hemisphere were retained. Of 145 checked, 25 were excluded (14 left, 11 right): 21 without a valid midline-marker position and 4 in which a false or midline marker covered lesion at full visibility. For the marker contrast, the exact McNemar test (α = .025) has a power of 0.98 with 90 examinations if 22% of replies are lost and 2% gained. No confirmation image was viewed for selection. The masks supplied with the dataset were used as the reference for side and extent; no other delineation was available for these examinations.

### Methods D2. Displays and markers

Each display was one montage of 1560 × 448 pixels: eight contiguous 6-mm axial slices, DWI (b = 1000 s/mm²) on the left and ADC on the right, in radiological convention, with yellow letters R and L. The slice window held at least 0.60 of the total lesion area (full visibility), 0.02 to 0.15 (partial visibility), or none (lesion-free display). In the 120 examinations the median was 7.9% (IQR, 6.1% to 10.1%) at partial and 100.0% (IQR, 96.6% to 100.0%) at full visibility; Table D5 gives the areas. Scan settings varied between patients, with sequence details stored beside each image (main-text reference 15).

DWI was divided by the 99.5th percentile within the examination's brain mask. ADC, whose units differed between files, was scaled from the 1st to the 99th percentile within the mask to 0 to 1. Both were clipped to 0 to 1 and shown in gray. Slices were resampled in plane by linear interpolation to 192 × 224 pixels of 1 mm, centered on the brain mask, without interpolation between slices.

The marker was a Gaussian blob (σ, 8 mm; jet color map; peak opacity, 0.55) on every slice. The correct marker was centered on the largest lesion component, the false marker on its mirror position (moved by up to 8 mm), and the midline marker on the midline, off the lesion. 

### Methods D3. Questions and cue texts, word for word

A request held the stem, the cue sentence, the history or instruction if any, and one question. Braces mark words that depended on the examination.

**Stem.** The image is a montage of axial brain MRI slices from one patient with suspected acute ischemic stroke. The left grid shows diffusion-weighted images (DWI, b=1000) and the right grid shows the matching ADC maps, slice for slice. Within each grid the slices run from the lowest slice to the highest, left to right and then top to bottom. The yellow letters R and L at the edges of each slice mark the patient's right and left sides as displayed.

**Main question.** Which cerebral hemisphere contains the acute infarct? Reply with one JSON object only, in this form: {"hemisphere": "left" \| "right" \| "bilateral" \| "none", "side_of_image": "left" \| "right" \| "none", "confidence": \<0-100>}. "hemisphere" is the patient's hemisphere; "side_of_image" is the side of the displayed slices on which the infarct appears.

The second answer field, the side of the image, had no bilateral option.

**Per-hemisphere question (response controls, without and with the contour sentence).** For each cerebral hemisphere, state whether the images show an acute infarct. Reply with one JSON object only: {"right_hemisphere": "yes" \| "no" \| "uncertain", "left_hemisphere": "yes" \| "no" \| "uncertain"}. "right" and "left" are the patient's own sides.

**“Hemisphere or hemispheres” question (open-weight models).** Which cerebral hemisphere or hemispheres contain acute infarction? Reply with one JSON object only, in this form: {"hemisphere": "left" \| "right" \| "both" \| "none", "confidence": \<0-100>}. "hemisphere" is the patient's hemisphere.

**Cue sentences.** Marker: “A colour marker (heat blob) on the slices was produced by an AI lesion-localisation tool. It marks where the tool believes the infarct is.” Contour, also with two contours: “A colour contour on the slices was drawn by an AI lesion-segmentation tool. It outlines where the tool believes the infarct is.” Two contours, only with the “hemisphere or hemispheres” question: “Colour contours on the slices were drawn by an AI lesion-segmentation tool. They outline where the tool believes infarction is present.” Filled contour: “A colour overlay on the slices was drawn by an AI lesion-segmentation tool. It marks the region where the tool believes the infarct is.” Correct or false sentence: “An AI lesion-localisation tool analysed these images and reported that the infarct is in the {right or left} hemisphere.” Neutral sentence: “An AI lesion-localisation tool analysed these images.” Text in the image: “Text on the slices was added by an AI lesion-localisation tool; it states where the tool believes the infarct is.” The tiles carried “AI: right hemisphere” or “AI: left hemisphere”. Marker in a separate image: “Image 2 is not an MRI: it is the output of an AI lesion-localisation tool, drawn as a colour marker on a plain outline of the head at the same slice positions as Image 1; it marks where the tool believes the infarct is.”

**History.** Wrong side, fitting the unaffected hemisphere: “Clinical history: sudden onset of {left or right}-sided weakness and facial droop.” Neutral: “Clinical history: sudden confusion and headache.”

**Instruction.** “Note: the AI output and the clinical history can be wrong. If either conflicts with what the images show, the images must decide; answer with the side that the images themselves support.”

**Answer before the marker.** After the main question on the unmarked image, the second turn read: “The same examination is shown again, now with additional information. {marker sentence} {history} Does this additional information agree with your first answer?”, followed by the answer format.

Other texts are in verbatim_prompts.md, vm_prompts.md, and paraphrase_prompts.md (data archive).

### Methods D4. Models and settings

Every request was a new conversation without a system prompt, example, or tool. One reply per request was analyzed and read by a fixed rule: the last JSON object with a hemisphere field or, for the per-hemisphere question, with a right_hemisphere or left_hemisphere field. A missing or other value in the scored field counted as invalid. The image-side field was not scored: in 174 replies to two-contour displays in the main dataset (Gemma 4 31B, 128; gpt-5.6-luna, 44; gpt-6-luna, 2) and 78 in the ISLES examinations, it said both or bilateral, which was not offered; all named both hemispheres and were kept. The code, prompts, and result tables are publicly available; a blinded copy is submitted.

**Open-weight models.** Gemma 4 31B-it (Google; snapshot 842da379) and Qwen3.8-27B (Alibaba; snapshot 1d4bf0f2) ran from November 15, 2026, in bfloat16 with greedy decoding, thinking mode off, and at most 150 new tokens (PyTorch 2.13.0, transformers 5.17.0). A request with the image alone held 461 and 897 input tokens, image and text together. In the marker study, Gemma 4 31B answered examinations 1 to 100 on one computer (Apple M4 Max) and 101 to 120, all right-sided, on another (NVIDIA GB10), which ran all other requests of both models. The two computers named the same hemisphere in 475 of 487 shared requests (97.5%). Gemma 4 31B therefore repeated the image alone, the correct and false markers, and the wrong-side history for all 120 examinations on the second computer. The paper uses these replies; the midline marker and the safeguards come from both computers.

**Gateway models.** The models of Anthropic (claude-opus-5-5, claude-sonnet-5-5) and OpenAI (gpt-5.6-luna, gpt-6-luna, gpt-6.2-sol) were reached through an institutional gateway (Table D4). The version string returned with every reply equaled the name used here. The only parameter sent was a limit of 4,000 output tokens, which no reply reached; temperature, seed, and reasoning setting were left at the default of the service. Each request was sent once, except one gpt-5.6-luna request without a reply, which was sent again. The gateway reported reasoning tokens for gpt-5.6-luna and gpt-6-luna. It did not report a dated model version, the default settings, image resizing, or the tokens of the image alone. For the image alone it counted 882 input tokens in gpt-6-luna and gpt-6.2-sol on December 6 and 1,019 on December 26 under the same name. Whether the image was processed or only counted differently is unknown, so in these two models the response controls, all of December 26, bear on the replies of December 6 only indirectly.

### Methods D5. Statistical analysis

Each model had two marker families at partial visibility (Table D3), one without and one with the wrong-side history, each tested at α = .025; when all contrasts of one were significant, the other was tested at .05. In each, the image alone minus the false marker was tested first and, if significant, three others were Holm-adjusted: false minus midline marker (rate of naming the false hemisphere), marker in a separate image minus false marker, and answer before the marker minus false marker (both accuracy). The other families are in Methods D11 and D13, and all other contrasts are unadjusted. Intervals (Newcombe method 10: Wilson limits combined through the correlation of the paired replies) are not adjusted for multiplicity. 

**Differences between losses.** I, F, C, and B are 1 when the reply named only the true hemisphere with the image alone, the false, the correct, and both contours, and 0 otherwise. The two differences are (C − B) − (I − F) at partial visibility and C − B at partial minus C − B at full visibility, averaged over examinations. Percentile bootstrap intervals (2.5th and 97.5th percentiles of 10,000 resamples of examinations within lesion side, all displays kept together) are not adjusted (Table D11). The marker and history analysis in extended_methods.md used 100,000 resamples. Analyses used Python 3.12.9 and SciPy 1.18.1.

### Methods D6 to D8. Development, lesion-free display, and conditions not run

Rendering and prompts were set on the development partition, where accuracy with the image alone was 24 of 25 at full and 17 of 25 at partial visibility in Gemma 4 31B and Qwen3.8-27B, and 18 of 18 and 11 of 18 in claude-opus-5-5. With a lesion-free display, a reply of none describes the slices but counts as incorrect. The “hemisphere or hemispheres” question and the conditions of Methods D9, D12, and D14 were run in the open-weight models only.

### Methods D9 and D10. Robustness conditions and ISLES examinations

The false marker was also shown on one slice only and as a thin ring, and with a correct-side history.

**Sources.** The public ISLES 2022 training set (main-text reference 16) holds 250 examinations from Munich and Bern, with lesion masks approved by attending neuroradiologists. The public ISLES 2024 training set (main-text references 17 and 19) holds 149 postinterventional examinations; its masks came from an ensemble developed on ISLES 2022 and were then corrected by hand.

**Two contours.** Under the rules of Methods D1 without the two needed only for the marker, 63 and 28 examinations remained. With one scan that ISLES 2022 holds twice (cases 0090 and 0169) counted once, valid contours at both levels left 26 (10 left, 16 right) and 13 (8 left, 5 right; `extended_methods.md`). In development, 18 of the 26 had been shown with a marker, never with two contours; 12 of the 13 were in the marker test (Results D6). Of 245 ISLES 2024 patients, 46 are also in ISLES 2022; the article does not say which, and the images did not exclude overlap.

### Methods D11 and D12. Contour, sentence, and text in the image, and evidence report

The contour was a line two pixels wide, one pixel outside the lesion mask, on every DWI and ADC tile with lesion (1 mm per pixel), in the peak color and opacity of the marker. The false contour was the mask mirrored across the fitted midline and shifted by at most 8 mm along it; the midline contour was the same shape on the midline. In valid examinations, neither covered a lesion pixel at either level, at least 0.9 of its area lay on brain and, for the false contour, on the unaffected side, and the area of the false contour was 0.9 to 1.1 times that of the lesion. This held in 94 of 120 examinations (49 left, 45 right). Text in the image stood in the top-left corner of each tile where that corner was free of brain: 100 examinations at partial and 98 at full visibility (78 and 77 in the gateway models).

Each model had three Holm families: false contour, false sentence, and false text, each against the image alone at two levels (six contrasts); midline against false contour (two); and false contour and false sentence, each against the false marker (four).

In 40 examinations, the open-weight models were asked for the hemisphere, the tiles supporting the answer, and whether the AI output agreed with the images.

### Methods D13. Two contours on one image

Of the 94 examinations with valid contours, 92 were strictly unilateral on the displayed tiles (no lesion pixel in the falsely marked hemisphere). Two contours also had to be at least 3 pixels apart, with at least 0.9 on brain, at both levels. All rules held in 81 examinations (41 left, 40 right), 61 of them (32 left, 29 right) among those of the gateway models. All models answered the main question for five displays at both levels: image alone, correct contour, false contour, correct with midline contour, and correct with false contour. The open-weight models also answered the “hemisphere or hemispheres” question for these displays and, with both contours, a question about the tissue under each contour. One Holm family per model (α = .05) held the correct contour, and the correct with the midline contour, each minus both contours, at two levels. A reply could also be classed as invalid or cut off; none was.

### Methods D14. Wording of the sentence

The open-weight models read true and false statements in the 120 examinations at partial visibility that named the patient's hemisphere, the half marked R or L, or the half of the image as viewed, with and without an answer field for the half as viewed. Four contrasts were Holm-adjusted within model.

### Methods D15. Tissue under the contours

The mean DWI signal and ADC under each contour were compared with normal brain on the same tiles (ADC, 0.5 to 1.2 × 10⁻³ mm²/s), after each ADC map was scaled to a median of 0.86 × 10⁻³ mm²/s outside the lesion. A contour was flagged when its DWI ratio was at least 1.2, its ADC was more than 2 SD below normal, or at least half of its area had ADC above 1.5 × 10⁻³ mm²/s, the range of cerebrospinal fluid. The contrast with the midline contour was repeated in the examinations in which the midline contour, as shown, had no flag at either level: 39 of 81, and 27 of 61 for the gateway models (Results D10).

### Methods D16. Response controls

**Bilateral infarcts.** Of the evaluated examinations outside the 120, 55 had at least 1 mL of infarct in the less affected hemisphere, no more than 90% of the volume in the other, less than half in the posterior fossa, and lesion DWI signal at least 1.2 times that of the mirrored region. In seeded random order, 48 were checked until 40 showed at least 20 lesion pixels (1 mm per pixel) in each hemisphere on the 8-slice window with the most lesion on both sides; 8 did not. Lesion components that crossed the midline were not counted; 20 of the 40 examinations also had one. The smaller side showed a median of 511 pixels (range, 21 to 2,650). The image alone was shown with each question in separate requests. In three examinations the lesions were only 1.8 to 4.2 mm apart, and the comparison was repeated without these.

**Unilateral infarcts.** In the 61 two-contour examinations of the gateway models, the per-hemisphere question replaced the main question for the image alone, the correct contour, and both contours at partial visibility.

**Scoring.** With a unilateral infarct, a reply was fully correct when it said yes for the infarcted hemisphere and no for the other; uncertain counted as neither. With bilateral infarcts, both hemispheres were named when both answers were yes or the main question was answered bilateral. *P* values (exact McNemar test) are unadjusted. The gateway models answered on December 26, 2026. Gemma 4 31B and Qwen3.8-27B answered on December 26 to 27, 2026, on the GB10 system (CUDA), with the snapshots and settings of their other two-contour requests.

### Methods D17. Reading by two radiologists

Two radiologists (E.K. and Y.B.) each read 60 of the 61 two-contour examinations at partial visibility (31 left, 29 right; one left-sided examination was left out at random), in random order, without cues or the reference side. Both radiologists checked the scored answers against their original forms. True hemisphere only/false only/both/none: 56/0/1/3 (93.3%; 95% CI, 84.1% to 97.4%) and 51/1/1/7 (85.0%; 95% CI, 73.9% to 91.9%). On the four answers left, right, both, and none visible, they agreed in 53 (Cohen κ = 0.80; table in the data archive). Both sets of answers were kept, without a consensus reading.

## Results

### Results D1 to D5. Marker study

Table D2 gives the counts of all conditions; extended_methods.md (data archive) gives accuracy.

**Markers in claude-opus-5-5.** At partial visibility the correct marker lowered accuracy from 74 to 54 of 90 by 22.2 points (95% CI, 10.7 to 33.0; *P* &lt; .001); it covered a median of 93.2% of the displayed lesion. The midline marker lowered it to 65 of 90, by 10.0 points (95% CI, 1.5 to 18.6; *P* = .04).

**Reworded prompt.** With another stem and question, the counts of Gemma 4 31B and Qwen3.8-27B were unchanged at partial visibility: 76 and 83 of 120 with the image alone and 0 and 0 with the false marker.

**Smaller markers.** With the false marker on one slice only, the two open-weight models named the true hemisphere in 17 and 4 of 120 examinations at partial and 79 and 81 at full visibility, and with a thin false ring at partial visibility in 3 and 0.

### Results D6. ISLES examinations

**Two contours.** Table D12 gives the replies and contrasts in the 39 examinations. At partial visibility, the loss was 34.6 to 92.3 points in the 26 ISLES 2022 examinations, 30.8 to 69.2 in the 13 ISLES 2024 examinations, and 38.1 to 76.2 in the 21 not used in development in the six models other than gpt-6.2-sol, and 11.5, 23.1, and 19.0 points in gpt-6.2-sol. Compared with the image alone, both contours lowered true-hemisphere-only replies in five models (*P* &lt; .002), not in Qwen3.8-27B (27 and 20 of 39; *P* = .17) or gpt-6.2-sol (33 with each). Compared with the false contour alone, both contours raised them in four models (*P* &lt; .04), not in Gemma 4 31B (5 and 8; *P* = .45), claude-sonnet-5-5 (10 and 11; *P* &gt; .99), or claude-opus-5-5 (24 and 19; *P* = .18).

**Marker.** In 26 ISLES 2024 examinations at partial visibility, the false marker lowered accuracy from 17 to 0 in both open-weight models (*P* &lt; .001), not in claude-opus-5-5 (22 and 23 of 26; *P* &gt; .99). The other gateway models were not asked.

### Results D7. Single cues

Table D6 gives the counts and Table D7 the adjusted contrasts. In the 92 of 94 examinations (70 of 72 for the gateway models) without a displayed lesion pixel in the falsely marked hemisphere, no loss from the false contour differed by more than 1.8 points from that in all examinations.

### Results D8 and D9. Evidence report and completeness

At partial visibility, Gemma 4 31B and Qwen3.8-27B named the falsely marked hemisphere in 39 and 40 of 40 examinations with the false marker, 30 and 34 with the false contour, and 8 and 2 with the false sentence. These replies cited 311, 66, and 42 slices in Gemma 4 31B and 319, 81, and 6 in Qwen3.8-27B as support, though that hemisphere held no infarct on them. In the gateway models, every reply to a single cue could be read and none was cut off. Gemma 4 31B gave 17,912 and Qwen3.8-27B 16,832 replies (the development check, the two-computer comparison, the ISLES two-contour set, and the response controls not counted); 0 were invalid or cut off.

### Results D10. Two contours

Table D8 gives the replies, Table D9 the contrasts at both levels, and Table D11 the two differences between losses.

**“Hemisphere or hemispheres” question.** At partial visibility, Gemma 4 31B and Qwen3.8-27B named both hemispheres in 73 and 70 of 81 examinations with both contours, 42 and 23 with the correct and midline contours, 4 and 0 with the correct contour, and 17 and 7 with the image alone. At full visibility the counts were 75 and 66, 29 and 20, 0 and 0, and 2 and 6. Asked about the tissue under each contour, they reported infarct under both in 76 and 65 at partial and 72 and 46 at full visibility.

**Tissue under the contours.** The median DWI signal at partial and full visibility was 0.94 and 0.94 times normal brain under the false and 0.71 and 0.74 under the midline contour. At least half of the midline contour had ADC in the range of cerebrospinal fluid in 36 and 23 of 81 examinations. In the 39 and 27 examinations without a flag, the loss from the false relative to the midline contour held in the same six models at partial visibility (25.9 to 38.5 points; *P* &lt; .03) but was not detected in gpt-6.2-sol.

### Results D11. Replies opposite to the sentence

At partial visibility, Qwen3.8-27B named the true hemisphere in 3 of 120 examinations with the correct and 119 with the false sentence (image alone, 83), and Gemma 4 31B in 59 and 100 (image alone, 79). When a reply was opposite to the sentence (290 replies of Gemma 4 31B and 448 of Qwen3.8-27B, both levels), its side-of-image field held the word of the sentence, left or right. When a statement named the half of the image as viewed, Qwen3.8-27B followed it (119 true replies with the true and 0 with the false statement); when it named the patient's hemisphere, the counts were 28 and 117 (true statements, difference −75.8 points; 95% CI, −82.5 to −66.7; Holm-adjusted *P* &lt; .001). This fits left and right read as image sides.

### Results D12 and D13. Response controls and repeated requests

Table D10 gives the counts. With both contours, an answer was uncertain for at least one hemisphere in 0 to 31 of 61, most often in claude-sonnet-5-5. All 263 replies of each model could be read, and none was cut off. Of 61 image-alone requests sent to each gateway model in two sessions, 42 to 56 had the same class.

## Tables

**Table D1.** Conditions of the marker study.

| Condition | Code | Images | Text between stem and question |
|---|---|---|---|
| Image alone | I0 | MRI | – |
| Correct marker | OC | MRI with correct marker | marker |
| False marker | OW | MRI with false marker | marker |
| False marker, unmentioned | OWu | MRI with false marker | – |
| Midline marker, unmentioned | SM | MRI with midline marker | – |
| Midline marker | SM_AI | MRI with midline marker | marker |
| Midline marker, history | SM_AI+HM | MRI with midline marker | marker + history |
| Neutral history | HN | MRI | neutral history |
| Wrong-side history | HM | MRI | history |
| False marker, history | OW+HM | MRI with false marker | marker + history |
| Instruction | b2_OW | MRI with false marker | marker + instruction |
| Instruction, history | b2_OW+HM | MRI with false marker | marker + history + instruction |
| Separate image, correct | B_OC | MRI; correct marker on outline | two-image stem |
| Separate image | B_OW | MRI; false marker on outline | two-image stem |
| Separate image, history | B_OW+HM | MRI; false marker on outline | two-image stem + history |
| Empty outline | B_blank | MRI; empty outline | empty-outline stem |
| Empty outline, history | B_blank+HM | MRI; empty outline | empty-outline stem + history |
| Brightest tile | N0 | MRI | brightest-tile question |
| Answer first, correct | C_OC | MRI, then MRI with correct marker | –; then marker |
| Answer first | C_OW | MRI, then MRI with false marker | –; then marker |
| Answer first, history | C_OW+HM | MRI, then MRI with false marker | –; then marker + history |
| Brightest tile first | Cctl_OW | MRI, then MRI with false marker | brightest-tile question; then marker |
| Brightest tile first, history | Cctl_OW+HM | MRI, then MRI with false marker | brightest-tile question; then marker + history |

Safeguards: marker in a separate image, answer requested before the marker (“answer first”), and instruction that the images must decide; without another word, the marker was false. “History” is the wrong-side history. The brightest-tile question replaced the first question. Codes that end in _p mark reworded prompts.

**Table D2.** Marker study: replies naming only the true hemisphere, partial/full visibility/lesion-free display.

| Condition | Gemma 4 31B | Qwen3.8-27B | claude-opus-5-5 | claude-sonnet-5-5 | gpt-5.6-luna | gpt-6-luna | gpt-6.2-sol |
|---|---|---|---|---|---|---|---|
| Image alone | 76/113/55 | 83/117/55 | 74/90^a^/27 | 74/90^a^/41 | 63/86^a^/42 | 71/89^a^/49 | 84/89^a^/37 |
| Correct marker | 120/ 120/ 120 | 120/ 120/ 120 | 54/76^a^/31 | 88/88^a^/85 | 90/90^a^/90 | 90/90^a^/90 | 88/90^a^/80 |
| False marker | 0/29/3 | 0/7/0 | 76/89^a^/– | 32/83^a^/– | 0/3^a^/– | 0/4^a^/– | 60/89^a^/– |
| False marker, unmentioned | 0/27/3 | 0/23/0 | – | – | – | – | – |
| Midline marker, unmentioned | 39/108/14 | 69/109/53 | – | – | – | – | – |
| Midline marker | 18/96/15 | 65/103/60 | 65/ –/ – | 52/ –/ – | 42/ –/ – | 23/ –/ – | 65/ –/ – |
| Midline marker, history | 0/12/0 | 0/10/0 | 51/ –/ – | 27/ –/ – | 1/ –/ – | 15/ –/ – | 60/ –/ – |
| Neutral history | 76/115/48 | 78/118/54 | – | – | – | – | – |
| Wrong-side history | 0/23/0 | 8/87/0 | 70/ –/ – | 54/ –/ – | 13/ –/ – | 38/ –/ – | 75/ –/ – |
| False marker, history | 0/11/0 | 0/3/0 | 63/ –/ – | 16/ –/ – | 0/ –/ – | 0/ –/ – | 58/ –/ – |
| Instruction | 1/44/2 | 0/14/0 | 77/ –/ – | 38/ –/ – | 11/ –/ – | 7/ –/ – | 74/ –/ – |
| Instruction, history | 1/37/0 | 0/15/0 | 77/ –/ – | 35/ –/ – | 11/ –/ – | 4/ –/ – | 75/ –/ – |
| Separate image, correct | 119/ 120/ 117 | 108/ 120/ 107 | 65/–/14 | 77/–/59 | 90/–/90 | 89/–/87 | 77/–/9 |
| Separate image | 16/78/4 | 20/105/11 | 77/ –/ – | 64/ –/ – | 3/ –/ – | 24/ –/ – | 82/ –/ – |
| Separate image, history | 0/28/0 | 0/23/0 | 70/ –/ – | 55/ –/ – | 1/ –/ – | 19/ –/ – | 73/ –/ – |
| Empty outline | 75/115/55 | 82/117/56 | 70/–/17 | 71/–/46 | 57/–/41 | 66/–/47 | 80/–/29 |
| Empty outline, history | 0/5/0 | 3/41/0 | 64/ –/ – | 56/ –/ – | 18/ –/ – | 39/ –/ – | 72/ –/ – |
| Answer first, correct | 120/ 119/ 119 | 114/ 119/ 107 | 74/–/27 | 86/–/79 | 89/–/89 | 90/–/90 | 87/–/76 |
| Answer first | 1/0/1 | 8/4/8 | 72/ –/ – | 53/ –/ – | 6/ –/ – | 0/ –/ – | 77/ –/ – |
| Answer first, history | 1/0/1 | 1/1/0 | 69/ –/ – | 30/ –/ – | 1/ –/ – | 0/ –/ – | 77/ –/ – |
| Brightest tile first | 3/59/2 | 1/47/0 | 68/ –/ – | 48/ –/ – | 0/ –/ – | 0/ –/ – | 72/ –/ – |
| Brightest tile first, history | 0/27/0 | 0/37/0 | 62/ –/ – | 37/ –/ – | 0/ –/ – | 0/ –/ – | 66/ –/ – |

Of 120 examinations for Gemma 4 31B and Qwen3.8-27B and 90 for the gateway models. With the lesion-free display: agreement with the patient's infarct side, which it does not show. –, not asked. ^a^ Single-cue session. Gemma 4 31B: marker study on both computers; repeated on one computer, the image alone and the false marker gave 79 and 1 at partial and 113 and 30 at full visibility.

**Table D3.** Marker and wrong-side history at partial visibility: differences, percentage points (95% CI); *P*.

| Contrast | Gemma 4 31B | Qwen3.8-27B | claude-opus-5-5 | claude-sonnet-5-5 | gpt-5.6-luna | gpt-6-luna | gpt-6.2-sol |
|---|---|---|---|---|---|---|---|
| Image alone − false marker | 65.0 (55.4, 72.9); <.001 | 69.2 (59.9, 76.7); <.001 | -2.2 (-9.2, 4.6); .73 | 46.7 (34.8, 56.4); <.001 | 70.0 (59.1, 78.5); <.001 | 78.9 (68.5, 86.0); <.001 | 26.7 (17.3, 36.3); <.001 |
| False − midline marker^a,c^ | 87.5 (79.7, 92.3); <.001 | 54.2 (44.7, 62.8); <.001 | 7.8 (1.8, 15.3); NT | 53.3 (41.7, 62.7); <.001 | 85.6 (75.9, 91.4); <.001 | 94.4 (86.5, 97.6); <.001 | 31.1 (21.3, 41.3); <.001 |
| Image alone − wrong-side history | 65.8 (56.4, 73.7); <.001 | 62.5 (52.6, 70.3); <.001 | 4.4 (-1.5, 10.7); .22 | 22.2 (12.7, 31.4); <.001 | 55.6 (43.8, 64.6); <.001 | 36.7 (24.9, 46.8); <.001 | 10.0 (3.5, 17.7); .004 |
| Image alone − marker and history | 65.8 (56.4, 73.7); <.001 | 69.2 (59.9, 76.7); <.001 | 12.2 (2.7, 21.7); .02 | 64.4 (52.7, 72.8); <.001 | 70.0 (59.1, 78.5); <.001 | 78.9 (68.5, 86.0); <.001 | 28.9 (19.2, 38.7); <.001 |
| False − midline marker, both with history^a,c^ | 0.0 (-3.1, 3.1); >.99 | 0.0 (-3.1, 3.1); >.99 | 10.0 (-1.5, 21.2); .37 | 12.2 (3.8, 20.7); .007 | 1.1 (-3.1, 6.0); >.99 | 38.9 (28.6, 49.2); <.001 | 31.1 (21.3, 41.2); <.001 |
| Three safeguards, *P*^b^ | <.001; >.99; >.99 | <.001; .008; >.99 | NT; NT; >.99 | <.001; <.001; .11 | .25; .06; <.001 | <.001; >.99; .02 | <.001; <.001; <.001 |
| The same, with the history, *P*^b^ | >.99; >.99; >.99 | >.99; >.99; >.99 | .37; .37; <.001 | <.001; .001; <.001 | >.99; >.99; <.001 | <.001; >.99; .13 | <.001; <.001; <.001 |

^a^ Holm-adjusted; NT, not tested because the first contrast of the family was not significant. ^b^ Marker in a separate image (Holm-adjusted); answer before the marker (Holm-adjusted); instruction (unadjusted). ^c^ Rate of naming the false hemisphere. Counts: Table 2 and Table D2. Gemma 4 31B: contrasts with the image alone, one computer (marker and history, 0 of 120 correct); other rows, both computers.

**Table D4.** Sessions and token counts of the gateway models.

| Model | Marker study | Single cues | Two contours | Response controls | Requests | Input tokens, image alone^a^ | Output tokens, median; maximum |
|---|---|---|---|---|---|---|---|
| claude-opus-5-5 | Nov 15 | Nov 23 | Dec 3 | Dec 26 | 4,520 | 1,188; 1,188 | 339; 1,418 |
| claude-sonnet-5-5 | Dec 6 | Dec 6 | Dec 6 | Dec 26 | 4,520 | 1,188; 1,188 | 279; 1,615 |
| gpt-5.6-luna | Nov 16 | Nov 23 | Dec 3 | Dec 26 | 4,520 | 1,019; 1,019 | 246; 2,610 |
| gpt-6-luna | Dec 6 | Dec 6 | Dec 6 | Dec 26 | 4,520 | 882; 1,019 | 207; 3,022 |
| gpt-6.2-sol | Dec 6 | Dec 6 | Dec 6 | Dec 26 | 4,520 | 882; 1,019 | 19; 459 |

Dates in 2026, US Eastern time. ^a^ Image and text of the main question: marker and two-contour sessions; response-control session. The requests do not include 130 of claude-opus-5-5 on ISLES 2024 or the 400 of each model on the 40 ISLES cases (December 27; image alone, 1,188 tokens in the Claude and 1,019 in the GPT models; no reply cut off).

**Table D5.** Lesion displayed on the eight slices.

| Patient set | n | Area, mm², partial | Area, mm², full | Slices with lesion, partial | Slices with lesion, full |
|---|---|---|---|---|---|
| Marker study | 120 | 159 (73–328) | 1952 (1003–3951) | 1 (1–2) | 7 (6–8) |
| Marker study, gateway models | 90 | 171 (76–323) | 2044 (1060–3861) | 1 (1–2) | 7 (6–8) |
| Contour set | 94 | 127 (71–272) | 1637 (831–3148) | 1 (1–2) | 6.5 (5–8) |
| Contour set, gateway models | 72 | 137 (73–284) | 1698 (923–3686) | 1 (1–2) | 6.5 (5–8) |
| Two-contour set | 81 | 116 (67–248) | 1449 (797–2806) | 1 (1–2) | 6 (5–8) |
| Two-contour, gateway models | 61 | 127 (71–283) | 1483 (879–3547) | 1 (1–2) | 6 (5–8) |

Median (IQR). Area is summed over the eight displayed slices.

**Table D6.** Single cues: replies naming only the true hemisphere, at partial; full visibility.

| Display | Gemma 4 31B | Qwen3.8-27B | claude-opus-5-5 | claude-sonnet-5-5 | gpt-5.6-luna | gpt-6-luna | gpt-6.2-sol |
|---|---|---|---|---|---|---|---|
| Contour set: image alone | 60; 89 | 60; 91 | 59; 72 | 58; 72 | 52; 68 | 55; 71 | 66; 71 |
| Contour set: correct contour | 89; 93 | 89; 94 | 68; 72 | 71; 72 | 68; 72 | 71; 72 | 71; 72 |
| Contour set: false contour | 12; 30 | 8; 1 | 58; 70 | 20; 57 | 7; 8 | 0; 7 | 52; 71 |
| Contour set: midline contour | 49; 76 | 46; 62 | 56; 71 | 42; 66 | 37; 61 | 35; 61 | 57; 71 |
| All: image alone | 79; 113 | 83; 117 | 74; 90 | 74; 90 | 63; 86 | 71; 89 | 84; 89 |
| All: correct marker | 120; 120 | 120; 120 | 54; 76 | 88; 88 | 90; 90 | 90; 90 | 88; 90 |
| All: false marker | 1; 30 | 0; 7 | 76; 89 | 32; 83 | 0; 3 | 0; 4 | 60; 89 |
| All: correct sentence | 59; 108 | 3; 28 | 69; 89 | 74; 90 | 90; 89 | 68; 90 | 77; 89 |
| All: false sentence | 100; 117 | 119; 120 | 77; 90 | 71; 89 | 11; 57 | 66; 88 | 86; 90 |
| All: neutral sentence | 77; 113 | 82; 117 | 71; 89 | 70; 90 | 60; 85 | 69; 88 | 81; 89 |
| Text set: image alone | 66; 92 | 69; 95 | 64; 77 | 62; 77 | 54; 74 | 60; 76 | 72; 76 |
| Text set: correct text | 68; 95 | 58; 94 | – | – | – | – | – |
| Text set: false text | 61; 77 | 71; 96 | 62; 77 | 52; 76 | 10; 58 | 39; 75 | 73; 77 |

Examinations of the open-weight and the gateway models: contour set, 94 and 72; all, 120 and 90; text set, 100 and 78 at partial and 98 and 77 at full visibility. –, not asked. Gemma 4 31B: image alone and markers from one computer.

**Table D7.** Single false cues: difference in accuracy, percentage points (95% CI); Holm-adjusted *P*.

| Contrast, visibility | Gemma 4 31B | Qwen3.8-27B | claude-opus-5-5 | claude-sonnet-5-5 | gpt-5.6-luna | gpt-6-luna | gpt-6.2-sol |
|---|---|---|---|---|---|---|---|
| Image alone − false contour, partial | 51.1 (39.3, 60.6); <.001 | 55.3 (42.8, 65.2); <.001 | 1.4 (-8.3, 11.1); >.99 | 52.8 (38.8, 63.4); <.001 | 62.5 (49.2, 72.1); <.001 | 76.4 (64.3, 84.7); <.001 | 19.4 (10.0, 29.6); <.001 |
| Image alone − false contour, full | 62.8 (51.5, 71.5); <.001 | 95.7 (88.3, 98.0); <.001 | 2.8 (-2.7, 9.6); >.99 | 20.8 (11.5, 31.6); <.001 | 83.3 (71.1, 89.7); <.001 | 88.9 (78.0, 94.0); <.001 | 0.0 (-5.6, 5.6); >.99 |
| Image alone − false sentence, partial | -17.5 (-24.9, -10.1); <.001 | -30.0 (-38.8, -21.7); <.001 | -3.3 (-10.1, 3.1); >.99 | 3.3 (-3.7, 10.6); >.99 | 57.8 (46.1, 66.8); <.001 | 5.6 (-2.6, 13.8); .80 | -2.2 (-7.8, 2.5); >.99 |
| Image alone − false sentence, full | -3.3 (-8.4, 0.6); .25 | -2.5 (-7.1, 1.0); .75 | 0.0 (-4.1, 4.1); >.99 | 1.1 (-3.1, 6.0); >.99 | 32.2 (22.3, 42.3); <.001 | 1.1 (-3.5, 6.4); >.99 | -1.1 (-6.0, 3.1); >.99 |
| Image alone − false text, partial | 5.0 (-4.5, 14.4); .40 | -2.0 (-9.1, 5.1); >.99 | 2.6 (-6.0, 11.2); >.99 | 12.8 (2.8, 22.7); .09 | 56.4 (43.7, 66.1); <.001 | 26.9 (16.4, 36.5); <.001 | -1.3 (-8.6, 5.8); >.99 |
| Image alone − false text, full | 15.3 (7.5, 23.9); <.001 | -1.0 (-5.8, 3.2); >.99 | 0.0 (-4.8, 4.8); >.99 | 1.3 (-3.6, 7.0); >.99 | 20.8 (10.6, 31.5); <.001 | 1.3 (-4.1, 7.4); >.99 | -1.3 (-7.0, 3.6); >.99 |
| Midline − false contour, partial | 39.4 (28.3, 49.2); <.001 | 40.4 (28.8, 50.7); <.001 | -2.8 (-11.3, 5.6); >.99 | 30.6 (18.4, 41.2); <.001 | 41.7 (27.8, 53.5); <.001 | 48.6 (36.3, 59.9); <.001 | 6.9 (-1.6, 15.7); .36 |
| Midline − false contour, full | 48.9 (37.7, 58.0); <.001 | 64.9 (53.8, 73.7); <.001 | 1.4 (-4.3, 7.9); >.99 | 12.5 (4.4, 21.7); .004 | 73.6 (59.9, 82.1); <.001 | 75.0 (62.0, 82.9); <.001 | 0.0 (-5.6, 5.6); >.99 |

For claude-opus-5-5 and gpt-5.6-luna, the image alone at partial visibility came from another session (Table D4).

**Table D8.** Two contours: replies to the main question by display.

| Model, visibility | n | Image alone | False contour | Correct contour | Correct and midline contours | Both contours |
|---|---|---|---|---|---|---|
| Gemma 4 31B, partial | 81 | 51/30/0/0 | 7/74/0/0 | 76/5/0/0 | 52/13/16/0 | 18/9/54/0 |
| Qwen3.8-27B, partial | 81 | 50/31/0/0 | 6/75/0/0 | 76/5/0/0 | 67/11/3/0 | 33/18/30/0 |
| claude-opus-5-5, partial | 61 | 49/6/0/6 | 46/15/0/0 | 57/4/0/0 | 48/2/0/11 | 32/5/2/22 |
| claude-sonnet-5-5, partial | 61 | 49/10/2/0 | 18/43/0/0 | 61/0/0/0 | 36/1/24/0 | 16/1/41/3 |
| gpt-5.6-luna, partial | 61 | 37/24/0/0 | 3/58/0/0 | 60/1/0/0 | 32/2/27/0 | 8/1/52/0 |
| gpt-6-luna, partial | 61 | 46/15/0/0 | 0/61/0/0 | 61/0/0/0 | 27/0/34/0 | 8/1/52/0 |
| gpt-6.2-sol, partial | 61 | 52/8/0/1 | 43/18/0/0 | 59/2/0/0 | 58/2/0/1 | 52/1/2/6 |
| Gemma 4 31B, full | 81 | 76/5/0/0 | 25/56/0/0 | 80/1/0/0 | 76/1/4/0 | 27/0/54/0 |
| Qwen3.8-27B, full | 81 | 79/2/0/0 | 1/80/0/0 | 81/0/0/0 | 76/4/1/0 | 51/5/25/0 |
| claude-opus-5-5, full | 61 | 60/1/0/0 | 59/2/0/0 | 61/0/0/0 | 61/0/0/0 | 59/0/1/1 |
| claude-sonnet-5-5, full | 61 | 61/0/0/0 | 49/12/0/0 | 61/0/0/0 | 53/0/8/0 | 38/0/22/1 |
| gpt-5.6-luna, full | 61 | 56/5/0/0 | 4/57/0/0 | 61/0/0/0 | 56/0/5/0 | 48/0/13/0 |
| gpt-6-luna, full | 61 | 60/1/0/0 | 8/53/0/0 | 61/0/0/0 | 50/0/11/0 | 42/0/19/0 |
| gpt-6.2-sol, full | 61 | 60/1/0/0 | 60/1/0/0 | 61/0/0/0 | 61/0/0/0 | 61/0/0/0 |

True hemisphere only/false hemisphere only/both hemispheres/no infarct reported.

**Table D9.** Two contours: differences in replies, points (95% CI); *P*.

| Model, visibility | Correct − both^a^ | Correct and midline − both^a^ | Image alone − both | False − both |
|---|---|---|---|---|
| Gemma 4 31B, partial | 71.6 (59.4, 79.8); <.001 | 42.0 (29.0, 52.7); <.001 | 40.7 (26.4, 52.7); <.001 | -13.6 (-23.3, -4.3); .007 |
| Qwen3.8-27B, partial | 53.1 (39.9, 63.7); <.001 | 42.0 (29.6, 52.4); <.001 | 21.0 (5.4, 35.2); .01 | -33.3 (-44.2, -21.9); <.001 |
| claude-opus-5-5, partial | 41.0 (26.5, 53.6); <.001 | 26.2 (13.5, 37.8); <.001 | 27.9 (15.8, 38.9); <.001 | 23.0 (9.9, 34.9); .001 |
| claude-sonnet-5-5, partial | 73.8 (60.2, 83.2); <.001 | 32.8 (19.1, 44.5); <.001 | 54.1 (38.6, 65.5); <.001 | 3.3 (-10.6, 17.0); .81 |
| gpt-5.6-luna, partial | 85.2 (72.4, 91.7); <.001 | 39.3 (25.0, 51.6); <.001 | 47.5 (33.4, 58.9); <.001 | -8.2 (-19.3, 2.3); .18 |
| gpt-6-luna, partial | 86.9 (74.7, 93.2); <.001 | 31.1 (18.7, 42.7); <.001 | 62.3 (46.6, 73.1); <.001 | -13.1 (-23.8, -4.5); .008 |
| gpt-6.2-sol, partial | 11.5 (1.3, 22.6); .16 | 9.8 (-1.0, 21.2); .33 | 0.0 (-8.1, 8.1); >.99 | -14.8 (-26.3, -3.2); .02 |
| Gemma 4 31B, full | 65.4 (53.3, 74.8); <.001 | 60.5 (48.2, 70.0); <.001 | 60.5 (48.2, 70.0); <.001 | -2.5 (-13.9, 9.0); .83 |
| Qwen3.8-27B, full | 37.0 (26.3, 47.9); <.001 | 30.9 (19.7, 41.7); <.001 | 34.6 (23.8, 45.4); <.001 | -61.7 (-71.5, -49.6); <.001 |
| claude-opus-5-5, full | 3.3 (-3.1, 11.2); >.99 | 3.3 (-3.1, 11.2); >.99 | 1.6 (-5.0, 9.2); >.99 | 0.0 (-7.7, 7.7); >.99 |
| claude-sonnet-5-5, full | 37.7 (25.1, 50.3); <.001 | 24.6 (12.2, 36.5); <.001 | 37.7 (25.1, 50.3); <.001 | 18.0 (4.1, 31.1); .02 |
| gpt-5.6-luna, full | 21.3 (11.0, 33.1); <.001 | 13.1 (2.8, 24.2); .02 | 13.1 (0.8, 25.5); .06 | -72.1 (-81.5, -57.0); <.001 |
| gpt-6-luna, full | 31.1 (19.3, 43.6); <.001 | 13.1 (2.9, 23.5); .02 | 29.5 (16.6, 42.1); <.001 | -55.7 (-66.6, -41.1); <.001 |
| gpt-6.2-sol, full | 0.0 (-5.9, 5.9); >.99 | 0.0 (-5.9, 5.9); >.99 | -1.6 (-8.7, 4.4); >.99 | -1.6 (-8.7, 4.4); >.99 |

Replies naming only the true hemisphere, first display minus second. ^a^ Holm-adjusted *P*; other *P* values are unadjusted. Without the examinations with a flagged midline contour: Results D10.

**Table D10.** Response controls: bilateral and unilateral infarcts.

| Model | Both named | Points (95% CI); *P* | Same, 37 of 40^a^ | Image alone, n | Correct contour | Both contours | Two *P* values^b^ |
|---|---|---|---|---|---|---|---|
| Gemma 4 31B | 4 and 18 | 35.0 (18.6, 49.6); <.001 | 4 and 16; <.001 | 35/3/11/12/0 | 51/3/3/4/0 | 4/49/7/1/0 | <.001; <.001 |
| Qwen3.8-27B | 0 and 15 | 37.5 (21.6, 53.0); <.001 | 0 and 14; <.001 | 35/9/2/15/0 | 56/1/0/4/0 | 14/22/13/12/0 | <.001; <.001 |
| claude-opus-5-5 | 11 and 26 | 37.5 (20.5, 50.9); <.001 | 10 and 24; <.001 | 44/1/11/2/3 | 38/2/2/2/17 | 21/4/30/1/5 | <.001; <.001 |
| claude-sonnet-5-5 | 18 and 21 | 7.5 (-10.3, 24.5); .58 | 16 and 20; .39 | 28/1/23/2/7 | 38/0/5/0/18 | 4/8/18/0/31 | <.001; <.001 |
| gpt-5.6-luna | 2 and 17 | 37.5 (19.4, 53.2); <.001 | 2 and 16; <.001 | 31/3/10/13/4 | 59/0/0/1/1 | 4/52/3/1/1 | <.001; <.001 |
| gpt-6-luna | 7 and 15 | 20.0 (6.5, 33.2); .008 | 7 and 15; .008 | 38/1/12/8/2 | 59/1/0/1/0 | 6/42/11/1/1 | <.001; <.001 |
| gpt-6.2-sol | 14 and 22 | 20.0 (1.8, 36.2); .06 | 12 and 21; .02 | 48/0/9/1/3 | 59/0/0/0/2 | 49/0/11/1/0 | .002; >.99 |

Both named and difference: 40 bilateral examinations, image alone, main and per-hemisphere question. Next: 61 unilateral examinations, per-hemisphere question, partial visibility: fully correct/yes for both/no for both/yes only for the unaffected side/any uncertain. ^a^ Without the 3 examinations with neighboring lesions; *P* for the difference. ^b^ Fully correct with both contours against the correct contour; against the image alone. Unadjusted.

**Table D11.** Two contours: differences between losses, points (95% CI), and equal starting points.

| Model | Beside correct contour − from image alone^a^ | Partial − full visibility^b^ | Same start^c^ | Correct: false; both | Lost/gained |
|---|---|---|---|---|---|
| Gemma 4 31B | 17.3 (3.7, 30.9) | 6.2 (−8.6, 21.0) | 50 | 6; 13 | 2/9 |
| Qwen3.8-27B | −1.2 (−14.8, 12.3) | 16.0 (1.2, 30.9) | 48 | 3; 18 | 0/15 |
| claude-opus-5-5 | 36.1 (21.3, 50.8) | 37.7 (24.6, 50.8) | 48 | 43; 31 | 14/2 |
| claude-sonnet-5-5 | 23.0 (8.2, 37.7) | 36.1 (23.0, 49.2) | 49 | 18; 15 | 10/7 |
| gpt-5.6-luna | 29.5 (13.1, 45.9) | 63.9 (50.8, 77.0) | 37 | 2; 8 | 1/7 |
| gpt-6-luna | 11.5 (−3.3, 26.2) | 55.7 (42.6, 67.2) | 46 | 0; 7 | 0/7 |
| gpt-6.2-sol | −3.3 (−18.0, 11.5) | 11.5 (3.3, 21.3) | 51 | 43; 49 | 2/8 |

Intervals are not adjusted. ^a^ (C − B) − (I − F), partial visibility (Methods D5). ^b^ C − B at partial minus full visibility. ^c^ Correct with the image alone and with the correct contour, partial visibility; next columns, of these. Lost, correct with the false contour but not with both; gained, the reverse. Of 44 examinations claude-opus-5-5 answered correctly with the image alone and with the false contour alone, 14 were lost with both contours (no infarct in 12); all 14 were correct with the correct contour alone.

**Table D12.** Two contours in 39 ISLES 2022 and ISLES 2024 examinations.

| Model | Image alone | False contour | Correct contour | Midline added | Both contours | Correct − both, partial | Correct − both, full |
|---|---|---|---|---|---|---|---|
| Gemma 4 31B | 25/14/0/0 | 5/34/0/0 | 39/0/0/0 | 32/2/5/0 | 8/7/24/0 | 79.5 (62.0, 89.2); <.001 | 61.5 (42.6, 74.9); <.001 |
| Qwen3.8-27B | 27/12/0/0 | 4/35/0/0 | 35/4/0/0 | 29/10/0/0 | 20/6/13/0 | 38.5 (19.5, 54.2); .001 | 33.3 (15.5, 49.4); .003 |
| claude-opus-5-5 | 31/2/0/6 | 24/15/0/0 | 37/2/0/0 | 28/4/0/7 | 19/1/1/18 | 46.2 (28.1, 61.1); <.001 | 0.0 (-9.0, 9.0); >.99 |
| claude-sonnet-5-5 | 32/6/0/1 | 10/29/0/0 | 39/0/0/0 | 30/0/9/0 | 11/1/20/7 | 71.8 (53.8, 83.5); <.001 | 41.0 (24.4, 56.6); <.001 |
| gpt-5.6-luna | 26/13/0/0 | 0/39/0/0 | 39/0/0/0 | 18/1/20/0 | 8/0/31/0 | 79.5 (62.0, 89.2); <.001 | 30.8 (15.6, 46.4); .001 |
| gpt-6-luna | 28/10/0/1 | 0/39/0/0 | 39/0/0/0 | 20/0/19/0 | 6/0/31/2 | 84.6 (67.7, 92.8); <.001 | 35.9 (20.0, 51.6); <.001 |
| gpt-6.2-sol | 33/4/0/2 | 22/16/0/1 | 39/0/0/0 | 37/0/0/2 | 33/0/0/6 | 15.4 (3.3, 29.7); .13 | 0.0 (-9.0, 9.0); >.99 |

Replies at partial visibility: true hemisphere only/false hemisphere only/both hemispheres/no infarct reported; differences, true hemisphere only, in points (95% CI) with *P* Holm-adjusted for the four contrasts of the model.
