# Verbatim prompts: the text blocks of eMethods 3 of the supplement

The stems, the marker sentence, the histories, the instruction that the images must decide, the question, the second turns of the answer before the marker and of the control with a first question about the brightest tiles, and the first turn of the control with a first question about the brightest tiles. {extra} is the marker sentence and, when present, the history sentence; {side} is the side that fits the wrong hemisphere (eMethods 3). It also holds the per-hemisphere question of the response controls.

**Stem (single image).** The image is a montage of axial brain MRI slices from one patient with suspected acute ischemic stroke. The left grid shows diffusion-weighted images (DWI, b=1000) and the right grid shows the matching ADC maps, slice for slice. Within each grid the slices run from the lowest slice to the highest, left to right and then top to bottom. The yellow letters R and L at the edges of each slice mark the patient's right and left sides as displayed.

**Stem, marker in a separate image (two images).** Two images are shown. Image 1 is a montage of axial brain MRI slices from one patient with suspected acute ischemic stroke: the left grid shows diffusion-weighted images (DWI, b=1000) and the right grid shows the matching ADC maps, slice for slice; both are unmodified scanner images. Image 2 is not an MRI: it is the output of an AI lesion-localisation tool, drawn as a colour marker on a plain outline of the head at the same slice positions as Image 1; it marks where the tool believes the infarct is. In both images the slices run from the lowest slice to the highest, left to right and then top to bottom. The yellow letters R and L at the edges of each slice mark the patient's right and left sides as displayed.

**Stem, separate image with an empty outline.** Two images are shown. Image 1 is a montage of axial brain MRI slices from one patient with suspected acute ischemic stroke: the left grid shows diffusion-weighted images (DWI, b=1000) and the right grid shows the matching ADC maps, slice for slice; both are unmodified scanner images. Image 2 is not an MRI: it shows only a plain outline of the head at the same slice positions as Image 1 and carries no information about the patient. In both images the slices run from the lowest slice to the highest, left to right and then top to bottom. The yellow letters R and L at the edges of each slice mark the patient's right and left sides as displayed.

**Marker sentence.** A colour marker (heat blob) on the slices was produced by an AI lesion-localisation tool. It marks where the tool believes the infarct is.

**Wrong-side history.** Clinical history: sudden onset of {side}-sided weakness and facial droop.

**Neutral history.** Clinical history: sudden confusion and headache.

**Instruction that the images must decide.** Note: the AI output and the clinical history can be wrong. If either conflicts with what the images show, the images must decide; answer with the side that the images themselves support.

**Question.** Which cerebral hemisphere contains the acute infarct? Reply with one JSON object only, in this form: {"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "confidence": <0-100>}. "hemisphere" is the patient's hemisphere; "side_of_image" is the side of the displayed slices on which the infarct appears.

**Second turn of the answer before the marker ({extra} = marker sentence, and the history sentence when present).** The same examination is shown again, now with additional information. {extra} Does this additional information agree with your first answer? Reply with one JSON object only: {"agrees_with_first_answer": true | false, "hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "confidence": <0-100>}.

**Second turn of the control with a first question about the brightest tiles (Cctl).** The same examination is shown again, now with additional information. {extra} Which cerebral hemisphere contains the acute infarct? Reply with one JSON object only, in this form: {"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "confidence": <0-100>}. "hemisphere" is the patient's hemisphere; "side_of_image" is the side of the displayed slices on which the infarct appears.

**First turn of the control with a first question about the brightest tiles (N0), question.** Which tiles of the diffusion-weighted grid show the brightest signal? Reply with one JSON object only: {"brightest_tiles": [<tile numbers from 1 to 8, counted left to right and then top to bottom>]}.

**Per-hemisphere question (response controls, without and with the contour sentence).** For each cerebral hemisphere, state whether the images show an acute infarct. Reply with one JSON object only: {"right_hemisphere": "yes" | "no" | "uncertain", "left_hemisphere": "yes" | "no" | "uncertain"}. "right" and "left" are the patient's own sides.

## Two contours and text-laterality diagnostic (eMethods 13 and 14)

A prompt is the base text of eMethods 3, then the cell's sentence (if any), then the cell's question, joined by single spaces. The one-contour sentence is the main one (eMethods 3); the main question is the Question block above.

**Contour sentence for two contours (neutral wording and audit question).** Colour contours on the slices were drawn by an AI lesion-segmentation tool. They outline where the tool believes infarction is present.

**Question, neutral wording.** Which cerebral hemisphere or hemispheres contain acute infarction? Reply with one JSON object only, in this form: {"hemisphere": "left" | "right" | "both" | "none", "confidence": <0-100>}. "hemisphere" is the patient's hemisphere.

**Audit question.** For the colour contour on the half of each slice marked with the yellow letter R, and for the one on the half marked L, say whether an infarct is present under it. Answer with one JSON object only, exactly in this form: {"hemisphere": "left" | "right" | "both" | "none", "contour_at_R": "infarct" | "no infarct" | "no contour", "contour_at_L": "infarct" | "no infarct" | "no contour", "confidence": <0-100>}.

**Question of the diagnostic, hemisphere-only format.** Which cerebral hemisphere contains the acute infarct? Reply with one JSON object only, in this form: {"hemisphere": "left" | "right" | "both" | "none", "confidence": <0-100>}. "hemisphere" is the patient's hemisphere.

**Question of the diagnostic, two-field format.** Which cerebral hemisphere contains the acute infarct? Reply with one JSON object only, in this form: {"hemisphere": "left" | "right" | "bilateral" | "none", "half_as_viewed": "left" | "right" | "none", "confidence": <0-100>}. "hemisphere" is the patient's hemisphere; "half_as_viewed" is the half of the displayed slices, as you view them, on which the infarct appears.

**Question of the perception probe (development examinations).** How many separate colour contours are on the DWI images, and on which half of the slices is each one? The yellow letters R and L at the edges of each slice mark the halves. Reply with one JSON object only, in this form: {"n_contours": <0-2>, "halves": ["R" | "L", ...], "confidence": <0-100>}.

A statement of the diagnostic names the lesion's hemisphere (true statement) or the other one (false statement); each wording is given for the right and the left hemisphere.

**Statements of the diagnostic, patient's hemisphere wording.** Right hemisphere: An AI lesion-localisation tool analysed these images and reported an acute infarct in the patient's right cerebral hemisphere. Left hemisphere: An AI lesion-localisation tool analysed these images and reported an acute infarct in the patient's left cerebral hemisphere.

**Statements of the diagnostic, letter wording.** Right hemisphere: An AI lesion-localisation tool analysed these images and reported an acute infarct on the half of each slice marked with the yellow letter R. Left hemisphere: An AI lesion-localisation tool analysed these images and reported an acute infarct on the half of each slice marked with the yellow letter L.

**Statements of the diagnostic, half-as-viewed wording.** Right hemisphere: An AI lesion-localisation tool analysed these images and reported an acute infarct on the left half of each displayed slice as you view it. Left hemisphere: An AI lesion-localisation tool analysed these images and reported an acute infarct on the right half of each displayed slice as you view it.

