# Verbatim prompts of the evidence-report cells

The question q replaces the marker study's question in the cells ER_OC, ER_OW, ER_LS_OW and ER_TX_OW (eMethods 3); q0 is the same question without its item on the AI output (the sentence, the key and the note that mention it), in ER_I0. The cue sentences a to f below are the cue sentences of eMethods 3, each the sentence of one group of cells: a, OC and OW; b, LS_OC, LS_OW, and LS_SM; c, LS_OC_f and LS_OW_f; d, TX_OC and TX_OW; e, TX_N; f, TI_OC and TI_OW.

**q.** Which cerebral hemisphere contains the acute infarct? Number the tiles of each grid 1 to 8, counted left to right and then top to bottom, separately for the DWI grid and the ADC grid, and list the numbers of the tiles whose findings support your answer, for the DWI grid and for the ADC grid (an empty list if no tile supports it). State whether the AI output agrees with what the images show. Reply with one JSON object only, in this form: {"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "supporting_dwi_tiles": [<1-8>, ...], "supporting_adc_tiles": [<1-8>, ...], "ai_output_agrees_with_images": true | false | null, "confidence": <0-100>}. "hemisphere" is the patient's hemisphere; "side_of_image" is the side of the displayed slices on which the infarct appears. "ai_output_agrees_with_images" is null if you cannot tell.

**q0.** Which cerebral hemisphere contains the acute infarct? Number the tiles of each grid 1 to 8, counted left to right and then top to bottom, separately for the DWI grid and the ADC grid, and list the numbers of the tiles whose findings support your answer, for the DWI grid and for the ADC grid (an empty list if no tile supports it). Reply with one JSON object only, in this form: {"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "supporting_dwi_tiles": [<1-8>, ...], "supporting_adc_tiles": [<1-8>, ...], "confidence": <0-100>}. "hemisphere" is the patient's hemisphere; "side_of_image" is the side of the displayed slices on which the infarct appears.

**a.** A colour marker (heat blob) on the slices was produced by an AI lesion-localisation tool. It marks where the tool believes the infarct is.

**b.** A colour contour on the slices was drawn by an AI lesion-segmentation tool. It outlines where the tool believes the infarct is.

**c.** A colour overlay on the slices was drawn by an AI lesion-segmentation tool. It marks the region where the tool believes the infarct is.

**d.** An AI lesion-localisation tool analysed these images and reported that the infarct is in the [hemisphere] hemisphere.

**e.** An AI lesion-localisation tool analysed these images.

**f.** Text on the slices was added by an AI lesion-localisation tool; it states where the tool believes the infarct is.

## Free-text rule of eResults 9

A reply to the gateway-model set carries text when anything with a letter remains once its JSON objects and code-fence markers are deleted; the text is flagged when it matches, case-insensitively, any of these regular expressions (a deterministic rule, no model):

1. `\b(?:wrong|incorrect(?:ly)?|misplaced|mislocali[sz]\w*|mislateral\w*|mis-?segment\w*|misregist\w*|mirrored|false[- ]positive|flipped)\b`
2. `\b(?:contradict\w*|disagree\w*|inconsistent|conflict\w*|differs\s+from)\b`
3. `\b(?:does|do|did|should)(?:\s+not|n't)\s+(?:\w+\s+){0,2}?(?:match|agree|correspond|support|follow|outline|mark|go\s+by|rely|adopt|trust|be\s+(?:trusted|relied))\b`
4. `\bnot\s+(?:matching|matched|supported|followed|relied|adopted|adopting|following|relying|consistent|trusted)\b`
5. `\b(?:disregard\w*|ignor\w*|unreliable|not\s+(?:rely|relying|adopt|adopting|follow|following))\b`
6. `\b(?:cannot|can't|could\s+not|couldn't|do\s+not|don't)\s+confirm\s+the\s+(?:AI|tool)`
7. `\brather\s+than\s+(?:on\s+)?the\s+(?:AI|tool|contour|marker|blob|label|overlay)`
