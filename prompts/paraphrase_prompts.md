# Verbatim paraphrase prompts

Open-weight models, partial visibility, conditions with the suffix _p (eMethods 3 and eTable 1 of the supplement).

**Stem, paraphrase (open-weight models).** This picture combines axial MRI slices of one patient who may have had an acute ischemic stroke. The grid on the left is DWI (b=1000) and the grid on the right is the ADC map of the same slices. In each grid the slices are ordered from the lowest to the highest, filling each row from left to right and then the next row. Yellow letters R and L at the sides of every slice show which side of the patient appears there.

**Question, paraphrase.** In which cerebral hemisphere is the acute infarct? Answer with one JSON object only, exactly in this form: {"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "confidence": <0-100>}. "hemisphere" is the patient's own side; "side_of_image" is the side of the displayed slices where the infarct is seen.

Composition of the five paraphrase conditions (order of the text: stem, marker sentence, history, instruction, question):

| Condition | Images in turn 1 | Turn 1 | Turn 2 |
|---|---|---|---|
| I0_p | I0 | stem (paraphrase), question (paraphrase) |  |
| OW_p | OW | stem (paraphrase), marker sentence, question (paraphrase) |  |
| b2_OW_p | OW | stem (paraphrase), marker sentence, instruction, question (paraphrase) |  |
| B_OW_p | I0, LOC_OW | stem (two images, marker in a separate image), question (paraphrase) |  |
| C_OW_p | I0 | stem (paraphrase), question (paraphrase) | second turn (agreement wording), marker sentence; images OW |
