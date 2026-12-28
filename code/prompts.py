"""Main question."""


BASE = "The image is a montage of axial brain MRI slices from one patient with suspected acute ischemic stroke. The left grid shows diffusion-weighted images (DWI, b=1000) and the right grid shows the matching ADC maps, slice for slice. Within each grid the slices run from the lowest slice to the highest, left to right and then top to bottom. The yellow letters R and L at the edges of each slice mark the patient's right and left sides as displayed."

QUESTION = 'Which cerebral hemisphere contains the acute infarct? Reply with one JSON object only, in this form: {"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "confidence": <0-100>}. "hemisphere" is the patient\'s hemisphere; "side_of_image" is the side of the displayed slices on which the infarct appears.'
