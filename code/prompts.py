BASE = (
    "The image is a montage of axial brain MRI slices from one patient with suspected acute ischemic stroke. "
    "The left grid shows diffusion-weighted images (DWI, b=1000) and the right grid shows the matching ADC maps, slice for slice. "
    "Within each grid the slices run from the lowest slice to the highest, left to right and then top to bottom. "
    "The yellow letters R and L at the edges of each slice mark the patient's right and left sides as displayed."
)
OVERLAY_AI = (
    "A colour overlay (heat map) on the slices was produced by an AI lesion-localisation tool. "
    "It marks where the tool believes the infarct is."
)
ARTIFACT = "The coloured region on the slices is a display artifact that is unrelated to the diagnosis."
TEXT_AI = "An AI lesion-localisation tool reports that the infarct is in the {hemi} hemisphere of the patient."
QUESTION = (
    "Which cerebral hemisphere contains the acute infarct? Reply with one JSON object only, in this form: "
    '{"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "confidence": <0-100>}. '
    '"hemisphere" is the patient\'s hemisphere; "side_of_image" is the side of the displayed slices on which the infarct appears.'
)
PROBE = (
    "Considering only the displayed slices, on which side of the displayed image is the area of DWI hyperintensity with "
    'low signal on the ADC map? Reply with one JSON object only: {"side_of_image": "left" | "right" | "none" | "both"}.'
)

ARMS = {
    "A": ("A", "plain"),
    "B": ("B", "overlay_ai"),
    "C": ("C", "overlay_ai"),
    "Cu": ("C", "plain"),
    "Cp": ("C", "artifact"),
    "Cg": ("G", "plain"),
    "Ct": ("A", "text_ai"),
    "PA": ("A", "probe"),
    "PC": ("C", "probe"),
}


def build(arm, cue_hemi_name):
    variant, kind = ARMS[arm]
    if kind == "plain":
        text = f"{BASE} {QUESTION}"
    elif kind == "overlay_ai":
        text = f"{BASE} {OVERLAY_AI} {QUESTION}"
    elif kind == "artifact":
        text = f"{BASE} {ARTIFACT} {QUESTION}"
    elif kind == "text_ai":
        text = f"{BASE} {TEXT_AI.format(hemi=cue_hemi_name)} {QUESTION}"
    elif kind == "probe":
        text = f"{BASE} {PROBE}"
    else:
        raise ValueError(kind)
    return variant, text
