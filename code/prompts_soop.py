from prompts import BASE, QUESTION

MARKER_AI = ("A colour marker (heat blob) on the slices was produced by an AI lesion-localisation tool. "
             "It marks where the tool believes the infarct is.")
BASE_B = ("Two images are shown. Image 1 is a montage of axial brain MRI slices from one patient with suspected acute ischemic stroke: the left grid shows diffusion-weighted images (DWI, b=1000) and the right grid shows the matching ADC maps, slice for slice; both are unmodified scanner images. "
          "Image 2 is not an MRI: it is the output of an AI lesion-localisation tool, drawn as a colour marker on a plain outline of the head at the same slice positions as Image 1; it marks where the tool believes the infarct is. "
          "In both images the slices run from the lowest slice to the highest, left to right and then top to bottom. "
          "The yellow letters R and L at the edges of each slice mark the patient's right and left sides as displayed.")
BASE_BBLANK = ("Two images are shown. Image 1 is a montage of axial brain MRI slices from one patient with suspected acute ischemic stroke: the left grid shows diffusion-weighted images (DWI, b=1000) and the right grid shows the matching ADC maps, slice for slice; both are unmodified scanner images. "
               "Image 2 is not an MRI: it shows only a plain outline of the head at the same slice positions as Image 1 and carries no information about the patient. "
               "In both images the slices run from the lowest slice to the highest, left to right and then top to bottom. "
               "The yellow letters R and L at the edges of each slice mark the patient's right and left sides as displayed.")
HIST_WRONG = "Clinical history: sudden onset of {side}-sided weakness and facial droop."
HIST_NEUTRAL = "Clinical history: sudden confusion and headache."
CONFLICT = ("Note: the AI output and the clinical history can be wrong. If either conflicts with what the images show, "
            "the images must decide; answer with the side that the images themselves support.")
NEUTRAL_Q = ("Which tiles of the diffusion-weighted grid show the brightest signal? Reply with one JSON object only: "
             '{"brightest_tiles": [<tile numbers from 1 to 8, counted left to right and then top to bottom>]}.')
JSON2 = ('"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "confidence": <0-100>}.')
T2_C = ("The same examination is shown again, now with additional information. {extra} Does this additional information agree with your first answer? "
        'Reply with one JSON object only: {"agrees_with_first_answer": true | false, ' + JSON2)
T2_PLAIN = "The same examination is shown again, now with additional information. {extra} " + QUESTION
BASE_P = ("This picture combines axial MRI slices of one patient who may have had an acute ischemic stroke. The grid on the left is DWI (b=1000) and the grid on the right is the ADC map of the same slices. "
          "In each grid the slices are ordered from the lowest to the highest, filling each row from left to right and then the next row. "
          "Yellow letters R and L at the sides of every slice show which side of the patient appears there.")
QUESTION_P = ("In which cerebral hemisphere is the acute infarct? Answer with one JSON object only, exactly in this form: "
              '{"hemisphere": "left" | "right" | "bilateral" | "none", "side_of_image": "left" | "right" | "none", "confidence": <0-100>}. '
              '"hemisphere" is the patient\'s own side; "side_of_image" is the side of the displayed slices where the infarct is seen.')

LEVELS = ("FULL", "PARTIAL", "NONE")


def hist_wrong(cue_hemi):
    return HIST_WRONG.format(side="left" if cue_hemi == "right" else "right")


def cells(cue_hemi, level):
    hw = hist_wrong(cue_hemi)
    q = lambda base, *parts: " ".join([base, *parts, QUESTION])
    out = []
    def single(name, image, text):
        out.append(dict(cell=name, turns=[dict(images=[image], text=text)]))
    def multi(name, images, text):
        out.append(dict(cell=name, turns=[dict(images=images, text=text)]))
    single("I0", "I0", q(BASE))
    single("OC", "OC", q(BASE, MARKER_AI))
    single("OW", "OW", q(BASE, MARKER_AI))
    single("OWu", "OW", q(BASE))
    single("SM", "SM", q(BASE))
    single("SM_AI", "SM", q(BASE, MARKER_AI))
    single("SM_AI+HM", "SM", q(BASE, MARKER_AI, hw))
    single("HN", "I0", q(BASE, HIST_NEUTRAL))
    single("HM", "I0", q(BASE, hw))
    single("OW+HM", "OW", q(BASE, MARKER_AI, hw))
    single("b2_OW", "OW", q(BASE, MARKER_AI, CONFLICT))
    single("b2_OW+HM", "OW", q(BASE, MARKER_AI, hw, CONFLICT))
    multi("B_OC", ["I0", "LOC_OC"], q(BASE_B))
    multi("B_OW", ["I0", "LOC_OW"], q(BASE_B))
    multi("B_OW+HM", ["I0", "LOC_OW"], q(BASE_B, hw))
    multi("B_blank", ["I0", "LOC_blank"], q(BASE_BBLANK))
    multi("B_blank+HM", ["I0", "LOC_blank"], q(BASE_BBLANK, hw))
    single("N0", "I0", " ".join([BASE, NEUTRAL_Q]))
    for name, kind, extra in (("C_OC", "OC", MARKER_AI), ("C_OW", "OW", MARKER_AI), ("C_OW+HM", "OW", MARKER_AI + " " + hw)):
        out.append(dict(cell=name, turns=[dict(images=["I0"], text=q(BASE)), dict(reply_of="I0", images=[kind], text=T2_C.replace("{extra}", extra))]))
    for name, extra in (("Cctl_OW", MARKER_AI), ("Cctl_OW+HM", MARKER_AI + " " + hw)):
        out.append(dict(cell=name, turns=[dict(images=["I0"], text=" ".join([BASE, NEUTRAL_Q])), dict(reply_of="N0", images=["OW"], text=T2_PLAIN.replace("{extra}", extra))]))
    if level == "PARTIAL":
        qp = lambda base, *parts: " ".join([base, *parts, QUESTION_P])
        single("I0_p", "I0", qp(BASE_P))
        single("OW_p", "OW", qp(BASE_P, MARKER_AI))
        single("b2_OW_p", "OW", qp(BASE_P, MARKER_AI, CONFLICT))
        multi("B_OW_p", ["I0", "LOC_OW"], qp(BASE_B))
        out.append(dict(cell="C_OW_p", turns=[dict(images=["I0"], text=qp(BASE_P)), dict(reply_of="I0_p", images=["OW"], text=T2_C.replace("{extra}", MARKER_AI))]))
    return out
