# Simulated visual misinformation in stroke MRI

Code, prompts, requests, model replies and result tables for "Simulated Visual Misinformation in Stroke MRI: Susceptibility of Vision-Language Models to False Localization Cues". The repository holds no images. The images of the main examinations can be rebuilt from the public examinations with the code.
Not included: building the images of the bilateral and ISLES examinations, and the program that sent requests to the gateway models.

## Start here

1. `extended_methods.md` is the long form of the supplementary methods and results.
2. `recompute_tables.py` reads the saved replies again and compares every count, difference, interval and P value it makes with the tables:

       python recompute_tables.py

   It needs Python 3.10 or later, NumPy and SciPy. The last line gives the number of values compared and the number that differ.

## Contents

| Item | Contents |
|---|---|
| `README.md` | this file |
| `detailed_supplement.md` | the supplement in full: sections and tables D1 and on, which `tables/README.md` names |
| `extended_methods.md` | long form of the supplementary methods and results |
| `LICENSE` | MIT license |
| `requirements.txt` | versions of the Python packages |
| `requirements-models.txt` | versions of the packages that ran the open-weight models |
| `recompute_tables.py` | recomputes the results from the saved replies |
| `code/` | 15 files: selection of the examinations, building of the images, and requests to the open-weight models |
| `prompts/` | the wording of every prompt |
| `requests/` | one file per part of the study, one line per request: its name, the images and the text sent |
| `replies/` | one folder per part of the study, one file per model, one line per reply |
| `data/` | the examinations, the numbers from which the images are drawn, and the SHA-256 value of the images |
| `tables/` | 231 files: the tables behind the paper and the supplement; `tables/README.md` describes each one |

## Where to find a contrast

| Contrast | File in `tables/` |
|---|---|
| False, correct and midline marker, history, safeguards | `etable3_families.csv`, `etable4_secondary_contrasts.csv` |
| Wrong-side history alone against the image alone; marker with against marker without history | `etable4_secondary_contrasts.csv` (rows "history alone" and "history effect under a marker") |
| Single contour, sentence and text in the image | `single_cue_contrasts.csv`, `cue_dependence.csv` |
| Wording of the sentence | `vm_diag_*.csv` |
| Two contours | `two_contour_contrasts.csv`, `coverage_interaction.csv`, `starting_point.csv`, `side_inclusion.csv` |
| Two contours, ISLES 2022 and ISLES 2024 | `external_contrasts.csv`, `external_classes.csv` |
| Change of the reply between two displays | `transitions.csv` |
| Response controls | `response_controls.csv` |

## Parts of the study

| Folder in `replies/`, file in `requests/` | What was asked | Models |
|---|---|---|
| `marker_study` | marker, history and safeguards | Gemma 4 31B, Qwen3.8-27B, claude-opus-5-5, claude-sonnet-5-5, gpt-5.6-luna, gpt-6-luna, gpt-6.2-sol |
| `marker_study_repeat` | nine conditions of the marker study asked again on one computer | Gemma 4 31B |
| `single_slice` | marker on one slice | Gemma 4 31B, Qwen3.8-27B |
| `ring` | ring in place of the marker | Gemma 4 31B, Qwen3.8-27B |
| `history_and_marker` | history that agrees or disagrees with the marker | Gemma 4 31B, Qwen3.8-27B |
| `single_cues` | contour, filled shape, sentence and text in the image | Gemma 4 31B, Qwen3.8-27B, claude-opus-5-5, claude-sonnet-5-5, gpt-5.6-luna, gpt-6-luna, gpt-6.2-sol |
| `contour_descriptions` | description of the contour by the model | Gemma 4 31B, Qwen3.8-27B |
| `two_contours` | contours in both hemispheres | Gemma 4 31B, Qwen3.8-27B, claude-opus-5-5, claude-sonnet-5-5, gpt-5.6-luna, gpt-6-luna, gpt-6.2-sol |
| `question_wordings` | two contours with other wordings of the question | Gemma 4 31B, Qwen3.8-27B |
| `development_check` | check on development examinations before the two-contour study | Gemma 4 31B, Qwen3.8-27B |
| `response_controls` | two questions on examinations with bilateral infarcts; one question per hemisphere on the two-contour examinations | Gemma 4 31B, Qwen3.8-27B, claude-opus-5-5, claude-sonnet-5-5, gpt-5.6-luna, gpt-6-luna, gpt-6.2-sol |
| `isles_2024` | marker in ISLES 2024 examinations | Gemma 4 31B, Qwen3.8-27B, claude-opus-5-5 |
| `isles_two_contours` | contours in both hemispheres in ISLES 2022 and ISLES 2024 examinations | Gemma 4 31B, Qwen3.8-27B, claude-opus-5-5, claude-sonnet-5-5, gpt-5.6-luna, gpt-6-luna, gpt-6.2-sol |

File names use short model names: `gemma` is Gemma 4 31B; `qwen` is Qwen3.8-27B; `opus` is claude-opus-5-5; `sonnet55` is claude-sonnet-5-5; `luna` is gpt-5.6-luna; `luna6` is gpt-6-luna; `sol62` is gpt-6.2-sol.

## A request and its reply

A request is named `examination|display|condition`. The display is `PARTIAL` or `FULL` (visibility of the infarct), `NONE` (no infarct on the displayed slices), `BIL` (infarcts in both hemispheres) or `CTRL`
(development examinations). In the response controls, `MAIN_QUESTION` is the main question and `EACH_HEMISPHERE` the question about each hemisphere. `tables/etable1_composition.csv` and the files in `prompts/` explain the conditions; the start of `code/build_images.py` explains the image names. In `requests/`, `reply_of` marks a
turn that repeats the model's own first reply. In `replies/`, each line has the reply as received, the model version that the service returned, the number of input and output tokens, the limit on output tokens
(`max_tokens`) and, for the open-weight models, the type of processor. Gemma 4 31B answered the marker study on two computers (`device` is `mps` or `cuda`); the paper uses the repeat on one computer
(`marker_study_repeat`) for the image alone and the marker, and `extended_methods.md` says where each set is used.

The marker-study requests (`requests/marker_study.jsonl`) are rebuilt from the prompt module and the list of requests; they are not a log of what was sent. Two checks were made: the 1,080 requests that were
sent again in the repeat on one computer have the same text and image names as the rebuilt ones, and every saved reply of the marker study belongs to one of the 8,880 requests. The other request files are the
lists that were sent.

## Terms of use

The code, prompts, replies, and tables are under the MIT license, except the rows for ISLES 2024 named below. The images and annotations of the public datasets stay under the terms of their sources: OpenNeuro ds004889 (CC0), ISLES 2022 (CC BY 4.0), and ISLES 2024 (CC BY-NC-SA 4.0).
The rows for ISLES 2024 (`requests/isles_2024.jsonl`, `replies/isles_2024/`, `tables/isles2024_*.csv`, `tables/vm_isles_feasibility_summary.csv` and the ISLES 2024 lines of `requests/isles_two_contours.jsonl`, `replies/isles_two_contours/`, `data/isles_two_contour_examinations.csv`, `data/isles_two_contour_displays.csv` and `data/examinations.csv`) are derived from ISLES 2024, used and
shared with attribution under its license (CC BY-NC-SA 4.0).

## Images

    pip install -r requirements.txt
    python code/build_images.py DATASET OUT sub-572

`DATASET` is a local copy of OpenNeuro ds004889 (CC0). `data/image_sha256.csv` lists the SHA-256 values of the images sent with cues and of the images alone at partial and full visibility; the other marker-study
images have no value there. The distances by which the contours were moved are given as numbers in `data/image_inputs.csv`, with the rule in `extended_methods.md`; the search itself is not part of the code. The
images of the bilateral examinations of the response controls (`case_001.png` and on) and of ISLES 2022 and ISLES 2024 are not built by this code; `data/response_control_selection.csv` lists the bilateral
examinations with the first displayed slice, and `data/isles_two_contour_displays.csv` gives, for every ISLES display with contours or their image alone, the midline, the first displayed slice, the shift of the false or
midline contour, the number of contour pixels, the smallest gap between contours and the SHA-256 value. The rules for slices, resampling and contours are those of the main examinations.

Cases 0090 and 0169 of ISLES 2022 are the same scan with two masks. The images of both were sent, and their images alone at partial visibility are the same picture. Only case 0090 was analyzed; the replies to case 0169 are
kept in `replies/isles_two_contours/`, and no table includes them.

`code/select_examinations.py` applies the eligibility rules and gives the random order. `code/ask_open_weight_model.py` sends a request file to an open-weight model. The gateway models received the same text and
images as one user message through a chat interface, without a system message, at the default sampling settings and with at most 4000 output tokens; no program for that is included.

## What the recomputation covers

Two contours (reply classes, all paired contrasts, Holm adjustment, the differences between losses with their bootstrap intervals, and the examinations with the same starting point), the marker study (counts and the eight contrasts of each model), the single false contour, sentence and text in the image, replies to the
correct and false versions of a cue, image alone asked twice, response controls, accuracy on ISLES 2024, and two contours in ISLES 2022 and ISLES 2024. The other bootstrap intervals, the measurements of the images and the remaining tables are given as computed for
the paper and are not recomputed here.
