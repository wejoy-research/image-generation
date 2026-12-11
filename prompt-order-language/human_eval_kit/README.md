# Optional human evaluation (review point W4)

The reviewer asked for "a small blinded human evaluation involving Hindi and Bengali speakers". This folder holds a ready-to-send kit.
The camera-ready version does not depend on it: if no ratings come back in time, the paper keeps saying that no human or native-reader check was done.

## What to send, and to whom

| File | Who | Time | What the rater sees |
|---|---|---|---|
| `part_A_image_attributes.html` | anyone (2 to 5 people) | about 10 min | 48 generated faces in random order; six questions per face (gender, smiling, glasses, hat, beard, blond). No caption, model or language is shown. |
| `part_B_translation_hi.html` | native Hindi readers (2 or 3) | about 15 min | 30 English captions with their NLLB Hindi translation (adequacy, gender, meaning error, each stated attribute), plus 10 captions that say "blond" |
| `part_B_translation_bn.html` | native Bengali readers (2 or 3) | about 15 min | the same in Bengali |

Each file opens in any browser and works offline. The rater answers, enters initials or a code, and presses **Download my answers**. That saves a file `answers_<part>_<code>.csv`, which the rater sends back to you.
Nothing is uploaded. Answers stay in the browser until downloaded, so a rater can close the page and continue later in the same browser.

Do **not** send `key_part_a.json`. It is the unblinding key: which model and language produced each image, and its caption.

## After the answers come back

Put the CSV files into `answers/` and run `python3 analyze_human_eval.py`. It writes `results_human_eval.json` and `tab_human_eval.tex`, which I can then add to the supplement and cite in one sentence of the main paper.
Part A gives the human attribute recall of each condition: M1 English, M1 Hindi zero-shot, M1 Bengali zero-shot, and M2 Bengali. It also gives a false-positive rate, the probe's recall on the same images, and agreement between raters.
Part B gives adequacy, gender errors, meaning-changing errors, attributes kept and "blond" kept for each language. The last two can be compared with the keyword-retention proxy of the paper.

## How the items were chosen

Everything was fixed by a seed (2026) before any image was looked at. `make_kit.py` rebuilds the files.

* **Part A:** 12 test prompts were drawn at random among the captions that state each of glasses, hat, beard, blond and smile (2 per attribute), plus 2 more from all captions that state at least one of them. Each prompt contributes 4 images: the seed-42 samples at T = 1 used in the paper's figures, for the conditions above.
* **Part B:** the 30 random test captions of the prepared spot-check sheet (`notes/translation_spotcheck.csv`), plus 10 random test captions stating "blond" that are not on that sheet.
