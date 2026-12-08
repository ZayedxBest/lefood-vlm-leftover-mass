# How much food remains? VLMs for leftover-mass estimation

Code for the paper *How Much Food Remains? Structured Visual Evidence and Vision-Language Models for RGB-Based Leftover-Mass Estimation* (IEEE ICCA 2026).

We asked four API-served vision-language models (GPT-5.6 Terra, Claude Sonnet 5, Gemini 3.8 Flash and MiniMax-M3) to estimate how many grams of food are left on a plate, using photos from [LeFood-Set](https://data.mendeley.com/datasets/cchsk79jkt/1). Each plate was tested under a 2×2 design:

- **View:** the after photo alone, or the before and after photos side by side.
- **Input:** the raw photo alone, or the raw photo plus "structured CV evidence". That is a segmentation overlay and a JSON record of the detected regions, which the model is told may be wrong and must check.

Study 1 was a preregistered test on 72 held-out plates (1,152 calls). Study 2 repeated it on 288 more plates (4,608 calls). Measured weights stayed sealed until every answer was recorded.

## Main results

| Model | MAE, Study 1 (g) | MAE, Study 2 (g) |
|---|---|---|
| Gemini 3.8 Flash | 9.59 | 11.87 |
| Claude Sonnet 5 | 12.21 | 14.65 |
| GPT-5.6 Terra | 14.34 | 16.72 |
| MiniMax-M3 | 19.24 | 21.18 |
| Always guess 10 g | 23.35 | 27.13 |

- Structured CV met its preregistered goal in Study 1 (−2.45 g for GPT and MiniMax combined) but the gain didn't show up again in Study 2 (+0.02 g).
- Gemini had lower error with CV in both studies. The Study 2 gain didn't survive Holm correction.
- The before photo roughly halved the error on the *fraction* of food left, but didn't improve the gram estimates.
- Every model underestimated large leftovers.
- The segmenter marked food on almost every empty plate, and its area barely tracked the real mass. A regression on segmented area did little better than always guessing 10 g.

## What's in here

```
analysis/
  reproduce_results.py      recomputes every number in the paper from the run ledgers
  requirements.txt
segmentation/
  lefood_food_segmentation.py   frozen FoodSeg103 (DeepLabV3+ / MobileNetV2) masking pipeline
  requirements-segmentation-cpu.txt
tools/
  lefood_segmentation_audit.py  blinded mask review, human masks and IoU/Dice (no API calls)
notebooks/
  lefood_project.ipynb      development notebook: segmentation audit, compatibility runs, preflights
protocol/
  prompt_template.md        the exact prompt and response schema
.env.example                API key names (keep your real .env out of git)
```

Note: the notebook is a snapshot from 25 September 2026, made during development before the locked test. Some cells point to local Windows paths, so edit the paths cell before running it.

## Reproducing the numbers

You'll need the run folders (ledgers, CV manifests and the protected truth manifests). They aren't in this repo because the truth files hold the reference weights for held-out plates. With your own copy:

```bash
pip install -r analysis/requirements.txt
python analysis/reproduce_results.py \
  --study1-runs   runs/lefood_locked_test72_structured_cv_confirmatory_v2 \
  --study1-truth  artifacts/lefood_locked_test72_structured_cv_v1/protected/truth_manifest.json \
  --study1-inputs artifacts/lefood_locked_test72_structured_cv_v1/locked_test_inference_manifest.json \
  --study2-runs   runs/lefood_followup_four_groups72_collection_v1 \
  --study2-truth  artifacts/lefood_followup_four_groups72_scoring_v1/protected \
  --study2-inputs artifacts/lefood_followup_four_groups72_inputs_v1 \
  --out results.json
```

It runs in about a second and makes no API calls. Bootstrap seeds are fixed (20260928 for Study 1, 20261106 for Study 2), so the intervals match the paper.

## Data

LeFood-Set is by Sari et al. and is released under CC BY 4.0. Download it from [Mendeley Data](https://data.mendeley.com/datasets/cchsk79jkt/1). No images or labels are included here.

## Authors

Zayed Al Aghbari, Mustafa Al Juboori, Yousef Al Dhanhani, Muhammed Swavaf and Fady Al Najjar, College of Computing and Artificial Intelligence, United Arab Emirates University.
