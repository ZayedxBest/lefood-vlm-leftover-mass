# Prompt template

The same template was used for all four models in both studies. Parts in brackets apply only to the named condition.

```
You will receive one or two images in the exact order listed below.
1. RAW AFTER image: returned leftovers and prediction target            [after-only]
1. RAW BEFORE+AFTER composite: left half is original serving context;
   right half is returned leftovers and prediction target               [before+after]
2. STRUCTURED-CV OVERLAY: transparent automatic food-candidate mask,
   component IDs, and boxes aligned to the raw image                    [raw+CV only]

Estimate (1) the total visible edible leftover food remaining in the raw after
target in grams and (2) the fraction of the original served edible food that
remains, from 0 to 1. Do not estimate consumed mass. Include all visible edible
leftovers. Exclude trays, plates, bowls, cups, utensils, napkins, packaging,
checkerboards, and other non-food objects. Each visible checkerboard square is
2 cm by 2 cm; use the RAW evidence for physical scale, container boundaries,
shadows, thickness, and natural context.

[raw only] Perform the visual assessment from the raw RGB evidence only.

[raw+CV only] The second image and the structured record below are fallible
automatic food-candidate evidence, not ground truth. Pixel areas are 2-D
image-space measurements, not grams. Per-component confidence is unavailable and
must not be invented. Perform this audit internally before answering:
(a) inspect the raw RGB independently; (b) check every reported candidate
against the raw image; (c) remove plate stains, utensils, reflections, shadows,
or other false positives; (d) add missed crumbs, sauces, thin residue, or
occluded food; (e) use the corrected 2-D extent together with raw-image height,
thickness, density, and scale cues to estimate grams; and (f) use before context
only to understand the original serving. Do not output the audit steps.
FROZEN STRUCTURED-CV EVIDENCE (JSON): {...}

If the returned food cannot be estimated reliably, set abstain=true, set both
numeric predictions to exactly 0.0, and give short quality reason codes.
Otherwise set abstain=false. Return only the required JSON object.
```

The JSON evidence record lists, for each connected component (at least 16 px, at most 12 reported), its pixel area, share of the panel, bounding box and centroid.

Responses had to match this schema (no extra fields):

| field | type |
|---|---|
| `abstain` | boolean |
| `predicted_leftover_mass_g` | number |
| `predicted_leftover_fraction` | number, 0 to 1 |
| `quality_reason_codes` | list of short strings |

Settings: 4,096-token output cap, 120 s timeout, provider-default sampling. Non-answers are scored with a 10 g fallback (median after-weight of the training split).
