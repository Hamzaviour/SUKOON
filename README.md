# SUKOON: trilingual SRL for student counselling

Trilingual Student Stress and Wellbeing Radar (Urdu, Roman Urdu, English) - AIDC 3063 NLP project

Finds emotion frames (who feels what, because of what) in English, Roman Urdu and Urdu text.

## Datasets

| # | Dataset | Language | Used for | Status |
|---|---|---|---|---|
| 1 | RUEmoCorp | Roman Urdu | SRL sentences | downloaded, CC-BY-4.0 |
| 2 | Roman-Urdu-Parl (clean) | Urdu + Roman Urdu | Urdu SRL sentences | first 40 MB downloaded, Apache-2.0 |
| 3 | GoEmotions | English | SRL sentences | downloaded, Apache-2.0 |
| 4 | Dreaddit | English | SRL sentences (stress posts) | downloaded |
| 5 | Universal PropBank (EWT) | English | human SRL labels: train and test | downloaded, CDLA-Sharing-1.0; replaces RUDA-2025 |
| 6 | Urdu NER (mirfan899) | Urdu | SRL sentences | downloaded, licence not stated; replaces EDU-NER-2025 |
| 7 | Roman Urdu emotion/mood corpus | Roman Urdu | not used yet | download by hand: https://data.mendeley.com/datasets/d5j9fgbdcn/2 into `data/raw/ru_emotion_mood/` |

RUDA-2025 is available only on request from its first author. No download for EDU-NER-2025 was found.

## The SRL dataset we build

- `propbank_*`: English, human labels from PropBank mapped to our roles. Sentences without an emotion frame are left out.
- `silver_train`: three languages, labelled by the rules in `sukoon/rules.py`. Noisy; training only.
- `gold_test`: 150 sentences labelled by two people. See `docs/annotation_guidelines.md`.

Roles: EXPERIENCER, CAUSE (the stressor), TIME, PLACE, INTENSITY, NEG.

## Evaluation

`sukoon/evaluate.py` reports predicate F1, sense accuracy, CoNLL-2005 argument F1, strict argument F1 with a 95%
bootstrap interval, partial-overlap F1, exact frames, and scores per role and per language. Strict F1 follows the
PriMeSRL rule (Jindal et al., Findings of EACL 2023): an argument counts only if its predicate and sense are also right.
It is our span-based version of that rule, not the authors' script.

## Commands

    python -m pytest -q                     # tests
    python -m sukoon.build_dataset          # build data/processed and the annotation sheets
    python -m sukoon.import_gold            # check and import finished sheets
    python -m sukoon.train                  # train XLM-R (use Colab: notebooks/train_colab.ipynb)

## Known limits

- Urdu gold sentences are chosen with the emotion word list the rule baseline also uses, so that baseline's Urdu
  predicate score will be flattering. Only 15 of the 50 are about student life.
- Sentences mentioning self-harm or assault are filtered out of the data, so the model is not a crisis detector.
