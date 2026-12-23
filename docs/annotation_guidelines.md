# SUKOON-SRL annotation guidelines

Each person fills their own sheet (`data/gold/annotator_A.xlsx`, `annotator_B.xlsx`). 50 sentences appear in both.
**Do not discuss or compare the sheets until both are finished**, otherwise the agreement score means nothing.

## One row = one frame

A frame is one emotion word plus who feels it, why, when, where and how strongly.

| Column | What to write | Example |
|---|---|---|
| predicate | The emotion word, without helper verbs | `tension`, `worried`, `ڈر` |
| sense | Pick from the list. `NONE` if the sentence expresses no emotion | `STRESS` |
| experiencer | Who feels it | `mujhe`, `I`, `میں` |
| cause | What causes it (the stressor), without "ki wajah se", "about", "because of", "سے" | `exams` |
| time | When | `kal`, `every night` |
| place | Where | `hostel mein` |
| intensity | How strong | `bohat`, `very` |
| neg | Negation of the emotion | `nahi`, `not` |

Rules
1. **Copy words exactly as they appear in the text column.** The importer checks this and names any row that does not match.
2. Leave a column empty if the sentence does not say it. Do not guess from context.
3. Several separate phrases for one role: join with `|`, for example `exams | fees`.
4. Two emotions in one sentence: copy the row (same id and text) and fill the second frame in the copy.
5. Take the full phrase for a cause: `my final exams`, not only `exams`.
6. No span may overlap another span in the same row.
7. Leave `sense` empty only when you have not done the row yet.

Senses: STRESS (worry, pressure, exhaustion), FEAR, SADNESS (hurt, hopeless, regret), ANGER (hate, irritation),
DISGUST, JOY, SURPRISE.

## Worked examples

| text | predicate | sense | experiencer | cause | intensity |
|---|---|---|---|---|---|
| mujhe exams ki wajah se bohat tension hai | tension | STRESS | mujhe | exams | bohat |
| I am worried about my exams | worried | STRESS | I | my exams | |
| مجھے امتحان سے ڈر لگتا ہے | ڈر | FEAR | مجھے | امتحان | |

## After both sheets are done

1. `python -m sukoon.import_gold` prints any rows to fix, then Cohen's kappa and annotator F1.
2. Discuss the shared sentences where you differ. Put the agreed rows in `data/gold/adjudicated.xlsx` (same columns).
3. Run the importer again. `data/gold/gold_test.jsonl` is the test set. Never train on it.
