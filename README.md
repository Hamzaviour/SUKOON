# SUKOON: trilingual SRL for student counselling

Trilingual Student Stress and Wellbeing Radar (Urdu, Roman Urdu, English) - AIDC 3063 NLP project

Finds emotion frames (who feels what, because of what) in English, Roman Urdu and Urdu text. A React app shows a student
the frames in their own words, and gives counsellors anonymous totals.

## Run the app

Needs Python 3.10 or newer and Node.js 20.19 or newer.

    pip install -r requirements.txt
    cd web
    npm install
    npm run build
    cd ..
    python -m app.server

Open http://127.0.0.1:8471. Set `PORT` to use another port, and `SUKOON_COUNSELLOR_CODE` to require a code for student
trends. The app uses the trained model in `models/best` (or `models/xlmr`), which is not in this repository because of its
size. Without one it uses the rule baseline. The model needs about 2.5 GB of free memory while it loads.

- **Check in**: labels the feelings, causes and people in a text. The text is not saved.
- **High-risk text** gets only a fixed message and phone numbers, never an automatic analysis. This is a list of phrases
  in `sukoon/safety.py`. It misses many messages and is not a crisis detector, so every other result shows the phone
  numbers too.
- **Urdu speech**: the two fixed messages have an Urdu recording, offered with Roman Urdu and Urdu results. It never plays
  by itself, and a student's own words are never spoken. The recordings come from
  [MMS-TTS](https://huggingface.co/facebook/mms-tts-urd-script_arabic) (CC-BY-NC-4.0, not for commercial use) through
  `tools/make_speech.py`. An Urdu speaker should listen to them before any real use.
- **Counsellor dashboard**: shows what students chose to count. Only the week, language, feeling and kind of stress are
  kept. Groups under 10 posts are hidden and counts are rounded to the nearest 5. "Demo data" uses public dataset
  sentences, not students.

Phone numbers were checked on 24 December 2026 against
[TherapyRoute](https://www.therapyroute.com/article/suicide-hotlines-and-crisis-lines-in-pakistan-by-therapyroute),
[Find a Helpline](https://findahelpline.com/countries/pk) and
[The Express Tribune](https://tribune.com.pk/story/2588722/mental-health-support-launched-on-helpline). Nobody has called
them for this project. Check them again before any real use.

## Datasets

| # | Dataset | Language | Used for | Status |
|---|---|---|---|---|
| 1 | RUEmoCorp | Roman Urdu | SRL sentences | downloaded, CC-BY-4.0 |
| 2 | Roman-Urdu-Parl (clean) | Urdu + Roman Urdu | Urdu SRL sentences | first 40 MB downloaded, Apache-2.0 |
| 3 | GoEmotions | English | SRL sentences | downloaded, Apache-2.0 |
| 4 | Dreaddit | English | SRL sentences (stress posts) | downloaded |
| 5 | Universal PropBank (EWT) | English | human SRL labels: train and test | downloaded, CDLA-Sharing-1.0; replaces RUDA-2025 |
| 6 | Urdu NER (mirfan899) | Urdu | SRL sentences | downloaded, licence not stated; replaces EDU-NER-2025 |
| 7 | Roman Urdu emotion/mood corpus | Roman Urdu | SRL sentences (from the next training run on) | downloaded by hand from https://data.mendeley.com/datasets/d5j9fgbdcn/2 into `data/raw/ru_emotion_mood/`, CC-BY-4.0 |

RUDA-2025 is available only on request from its first author. No download for EDU-NER-2025 was found.

## The SRL dataset we build

- `propbank_*`: English, human labels from PropBank mapped to our roles. Sentences without an emotion frame are left out.
- `silver_train`: three languages, labelled by the rules in `sukoon/rules.py`, plus sentences without an emotion. Where the
  corpus has its own emotion label and it disagrees with the rules, the sentence is dropped. Part of the Roman Urdu comes
  from Urdu labels carried over to the parallel Roman Urdu sentence. Noisy; training only.
- `extra_train` (295) and `extra_dev` (63): Roman Urdu and Urdu sentences labelled one by one (`extra_labels.xlsx` and, for
  103 sentences of the emotion/mood corpus, `mood_labels.xlsx`, both in `data/processed`).
- `gold_test`: 150 sentences from a single labelling pass (`data/gold/labels.xlsx`), so there is no
  inter-annotator agreement score yet. Filled annotator sheets replace these labels. See `docs/annotation_guidelines.md`.

The emotion/mood corpus holds 19,954 rows, mostly YouTube and Twitter comments. Many are English or repeated, and many of its
labels follow a single word ("Schools reopen on Monday" is marked Trust). So its labels are never used directly: they only
confirm a rule label (57 sentences) or a sentence without an emotion word (300).

Training sentences that nearly repeat a test or development sentence are removed (`sukoon/dedup.py`).

Roles: EXPERIENCER, CAUSE (the stressor), TIME, PLACE, INTENSITY, NEG.

## Evaluation

`sukoon/evaluate.py` reports predicate F1, sense accuracy, CoNLL-2005 argument F1, strict argument F1 with a 95%
bootstrap interval, partial-overlap F1, exact frames, and scores per role and per language. Strict F1 follows the
PriMeSRL rule (Jindal et al., Findings of EACL 2023): an argument counts only if its predicate and sense are also right.
It is our span-based version of that rule, not the authors' script.
False alarms are the share of sentences without an emotion in which a system still finds one.

## Results

Strict F1, trained on Google Colab (T4 GPU) on 25 December 2026. Rows with ± are the mean and standard deviation of three
seeds. These runs, and the model in the app, are from before the Roman Urdu emotion/mood corpus was added to the training data.

| System | PropBank test (69, English) | Gold, all (150) | English | Roman Urdu | Urdu | False alarms (of 76) |
|---|---|---|---|---|---|---|
| Rules | 0.466 | 0.254 | 0.167 | 0.105 | 0.343 | 6 |
| First XLM-R, before the data was cleaned | 0.786 | 0.329 | 0.500 | 0.149 | 0.331 | 24 |
| XLM-R | 0.816 ± 0.027 | 0.454 ± 0.021 | 0.582 ± 0.026 | 0.227 ± 0.009 | 0.506 ± 0.046 | 5.0 |
| Twitter XLM-R | 0.796 ± 0.020 | 0.464 ± 0.005 | 0.640 ± 0.030 | 0.259 ± 0.016 | 0.477 ± 0.027 | 8.0 |
| **Model in the app** (XLM-R, seed 1) | 0.848 | 0.476 | 0.596 | 0.219 | 0.551 | 5 |

The model in the app has the best development score of the six main runs (0.842). Its 95% interval on the gold test is
0.39 to 0.57. It finds the emotion word and its meaning with an F1 of 0.788, and gets 31% of the frames completely right.

What each data source adds, measured by leaving it out (XLM-R, three seeds):

| Training data | PropBank test | Gold, all | English | Roman Urdu | Urdu | False alarms (of 76) |
|---|---|---|---|---|---|---|
| Everything | 0.816 ± 0.027 | 0.454 ± 0.021 | 0.582 ± 0.026 | 0.227 ± 0.009 | 0.506 ± 0.046 | 5.0 |
| Without the extra labelled sentences | 0.743 ± 0.066 | 0.366 ± 0.031 | 0.529 ± 0.021 | 0.167 ± 0.062 | 0.360 ± 0.058 | 2.7 |
| Without neutral sentences | 0.826 ± 0.013 | 0.456 ± 0.014 | 0.584 ± 0.037 | 0.239 ± 0.060 | 0.500 ± 0.004 | 8.0 |
| Without silver data | 0.854 ± 0.005 | 0.473 ± 0.033 | 0.549 ± 0.029 | 0.289 ± 0.066 | 0.535 ± 0.047 | 3.7 |

The 192 extra labelled sentences help most. The silver data shows no benefit. Neutral sentences lower the false alarms
without changing the F1.

## Commands

    python -m pytest -q                     # tests
    python -m sukoon.build_dataset          # build data/processed and the annotation sheets
    python -m sukoon.import_gold            # check and import the gold labels
    python -m sukoon.build_train            # build the training files
    python tools/make_speech.py             # record the fixed Urdu messages again after changing them
    python tools/make_notebook.py           # pack code and data into the Colab notebook
    python -m sukoon.experiments main       # two encoders, three seeds each (needs a GPU)
    python -m sukoon.experiments ablation   # the same recipe with one data source removed
    python -m sukoon.experiments summary    # score table; copies the best run to models/best

To train without a GPU of your own, open `notebooks/train_colab_onefile.ipynb` in Google Colab and choose Run all. The best
run is chosen by its development score, never by its test score.

## Known limits

- The gold test is small (150 sentences), so differences of a few points mean little.
- The gold test and the extra training sentences come from the same labelling pass, which can favour models trained on them.
- One rule change (skipping fixed phrases such as "khush amdeed") was partly prompted by errors seen on the gold test, so the
  rule baseline's false alarms are slightly flattering there.
- The first XLM-R model had 11 near-copies of test sentences in its silver data. The later models do not.
- Roman Urdu is still weak: the model in the app finds the cause there with a strict F1 of only 0.13.
- The gold test has only three TIME and three PLACE phrases, and the model in the app finds none of them.
- Urdu gold sentences are chosen with the emotion word list the rule baseline also uses, so that baseline's Urdu
  predicate score will be flattering. Only 15 of the 50 are about student life.
- Sentences mentioning self-harm or assault are filtered out of the data, so the model is not a crisis detector.
- The high-risk phrase list mostly catches wordings that are in it. In two rounds of new, mostly indirect wordings, written
  before each round was added to the list, it caught 3 of 36 and 4 of 34. Clear statements such as "I want to die" are caught
  in all three languages.
- The language of short or mixed messages is sometimes misjudged: on public data 99.6% of 5,427 English comments and 74% of
  5,000 Roman Urdu comments were recognised. Many of the missed ones are English sentences inside the Roman Urdu corpus.
