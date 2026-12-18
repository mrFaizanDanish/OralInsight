# Oral Insight — technical documentation

This document describes every part of the project: what each AI module does, what each script is
for and how to run it, how the data is split, and where everything came from.

- For a quick start, read `README.md`.
- For the measured results, read `REPORT.md`. No number in that file is typed by hand.

Contents

1. [What the app does](#1-what-the-app-does)
2. [How a photo becomes a plan](#2-how-a-photo-becomes-a-plan)
3. [AI modules](#3-ai-modules)
4. [Rules that are not AI](#4-rules-that-are-not-ai)
5. [Scripts: role and usage](#5-scripts-role-and-usage)
6. [Data: sources and roles](#6-data-sources-and-roles)
7. [How a model earns its place](#7-how-a-model-earns-its-place)
8. [Folder layout](#8-folder-layout)
9. [Running and testing](#9-running-and-testing)
10. [Retraining from scratch](#10-retraining-from-scratch)
11. [Known limits](#11-known-limits)
12. [Reference links](#12-reference-links)

---

## 1. What the app does

Oral Insight helps a dentist plan a tooth restoration from one intraoral photo.

| Step | Done by | Result |
|---|---|---|
| Find and number the teeth | Tooth detector (AI) + clean-up rules | A box and FDI number for each tooth; uncertain numbers are marked |
| Settle left and right | Small classifier + rules | One layout for the whole photo, or a note that it is uncertain |
| Find missing teeth | Rules | Free numbers with real space between two found teeth |
| Read each tooth | Findings model (AI) | Scores for decay, cavity, crack, filling and crown; a remaining-structure grade |
| Turn scores into findings | Cut-offs and finding rules | Nine findings per tooth, each with a confidence level |
| Plan for one tooth | Treatment rules + recommender (AI) | Restoration, material, reasons, confidence, two alternatives |
| Report | App | A page that can be printed |

It supports a dentist's decision. It does not replace an examination.

There are three versions with the same page, the same models and the same decisions:

- **On a computer** (`web/`): a small web server in Python. The page opens at http://localhost:8000.
- **As a double-click program** (`desktop/`): the same server with its own Python inside, for Windows and Linux. Nothing is installed.
- **As a website** (`web_browser/`): plain files on any web space. The AI runs in the visitor's browser. It is online at
  https://www.oralinsightuol.com.

---

## 2. How a photo becomes a plan

```
photo ──► open_photo(): turn upright, 8-bit colour, limit the size, refuse what is not a photo
  │
  ├─► whole-photo model ──► nine findings (used if no tooth is found)
  │
  ├─► tooth detector (YOLO11, outlines) ──► raw boxes with FDI number and score
  │        ├─► the photo is looked at in two sizes (960 and 640 px) and the boxes are joined
  │        ├─► second_look(): very large teeth → smaller sizes; small mouth → again, enlarged
  │        ├─► little evidence → more sizes and cut-outs; the look with the most evidence is used
  │        ├─► clean_detections(): one box per tooth, double numbers resolved
  │        └─► number_support(): how clearly this number beats the next best one
  │
  ├─► side_view.settle(): was the photo stored reversed? yes / no / uncertain
  │
  ├─► find_gaps(): free numbers with real space between two found teeth
  │
  ├─► for each tooth: close-up ──► findings model ──► scores + structure grade
  │        └─► tooth_findings(): cut-offs ──► nine findings + confidence
  │
  └─► dentist checks the findings, enters three exam results (or asks for an estimate)
           ├─► recommend() ──► plan and reasons
           ├─► recommender.pkl ──► alternatives and second opinion
           └─► plan_confidence() + consistency_notes() ──► confidence and warnings
```

---

## 3. AI modules

### 3.1 Tooth detector — `models/tooth_detector.pt`

| | |
|---|---|
| Role | Finds every tooth and gives it one of 32 FDI numbers |
| Architecture | Ultralytics YOLO11m with segmentation head (`yolo11m-seg`), about 22 million weights, 45 MB |
| Input | The whole photo, at 960 px and again at 640 px; other sizes and cut-outs for difficult photos |
| Output | Boxes with class (FDI number) and score; the outline masks are not used by the app |
| Training data | 6,710 photos: IOP-Compass (902 patients, expert tooth outlines) and Intraoral Tooth Numbering FDI (clinic photos, many with missing teeth) |
| Training | 24 epochs, 960 px, batch 4, AMP, RTX 5050 8 GB |
| Held-out data | IOP-Compass: 43 tune and 48 test patients (215 and 240 photos). Clinic photos: 132 tune and 127 test photos |
| Built by | `training/train_detector_robust.py` |
| Used in | `tooth_pipeline.detector_detections()` |

Three things differ from the detector of version 2:

- **Bad photos.** Half of the training photos are damaged on purpose: strong JPEG compression, blur, noise, dark and
  bright light, colour casts, low resolution (`training/bad_photos.py`).
- **Mirroring with the numbers exchanged.** Half of the photos are mirrored, and every tooth gets the number it has in
  the mirrored mouth (11 becomes 21, 36 becomes 46). Half of the photos of one jaw are turned upside down as in a mouth mirror.
- **One rule for left and right.** The patient's right side is on the left of the picture in all training photos
  (`training/build_one_direction.py`). The helper in 3.6 recognises photos that were stored the other way round.

### 3.2 Findings models — `models/tooth_lesion_model.pt` and `models/tooth_lesion_model_2.pt`

| | |
|---|---|
| Role | Read one tooth close-up: is there caries, a cavity, a crack, a filling, a crown, and how much tooth is left |
| Architecture | First model: DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`), 43 MB. Second model: EfficientNetV2-S (`tf_efficientnetv2_s.in21k_ft_in1k`), 41 MB. Both through timm, with one linear head per finding and a 4-grade head. Stored as 16-bit numbers |
| Input | A 224 px crop of the tooth with a margin, plus the tooth type (anterior / premolar / molar) as three extra inputs. Each crop is also read mirrored, and the two results are averaged |
| Output | Scores from 0 to 1 (`caries`, `cavity`, `crack`, `filling`, `crown`, `crack_visual`, `abrasion`) and four grade probabilities (`High`, `Medium`, `Low`, `Very low`) |
| Training data | Tooth crops from Zenodo, DentalAI and AlphaDent after cleaning; the easy teeth of the unmarked Zenodo photos are thinned to a new third in each epoch |
| Training | `train_lesion_robust.py`: 10 epochs, batch 64, four crops in ten damaged on purpose. The best epoch was chosen on the dev patients |
| Used in | `tooth_pipeline.ensemble_probabilities()` |

Differences from the version before:

- Worn areas, outlined in AlphaDent, are a finding of their own (`abrasion`), and worn teeth without decay count three
  times as much when the model learns what is not decay. The `abrasion` score is not shown in the app.
- The second model also learned from the scores of a larger model (DINOv2 ViT-B/14, 172 MB), which is not in the app
  because of its size and speed (`teacher_scores.py`, `LESION_TEACHER`).
- `tooth_lesion_model.pt` alone supplies the structure grade.

`compare_lesion_models.py` compared all models and all pairs with the two models used before. The select patients
decided (`REPORT.md`, section 4). When `lesion_stacker.pkl` says `ensemble: False`, only the first model is used.

**Crown head refit.** Crowns are labelled in one source only (AlphaDent), so the models called 5.5% of the teeth from
the other sources "crowned". The last layer of the crown score was fitted again with those teeth as assumed crown-free
teeth; now it is 0.4% (select patients). `use_lesion_model.py` does this; both files carry the mark `crown_head_refit: True`.

### 3.3 Finding rules and cut-offs — `models/lesion_stacker.pkl`

| | |
|---|---|
| Role | Turns scores into findings |
| Contents | `cutoffs` (caries 0.87, cavity 0.73, filling 0.77, crown 0.118), `crack_cutoff` (0.47), `grade_from_model`, `ensemble`, and a small logistic model for cusp involvement |
| Built by | `training/use_lesion_model.py` |
| Used in | `tooth_pipeline.tooth_findings()`, `tooth_status()`, `finding_confidence()` |

Each cut-off is the one with the best F1 on the dev patients that flags at most 3% of the teeth free of the finding. For
caries it must also flag at most 3% of the worn teeth without decay. The crown cut-off comes from the select patients.
A stricter cut-off gives fewer false alarms and misses more: `REPORT.md`, section 4, shows both sides.

### 3.4 Statistical recommender — `recommender.pkl`

| | |
|---|---|
| Role | Second opinion on the plan and source of the two alternatives |
| Architecture | Logistic regression (C = 0.1) on the twelve findings, one-hot encoded |
| Output | A probability for each of the eleven restorations; also holds the restoration-to-material table |
| Training data | 1,000 computer-labelled cases + 20 dentist-planned cases |
| Built by | `training/train_recommender.py` |

It does not choose the plan. The plan comes from the written rules in `treatment_rules.py`; the
recommender is trained mostly on computer-made labels, so the rules take precedence.

### 3.5 Whole-photo fallback — `photo_model.pt`

| | |
|---|---|
| Role | Reads the nine findings from the whole photo when no tooth can be found |
| Architecture | DINOv2 ViT-S/14 with one classification head per finding, 87 MB |
| Status | The student's original model. Retrained with the same recipe, it was right more often on held-out photos with computer-made labels (62.0% against 59.6%, mean of the nine findings) but not on the 20 dentist cases (40.1% for both). That is no clear gain, so the original stays. It is weak and only a fallback |
| Built by | `train_photo_model.py` |

### 3.6 Left/right helper — `models/side_view.npz`

| | |
|---|---|
| Role | Says whether a side view was stored mirrored, as clinic cameras with a cheek mirror do |
| Architecture | Logistic regression (C = 0.01) on 1,024 values: the mean and the maximum of the detector's own description of the photo (layer 10, 640 px) |
| Training data | Training patients only: IOP-Compass side and other views, every third clinic photo, 3 damaged copies of each, and 2,802 ordinary photos from DentalAI and AlphaDent |
| Built by | `training/side_view_study.py` |
| Used in | `side_view.settle()`, through `web/engine.py` |

It is asked only when the numbers found show a side view. From 60% on the sides are exchanged. When it is not at least
80% sure that the photo is an ordinary one, the page asks the dentist to check left and right.

---

## 4. Rules that are not AI

These are ordinary, readable code. They are as important as the models.

### 4.1 `tooth_pipeline.py` and `side_view.py`

| Function | Role |
|---|---|
| `detector_detections()` | Runs the detector at two sizes, looks again when needed, and returns the cleaned teeth |
| `join_looks()` | Joins the boxes of several looks at one photo |
| `second_look()` | Decides whether to look again: at smaller sizes when a few teeth fill the photo, or enlarged when the mouth is only a small part of it |
| `evidence()` | How much a set of found teeth can be trusted. Below `LITTLE_EVIDENCE` more sizes and cut-outs are tried, and the set with the most evidence is used |
| `jaws_mixed()`, `one_jaw()`, `stray_jaw()` | A photo of one jaw gets numbers of one jaw only |
| `last_molars()` | Decides between second and third molar at the end of a row, by the free space behind the last tooth (`training/last_molar_study.py`) |
| `clean_detections()` | One box per tooth; a repeated number moves to the free neighbouring number; a weak box is accepted only beside a tooth already found |
| `order_rows()`, `settle_sides()` | Tooth numbers follow the order of the teeth in the row, and one photo has one left/right layout |
| `number_support()` | The best score for the chosen number minus the best score for any other number at the same place. Below `NUMBER_SURE` the page shows the number in amber |
| `find_gaps()` | Offers a missing tooth only where two found teeth stand far enough apart and no tooth, even a faintly seen one, stands in the space |
| `gap_findings()` | Findings for a gap: span and whether the neighbours are restored |
| `swap_side()` | The same tooth on the other side; used by the "Swap left and right" button |
| `side_view.view_of()` | What the photo shows: front, left, right, or one jaw, upright or upside down |
| `side_view.settle()` | Exchanges left and right when the classifier takes a side view for one that was stored reversed (at least 60% certain). Every exchange is shown for checking, and so is a side view that is not at least 80% certain to be an ordinary one |
| `tooth_crop()`, `tooth_type_onehot()` | Prepare one tooth for the findings model |
| `lesion_scores()`, `ensemble_probabilities()` | Run the findings model(s), with a mirrored copy averaged in |
| `tooth_status()` | Sound / Carious / Restored / Crowned from the scores |
| `tooth_findings()` | All nine findings for one tooth, including "Very low" and "Root remnant" |
| `finding_confidence()` | High / Moderate / Low per finding, from the distance to the cut-off |

### 4.2 `treatment_rules.py`

| Function | Role |
|---|---|
| `recommend(findings)` | Returns the restoration and the findings it rests on |
| `estimate_exam(findings)` | Stand-in values for caries depth, pulp status and bite load, guessed from the photo, for the provisional suggestions |
| `consistency_notes(findings)` | Lists findings that contradict each other |
| `plan_confidence(...)` | High / Moderate / Low for the plan, with reasons |

The decision order in `recommend()`:

| Situation | Restoration |
|---|---|
| Missing tooth, free-end gap | Denture |
| Missing tooth, neighbours restored | Dental bridge |
| Missing tooth, neighbours intact | Implant-supported crown |
| Root remnant, or structure Very low / None | Post-and-core with crown |
| Root-filled molar, structure Low | Endocrown |
| Root-filled other tooth, structure Low | Post-and-core with crown |
| Root-filled back tooth | Onlay |
| Structure Low, or already crowned | Crown |
| Cusp involved, or cracked back tooth | Onlay |
| Back tooth, structure Medium, or deep decay under a heavy bite | Inlay |
| Front tooth with an esthetic concern | Veneer |
| Decay with plenty of tooth left | Composite restoration |
| Otherwise | No treatment |

`estimate_exam()` assumes: decay depth follows the structure lost (High → Shallow, Medium → Moderate,
Low or Very low → Deep); the pulp is vital, except in a root remnant; bite load follows the tooth
type (molar High, premolar Moderate, front tooth Low). A plan made from these estimates never gets
High confidence, and gets Low when the pulp status is one of the estimates.

---

## 5. Scripts: role and usage

Run everything from the project folder with the project's Python.

### 5.1 The app on a computer (`web/`)

| File | Role |
|---|---|
| `server.py` | The web server (FastAPI). `python web/server.py --open` also opens the browser |
| `engine.py` | Everything that happens to a photo: opening, finding teeth, findings, plan, report. Loads each model once |
| `static/` | The page: `index.html`, `app.js`, `style.css` |
| `start_app.bat`, `start_app.sh` | Make the Python environment if needed, install what is missing, start the app |
| `check_dependencies.py` | Lists the needed packages and installs the missing ones (`--check` only reports) |

| Request | What it does |
|---|---|
| `GET /` | The page |
| `GET /api/health` | Is the app ready? |
| `POST /api/analyse` | Photo in; teeth, missing teeth, findings and their confidence out |
| `POST /api/estimate` | Best guess for the three exam results |
| `POST /api/plan` | Findings and exam results in; plan, reasons, confidence and alternatives out |
| `POST /api/report` | The printable page |

The server keeps no photo and no result. Each request carries everything it needs, so several people can
use it at the same time.

### 5.2 The website version (`web_browser/`)

| File | Role |
|---|---|
| `export_models.py` | Turns the PyTorch models into ONNX files for the browser. Weights are stored with 16 bits and used with 32, which halves the download |
| `rules.py` | Writes cut-offs, options and small models from the app's own files, so that nothing is typed twice |
| `build_site.py` | Puts the finished website together |
| `try_site.py` | Shows it on this computer |
| `logic.js` | The decisions of `tooth_pipeline.py`, `side_view.py` and `treatment_rules.py` in JavaScript |
| `pixels.js` | Cuts and shrinks photos exactly as the Python version does |
| `worker.js` | Runs the models (ONNX Runtime Web) beside the page, on the graphics card or the processor |
| `local.js`, `sw.js` | Answer the page's requests inside the browser; keep the models for the next visit |

### 5.3 The double-click programs (`desktop/`)

| File | Role |
|---|---|
| `build.sh` | Puts together a portable Python, the packages (PyTorch for the processor) and the app. Runs on Linux and makes both versions |
| `launcher.py` | The small window: starts the server, opens the page, stops the server when it is closed |
| `start_windows.c`, `start_linux.c` | The files that are double-clicked; they only start the launcher |
| `artwork/` | The pictures of the page and the programs: `teeth.py` builds the teeth from formulas, `render.py` lights them in Blender, `pictures.py` makes the logo, icons and the numbered jaw of the start page |
| `compare_builds.py` | Asks the finished programs and the app about the same photos and reports every difference |

### 5.4 Building the data (`training/`)

| Script | Role | Writes |
|---|---|---|
| `common.py` | Shared paths, device, and the patient split functions | — |
| `data_audit.py` | Finds unreadable files, exact duplicates, patients on both sides of a split, label problems | `training_runs/data_audit.json` |
| `build_iop_seg.py` | Detector photos from the official IOP-Compass release, with tooth outlines | `datasets/teeth_iop_seg/` |
| `build_fdi_photos.py` | Second set of numbered photos (Intraoral Tooth Numbering FDI); copies of one photo stay in one part | `datasets/teeth_fdi_photos/` |
| `build_one_direction.py` | Joins both sets and turns reversed side views back, so that one left/right rule holds everywhere | `datasets/teeth_one_direction/` |
| `build_extra_crops.py` | Cuts the DentalAI teeth the first build missed; computes a structure grade from the outlines | `labels_extra.csv`, `labels_remaining_computed.csv` |
| `build_zenodo_negatives.py` | Adds teeth from Zenodo photos with no decay marks as decay-free examples | `labels_zenodo_neg.csv` |
| `build_wear_labels.py` | Marks the AlphaDent close-ups that show wear, so that wear is not learned as decay | `labels_wear.csv` |
| `lesion_data.py` | Loads the table of close-ups, gives each a role, removes leaks and duplicates | — |
| `bad_photos.py` | Photo faults made on purpose, and mirroring with the tooth numbers exchanged | — |

### 5.5 Training and choosing the models (`training/`)

| Script | Role | Usage |
|---|---|---|
| `train_detector_robust.py` | Trains the tooth detector of this version | `python training/train_detector_robust.py yolo11m-seg.pt 960 4 24 NAME` |
| `last_molar_study.py` | Measures the space behind the last molars, for `last_molars()` | `python training/last_molar_study.py BENCH_FOLDER` |
| `number_check_study.py` | Chooses `NUMBER_SURE` on the tune patients | `python training/number_check_study.py BENCH_FOLDER` |
| `side_view_study.py` | Trains and tests the small classifier for reversed side views, on the detector's own description of the photo (`tooth_pipeline.photo_features()`) | `python training/side_view_study.py OUT.npz` |
| `train_lesion_robust.py` | Trains a findings model of this version | `LESION_BACKBONE=<timm name> python training/train_lesion_robust.py 10 64 0 NAME` |
| `teacher_scores.py` | Scores the training close-ups with a large model, so that a small one can learn from it | `python training/teacher_scores.py NAME` |
| `lesion_bench.py` | Findings of a finished app on held-out teeth: normal, worn, damaged photos | `python training/lesion_bench.py APP_FOLDER` |
| `compare_lesion_models.py` | Compares findings models, sets their cut-offs, reports the best | `python training/compare_lesion_models.py NAME NAME …` |
| `use_lesion_model.py` | Puts the chosen findings models into the app with their cut-offs and rules | `python training/use_lesion_model.py COMPARISON.json` |
| `train_recommender.py`, `recommender_study.py` | Train the recommender; compare kinds of recommender | `python training/train_recommender.py` |
| `make_report.py` | Collects the result files into `REPORT.md` | `python training/make_report.py` |

Scripts of the first version, kept because its results are the "before" in `REPORT.md`: `train_detector.py`,
`compare_detectors.py`, `choose_detector.py`, `train_lesion.py`, `evaluate_lesion.py`, `crown_features.py`,
`refit_crown_head.py`, `build_findings.py`.

Environment variables: `ORAL_INSIGHT_DATA` (the data folder), `DETECTOR_WORKERS`, `LESION_BACKBONE`,
`LESION_IMG`, `LESION_WORKERS`, `LESION_TEACHER`.

### 5.6 Tests (`tests/`)

| File | What it checks |
|---|---|
| `test_web_api.py` | Every request, all test photos, unusual file formats, sideways photos, wrong files, several users at once |
| `test_web_page.py` | The page in a real browser: buttons, drop, paste, phone and desktop sizes (needs Playwright and Chromium) |
| `test_held_out_views.py` | Photo to report on held-out photos of every view |
| `test_tooth_findings.py` | Clean-up of the detector's boxes; findings from scores |
| `test_rules_and_gaps.py` | Treatment rules, missing teeth, left/right, exam estimates, plan confidence |
| `test_side_view.py` | Reversed side views and the "uncertain" note |
| `test_device.py` | A graphics card that calculates wrongly is not used |
| `test_browser_logic.py`, `test_browser_pixels.py` | The JavaScript version gives the same answers and the same pixels as the Python version (needs Node.js) |

`python -m unittest discover -s tests` runs them all. Tests whose photos or programs are absent are skipped.

---

## 6. Data: sources and roles

### 6.1 Sources

| Source | Used for | What it has | Size used |
|---|---|---|---|
| IOP-Compass | Tooth detector | Five standard views per patient, expert tooth outlines with FDI numbers | 4,510 training + 455 held-out photos, 993 patients |
| Intraoral Tooth Numbering FDI | Tooth detector | Clinic and mirror photos with numbered teeth, many with missing teeth | 2,222 training + 259 held-out photos |
| Zenodo 14827784 | Lesion model: caries | Intraoral photos with dentists' caries marks | 25,704 marked + 48,645 unmarked training crops |
| DentalAI | Lesion model: caries, cavity, crack, structure grade | Close-up photos with outlines of teeth, caries, cavities, cracks | 14,306 + 5,974 training crops |
| AlphaDent | Lesion model: caries, filling, crown | Photos with outlines including fillings and crowns | 13,346 training crops |
| Project cases | Recommender, rule checks | 1,000 computer-labelled photos + 20 dentist-planned cases | 1,020 |

Which findings each source can teach:

| Finding | Zenodo | DentalAI | AlphaDent |
|---|---|---|---|
| Caries | yes | yes | yes |
| Cavity | no | yes | no |
| Crack | no | yes | no |
| Filling | no | no | yes |
| Crown | no | no | yes |

A tooth from a source that does not label a finding counts as "unknown" for it, not as "absent".
The crown refit is the one deliberate exception.

Training examples with each finding: caries 9,766, cavity 1,398, filling 1,338, crown 360, crack 139.
Structure grades: High 15,923, Medium 878, Low 629, Very low 220.

### 6.2 Roles of the patients

Every split is by patient, never by photo or crop, so no patient's teeth appear on two sides.

**Lesion model**

| Role | Who | Used for |
|---|---|---|
| `train` | Most training patients (107,975 crops) | Fitting the model |
| `dev` | About 8% of the training patients (4,501 crops) | Choosing the best epoch and a new model's cut-offs |
| `select` | Half of the held-out patients (3,095 crops, 156 patients) | Deciding whether a new model replaces the old one |
| `test` | The other half (2,476 crops, 147 patients) | Reported results only; never used for a choice |

**Detector and left/right helper**

| Role | Who | Used for |
|---|---|---|
| train | 902 patients and 2,222 clinic photos | Fitting |
| tune | 43 held-out patients and 132 clinic photos | Choosing the best epoch and every rule and limit |
| test | 48 held-out patients and 127 clinic photos | Reported results only |

The halves are fixed by a hash of the patient name (`common.held_out_part`, `common.is_dev_patient`),
so they are the same on every run.

### 6.3 Cleaning

`training/data_audit.py` and `training/lesion_data.py` found and handled:

- 54 training crops byte-identical to a scored crop: removed from training.
- 54 crops from AlphaDent photos repeated under another patient number, with their twin among the scored patients: removed from training.
- 44 identical crops with contradicting labels: removed.
- 307 exact repeats: kept once.
- Unmarked Zenodo biting-surface photos: left out, because they may simply not have been reviewed.
- No unreadable images, and no patient on both sides of a split.

---

## 7. How a model earns its place

A new model replaces the one in the app only when it does better on patients it was not tuned on.

| Model | Rule | Where |
|---|---|---|
| Detector | Share of teeth found and numbered right on the tune parts, on normal and on damaged photos | `results/tune/`, `REPORT.md` section 1 |
| Findings models | Highest mean average precision on the select patients, 70% on normal and 30% on damaged close-ups; files of at most 100 MB. A pair must beat the best single model by at least 0.01 | `compare_lesion_models.py`, `REPORT.md` section 4 |
| Crown refit | Kept if it at least halves the share of other-source teeth called crowned and loses no more than 0.02 average precision on AlphaDent teeth | `refit_crown_head.py` |
| Left/right helper | Chosen on the tune photos and on internet photos that had already been seen | `REPORT.md`, sections 1 and 7 |
| Status rule | Unchanged from the version before, chosen there on the select patients | `evaluation/status_rule.json` |
| Photo model | Original kept: the retrain was not shown to be better | — |
| Published tooth models | Two that can be downloaded freely were run on the same held-out photos; both numbered far fewer teeth right | `REPORT.md`, section 7 |

The originals are kept under `OralInsight_archive/models/*_original.*`.

---

## 8. Folder layout

```
project folder
├── web/                          the app on a computer: server, engine, page, start files
├── web_browser/                  the website version
├── desktop/                      builds the double-click programs for Windows and Linux
├── tooth_pipeline.py             detection, numbering, gaps, findings
├── side_view.py                  left and right of the whole photo
├── treatment_rules.py            plan rules, exam estimates, confidence
├── train_photo_model.py          whole-photo model
├── photo_model.pt, recommender.pkl
├── models/                       tooth detector, findings model(s), cut-offs, side-view classifier
├── tests/                        automated tests
├── training/                     building data, training, comparing, report
├── evaluation/                   result files behind REPORT.md
├── requirements.txt              packages for using the app
├── requirements-training.txt     more packages for training and tests
├── README.md                     quick start
├── REPORT.md                     measured results
└── DOCUMENTATION.md              this file

OralInsight_archive/              data, needed only for retraining (ORAL_INSIGHT_DATA)
├── data/                         1,020 case photos and dataset.csv
├── datasets/                     photos for the detector, close-ups and label tables for the findings
├── external_data/                raw downloads
├── pretrained/                   starting weights
└── training_runs/                logs, candidate models, result files
```

---

## 9. Running and testing

Starting the app is described in `README.md`. It needs Python 3.12 or newer. An NVIDIA graphics card is used
when there is one and is not required. The app tests the card at the start and uses the processor if the card
calculates wrongly.

**Tests**

    pip install -r requirements-training.txt
    python -m unittest discover -s tests

Set `ORAL_INSIGHT_DATA` to the data folder to include the tests that need its photos.

---

## 10. Retraining from scratch

Needs the data folder, `requirements-training.txt` and an NVIDIA card with 8 GB. One training at a time fits.

    python training/data_audit.py
    python training/build_iop_seg.py
    python training/build_fdi_photos.py
    python training/build_one_direction.py
    python training/train_detector_robust.py yolo11m-seg.pt 960 4 24 robust_yolo11m-seg_960
    python training/side_view_study.py side.npz
    python training/build_extra_crops.py
    python training/build_zenodo_negatives.py
    python training/build_wear_labels.py
    python training/train_lesion_robust.py 10 64 0 lesion_robust_vits
    LESION_BACKBONE=vit_base_patch14_dinov2.lvd142m python training/train_lesion_robust.py 7 32 0 lesion_robust_vitb
    python training/teacher_scores.py lesion_robust_vitb
    LESION_TEACHER=lesion_robust_vitb LESION_BACKBONE=tf_efficientnetv2_s.in21k_ft_in1k python training/train_lesion_robust.py 10 64 0 lesion_student_effnetv2s
    python training/compare_lesion_models.py lesion_robust_vits lesion_robust_vitb lesion_student_effnetv2s --max-mb 100 --out ../results/lesion_comparison.json
    python training/use_lesion_model.py ../results/lesion_comparison.json
    python training/lesion_bench.py . --out ../results/final_lesion.json
    python training/train_recommender.py
    python training/make_report.py

A training that was interrupted goes on from its last finished pass when the same detector command is given again.

---

## 11. Known limits

- **Treatment plan validation.** Only 20 cases were planned by a dentist, and the rules were written
  with them in view. Agreement with them is a consistency check. The other 1,000 labels are computer-made.
- **Missed decay.** About three of ten decayed teeth in the test photos are not called decayed. The cut-off was set to
  avoid false alarms. "Sound" means that nothing clear was seen and not that the tooth is healthy.
- **Worn front teeth** with dark, exposed inner tooth can still be called decayed, as in `01_crown.jpg`.
- **Rare findings.** Cracks (139 training examples, 5 test teeth), crowns, cavities and "Very low"
  structure rest on few examples; their scores move a lot with one or two teeth.
- **Crowns and fillings** are labelled in one source only. A real crown in a photo unlike that
  source's may be missed.
- **Tooth numbers** are least reliable where a tooth is missing and the space has closed, on photos that show
  only one to five teeth, and on lower front teeth photographed from the tongue side, which can be taken for upper
  teeth. When one tooth is skipped, all teeth behind it are one number off. Uncertain numbers are shown in amber, but
  not every wrong number is uncertain.
- **Milk teeth** get the number of the permanent tooth at their place or of a neighbour. The app knows no milk tooth
  numbers (51 to 85), so photos of children need every number checked.
- **Left and right** of a side view cannot always be told from the photo. The page says when it is not sure, and
  "Swap left and right" corrects the whole photo.
- **New photos from the internet** gave clearly fewer right numbers than the test collections (`REPORT.md`, section 5).
- **A photo cannot show** caries depth, pulp status, bite load, or whether the last visible tooth is
  the last tooth. The automatic suggestions assume these and are provisional. Endocrown and Denture
  therefore appear only after the dentist enters the exam results or sets the gap.
- **Structure grades** used for training are computed from annotators' outlines, not given by a dentist.
- **Licence.** IOP-Compass is CC BY-NC-SA 4.0, so the project may only be used non-commercially.

---

## 12. Reference links

### Datasets used

| Dataset | Link | Licence |
|---|---|---|
| IOP-Compass | https://ditto.ing.unimore.it/iop-compass/ | CC BY-NC-SA 4.0 |
| Annotated intraoral image dataset for dental caries detection | https://zenodo.org/records/14827784 | CC BY 4.0 |
| Intraoral Tooth Numbering FDI (Roboflow) | https://huggingface.co/datasets/Frallex/FDI_Intraoral | CC BY 4.0 |
| DentalAI (Dataset Ninja) | https://datasetninja.com/dentalai | CC BY 4.0 |
| AlphaDent | https://github.com/ZFTurbo/AlphaDent — paper: https://arxiv.org/abs/2507.22512 | Apache 2.0 |

Citation instructions for IOP-Compass: https://ditto.ing.unimore.it/iop-compass/cite/

### Models and libraries

| What | Link |
|---|---|
| Ultralytics YOLO11 | https://docs.ultralytics.com/models/yolo11/ |
| Ultralytics segmentation task | https://docs.ultralytics.com/tasks/segment/ |
| TLNM, tooth numbering (tested, not used) | https://github.com/h4ppy0wl/teeth_localization_and_numbering |
| FDI_Intraoral, tooth numbering (tested, not used) | https://huggingface.co/Frallex/FDI_Intraoral |
| EfficientNetV2-S (weights) | https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k |
| EfficientNetV2 (paper) | https://arxiv.org/abs/2104.00298 |
| DINOv2 (paper) | https://arxiv.org/abs/2304.07193 |
| DINOv2 (code) | https://github.com/facebookresearch/dinov2 |
| timm (PyTorch Image Models) | https://github.com/huggingface/pytorch-image-models |
| PyTorch | https://pytorch.org/ |
| scikit-learn logistic regression | https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression |
| FastAPI | https://fastapi.tiangolo.com/ |
| ONNX Runtime Web | https://onnxruntime.ai/docs/tutorials/web/ |

### Background

| What | Link |
|---|---|
| FDI tooth numbering | https://en.wikipedia.org/wiki/FDI_World_Dental_Federation_notation |
| Average precision and AUROC | https://scikit-learn.org/stable/modules/model_evaluation.html |
| Creative Commons BY-NC-SA 4.0 | https://creativecommons.org/licenses/by-nc-sa/4.0/ |
