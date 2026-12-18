# Oral Insight

<img src="web/static/logo.png" width="96" alt="Oral Insight"> &nbsp; <img src="web/static/university_of_lahore.png" width="250" alt="The University of Lahore">

Project prepared by **Faizan Danish**, The University of Lahore.

Oral Insight is a student project. It helps a dentist plan a tooth restoration from one photo of the mouth:
open a photo, choose a tooth, check the findings, add three exam results, and get a treatment plan with its
reasons, a confidence level and a printable report.

It supports a decision and does not replace an examination. It is not a medical device and may only be used
non-commercially (see *Data and licences*).

It also runs as a website: https://www.oralinsightuol.com

## Run it on your own computer

This folder holds the source code. There are also double-click programs for Windows and Linux that need no Python and no
internet; `desktop/` builds them.

No graphics card is needed. You need Python 3.12 or newer; the first start also needs the internet, because
the missing packages are installed then. After that everything runs on your computer, and no photo leaves it.

| System | Start it with |
|---|---|
| Windows | double-click `START_HERE.bat` (it calls `web/start_app.bat`) |
| Linux | `./START_HERE.sh` (it calls `web/start_app.sh`) |

The browser opens http://localhost:8000. Close the window, or press Ctrl+C in it, to stop the app.

By hand, on any system:

    python -m venv .venv
    .venv/bin/pip install -r requirements.txt          # Windows: .venv\Scripts\pip
    .venv/bin/python web/server.py --open              # Windows: .venv\Scripts\python

**Without a graphics card.** Nothing has to be set: the app uses the processor by itself. This smaller PyTorch is
enough and saves a large download; install it in the new environment before the other packages:

    .venv/bin/pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu

The start files on Linux do this by themselves when the computer has no NVIDIA card.

**With an NVIDIA card** the app uses it by itself, after a short test that the card calculates correctly.

**From GitHub:** press **Code > Download ZIP** (or use `git clone`). The model files are ordinary files in the
repository, so the download holds everything. Then start `START_HERE.bat` (Windows) or `./START_HERE.sh` (Linux).

## Use it

1. **Photo.** Choose, drop or paste a clear photo that shows several teeth (JPG or PNG, not an X-ray).
2. **Tooth.** Every tooth found is outlined with its FDI number. Choose one in the photo or with the buttons.
   A grey box with "?" is a missing tooth and can be chosen too. An amber number is uncertain: please check it.
3. **Left and right.** A photo taken in a mouth mirror can show the mouth reversed. The app recognises many such
   photos by itself and says so when it is not certain. **Swap left and right** corrects all numbers at once.
4. **Findings.** Nine findings are filled in for the chosen tooth. Each can be changed.
5. **Exam results.** Enter caries depth, pulp status and bite load; they need an exam or an X-ray.
   **Estimate from the photo** fills in a best guess, and the plan is then marked as estimated.
6. **Plan.** The restoration, the material, the reasons, the confidence, contradictions between findings, and
   two alternatives. **Download report** saves a page that can be printed.

## How it works

| Step | What does it |
|---|---|
| Find and number the teeth | A YOLO11 detector (`models/tooth_detector.pt`). `tooth_pipeline.py` then keeps one box for each tooth and settles double or contradicting numbers. |
| Left and right | `side_view.py` decides for the whole photo whether it was stored reversed, or that this is uncertain. |
| Read each tooth | The findings model looks at a close-up of each tooth: decay, cavity, crack, filling, crown, and how much of the tooth is left. |
| Missing teeth | A free number with real space between two found teeth is offered as a missing tooth. |
| Treatment plan | `treatment_rules.py` holds written clinical rules. They are not AI, and every plan names its reasons. `recommender.pkl` adds the alternatives. |
| No tooth found | `photo_model.pt` reads the findings from the whole photo instead. |

`DOCUMENTATION.md` explains every part and script. `REPORT.md` holds the measured results, including the attempts that failed.

## Requests of the web server

The page talks to the server through these requests; other programs can use them too. The server keeps no photo and no result.

| Request | What it does |
|---|---|
| `GET /api/health` | Says whether the app is ready |
| `POST /api/analyse` | Photo in; teeth with numbers and boxes, missing teeth, findings and their confidence out |
| `POST /api/estimate` | Best guess for caries depth, pulp status and bite load |
| `POST /api/plan` | Findings and exam results in; plan, reasons, confidence and alternatives out |
| `POST /api/report` | The printable report |

A file that cannot be used gets an answer with a 4xx code and one sentence in `error`.

## Folders

| Folder or file | What it is |
|---|---|
| `web/` | The app: `server.py` (web server), `engine.py` (what happens to a photo), `static/` (the page), start files |
| `web_browser/` | The website version: the same app, with the AI running in the visitor's own browser |
| `website/` | The built files that are live on https://www.oralinsightuol.com |
| `desktop/` | Builds the double-click programs for Windows and Linux |
| `models/`, `photo_model.pt`, `recommender.pkl` | The trained models |
| `tooth_pipeline.py`, `side_view.py`, `treatment_rules.py`, `train_photo_model.py` | Teeth, left and right, plan rules, whole-photo model |
| `training/` | Building the data, training, comparing old with new |
| `evaluation/` | Result files behind `REPORT.md` |
| `tests/` | Automated tests |

## Put it on a website

The website version needs no Python on the server. It is a folder of plain files, and the AI runs in the
visitor's browser, so photos are never uploaded.

    python web_browser/build_site.py site --ort FOLDER_OF_ONNXRUNTIME_WEB
    python web_browser/try_site.py site 8080          # try it locally first

Upload the contents of `site/` to a web space with HTTPS. The first photo downloads the models (about 133 MB); the browser
keeps them for later visits.

## Test it

    pip install -r requirements-training.txt
    python -m unittest discover -s tests

Tests that need the photo collection are skipped when it is not there; `ORAL_INSIGHT_DATA` names its folder.

## Train it again

This is not needed to use the app. Training needs an NVIDIA graphics card with 8 GB, the photo collection and more packages:

    python -m venv .venv
    .venv/bin/pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
    .venv/bin/pip install -r requirements-training.txt
    export ORAL_INSIGHT_DATA=/path/to/OralInsight_archive

The photos are not part of this repository; *Data and licences* says where they come from. `DOCUMENTATION.md`,
section 10, lists the scripts in their order.

## Limits

- It was trained on certain photo collections. On photos that look very different it makes more mistakes.
- A side view or a single jaw does not always show whether the picture is reversed. The app then says so.
- About three of ten decayed teeth in the test photos were not called decayed. "Sound" means that nothing clear was
  seen and not that the tooth is healthy.
- Tooth numbers are least reliable where a tooth is missing and the space has closed, on photos of only a few teeth, and
  on lower front teeth photographed from the tongue side. When one tooth is skipped, those behind it are one number off.
- Amber marks most uncertain numbers, but not every wrong one. Check every number before you use a plan.
- Milk teeth have numbers of their own (51 to 85), which the app does not know.
- On 95 photos from the internet that the app had never seen, clearly fewer numbers were right than on the test
  collections. `REPORT.md`, section 5, has the numbers.
- A missing last tooth cannot be told from a tooth outside the photo.
- Caries depth, pulp status and bite load cannot be seen in a photo. Estimated values are only a starting point.
- The plan rules were written with the 20 dentist-planned cases in view. Agreement with those cases is a
  consistency check and not an independent test.

## Data and licences

| Used for | Source | Licence |
|---|---|---|
| Tooth numbers, outlines | IOP-Compass, University of Modena and Reggio Emilia, https://ditto.ing.unimore.it/iop-compass/ | CC BY-NC-SA 4.0 |
| Tooth numbers, clinic photos | Intraoral Tooth Numbering FDI (Roboflow), https://huggingface.co/datasets/Frallex/FDI_Intraoral | CC BY 4.0 |
| Decay, cavities | Annotated intraoral image dataset, https://zenodo.org/records/14827784 | CC BY 4.0 |
| Decay, cavities, cracks | DentalAI, https://datasetninja.com/dentalai | CC BY 4.0 |
| Decay, fillings, crowns, worn teeth | AlphaDent, https://github.com/ZFTurbo/AlphaDent | Apache 2.0 |
| Detector, starting weights | Ultralytics YOLO11, https://github.com/ultralytics/ultralytics | AGPL-3.0 |
| Findings model 1 and whole-photo model, starting weights | DINOv2, https://github.com/facebookresearch/dinov2, through timm | Apache 2.0 |
| Findings model 2, starting weights | EfficientNetV2-S, https://huggingface.co/timm/tf_efficientnetv2_s.in21k_ft_in1k | Apache 2.0 |

The code is under the GNU Affero General Public License 3.0 (`LICENSE`), because it is built on Ultralytics YOLO11.

The logo belongs to The University of Lahore and is not covered by these licences.

Because of IOP-Compass the models may only be used non-commercially and shared under the same terms. Because of
Ultralytics, whoever offers the app to others must also offer its source code.
