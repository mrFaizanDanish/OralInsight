# Oral Insight: results

"Before" is version 2 of the project (folder `OralInsight_v2`), "after" is this version. Both were measured with the
same scripts on the same photographs. Every number below is read from the files in `evaluation/`.

## How it was measured

- All photographs of one patient stay in one part. **Tune** and **select** patients were used to choose models and
  settings. **Test** patients were used only for the numbers in this report.
- A tooth counts as *found* when a box overlaps the labelled tooth by at least half (IoU 0.5), and as *numbered right*
  when it also has the right FDI number. Teeth that were not found count as wrong.
- The damaged photographs are the same test photographs with a fault added by the script.

## 1. Teeth and their numbers

### IOP-Compass, all test photographs

| Photographs | Teeth | Found, before | Found, after | Numbered right, before | Numbered right, after |
| --- | --- | --- | --- | --- | --- |
| Normal | 4208 | 98.98% | 99.14% | 93.61% | **92.3%** |

### IOP-Compass, every second test photograph, damaged on purpose

| Photographs | Teeth | Found, before | Found, after | Numbered right, before | Numbered right, after |
| --- | --- | --- | --- | --- | --- |
| Normal | 2057 | 99.08% | 99.08% | 91.54% | **91.01%** |
| JPEG, quality 30 | 2057 | 95.62% | 98.83% | 86.78% | **90.23%** |
| JPEG, quality 10 | 2057 | 0.19% | 96.99% | 0.1% | **88.09%** |
| JPEG, quality 5 | 2057 | 0.0% | 92.85% | 0.0% | **83.47%** |
| Small chat picture | 2057 | 0.0% | 91.01% | 0.0% | **77.3%** |
| Blurred | 2057 | 92.71% | 98.69% | 80.75% | **89.74%** |
| Strongly blurred | 2057 | 78.32% | 97.81% | 62.37% | **88.14%** |
| Noise | 2057 | 10.7% | 89.6% | 7.15% | **79.34%** |
| Dark | 2057 | 98.74% | 99.08% | 91.25% | **91.74%** |
| Too bright | 2057 | 96.84% | 98.69% | 88.82% | **88.87%** |
| Low contrast | 2057 | 98.88% | 99.03% | 90.86% | **90.76%** |
| Yellow light | 2057 | 98.1% | 98.93% | 89.5% | **90.28%** |
| Blue light | 2057 | 97.23% | 98.98% | 86.63% | **90.76%** |
| Low resolution | 2057 | 97.72% | 99.03% | 88.67% | **90.52%** |
| Poor phone photo | 2057 | 38.21% | 97.18% | 28.97% | **87.46%** |

### Clinic photographs (FDI set), test part

| Photographs | Teeth | Found, before | Found, after | Numbered right, before | Numbered right, after |
| --- | --- | --- | --- | --- | --- |
| Normal | 2104 | 50.67% | 91.4% | 25.76% | **83.98%** |
| JPEG, quality 30 | 2104 | 40.92% | 91.78% | 17.82% | **85.12%** |
| JPEG, quality 10 | 2104 | 0.1% | 92.82% | 0.05% | **85.27%** |
| JPEG, quality 5 | 2104 | 0.1% | 85.65% | 0.1% | **74.19%** |
| Small chat picture | 2104 | 0.05% | 90.92% | 0.0% | **82.65%** |
| Blurred | 2104 | 29.61% | 91.06% | 14.73% | **83.89%** |
| Strongly blurred | 2104 | 17.82% | 88.64% | 6.51% | **80.13%** |
| Noise | 2104 | 4.18% | 80.8% | 2.52% | **64.59%** |
| Dark | 2104 | 51.52% | 90.35% | 25.24% | **83.6%** |
| Too bright | 2104 | 35.36% | 89.88% | 17.11% | **82.27%** |
| Low contrast | 2104 | 52.0% | 85.88% | 27.42% | **80.18%** |
| Yellow light | 2104 | 44.63% | 90.49% | 20.82% | **83.94%** |
| Blue light | 2104 | 34.7% | 91.78% | 19.25% | **84.32%** |
| Low resolution | 2104 | 35.93% | 91.06% | 18.35% | **84.22%** |
| Poor phone photo | 2104 | 7.75% | 91.78% | 1.38% | **84.7%** |

### Left and right

| All test photographs of IOP-Compass, undamaged | Numbered right | Right tooth, wrong side | One number off | Box without a tooth | Missed gaps | Wrongly shown gaps |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 93.61% | 5 | 214 | 70 | 6 | 10 |
| After, the app decides about left and right | 92.3% | 60 | 219 | 80 | 6 | 13 |
| After, left and right given | 93.77% | 6 | 214 | 73 | 6 | 9 |

These photographs were taken under fixed conditions, and side views are stored reversed. Version 2 was trained on such
pictures and simply expects them. The new app also has to handle ordinary photographs, so it decides for each side view
whether it is reversed. Where it decides wrongly, all teeth of that photograph count as wrong. The app shows a note when
it is not sure, and the button "Swap left and right" corrects the whole photograph at once.

## 2. Missing teeth

| Test photographs | Real gaps | Missed, before | Missed, after | Wrongly shown, before | Wrongly shown, after |
| --- | --- | --- | --- | --- | --- |
| IOP-Compass, all test photographs | 16 | 6 | 6 | 10 | 13 |
| Clinic photographs (FDI set), test part | 8 | 7 | 2 | 30 | 9 |

There are few real gaps in the test photographs, so these counts change a lot with one or two teeth.

## 3. Photographs taken from far away or very near

| Test photographs | Framing | Photographs | Found, before | Found, after | Numbered right, before | Numbered right, after |
| --- | --- | --- | --- | --- | --- | --- |
| IOP-Compass | as taken | 240 | 98.98 % | 99.19 % | 93.61 % | 93.77 % |
| IOP-Compass | from far away (a third of the size) | 240 | 91.9 % | 99.05 % | 80.23 % | 93.46 % |
| IOP-Compass | very near (about four teeth wide) | 240 | 87.24 % | 99.06 % | 69.53 % | 90.24 % |
| Clinic photographs | as taken | 127 | 50.57 % | 91.4 % | 25.81 % | 83.98 % |
| Clinic photographs | from far away (a third of the size) | 127 | 27.95 % | 82.13 % | 12.74 % | 77.09 % |
| Clinic photographs | very near (about four teeth wide) | 127 | 39.72 % | 84.35 % | 13.46 % | 76.04 % |

Far and near pictures were made from the labelled photographs by a separate test script that is not part of this repository. The side views of IOP-Compass were given to each version the way round it was trained for, so this table does not test the decision about left and right.

## 4. Findings

| Models | Size in the app | Score on the select patients |
| --- | --- | --- |
| Version 2 (two DINOv2-S) | 173.2 MB | 0.7281 |
| DINOv2-S | 43.3 MB | 0.7097 |
| DINOv2-B | 171.5 MB | 0.7373 |
| ConvNeXtV2-Nano | 30.0 MB | 0.7335 |
| EfficientNetV2-S | 40.8 MB | 0.7449 |
| DINOv2-S + DINOv2-B | 214.8 MB | 0.7411 |
| DINOv2-S + ConvNeXtV2-Nano | 73.3 MB | 0.7475 |
| DINOv2-S + EfficientNetV2-S | 84.1 MB | **0.7603** |
| DINOv2-B + ConvNeXtV2-Nano | 201.5 MB | 0.7476 |
| DINOv2-B + EfficientNetV2-S | 212.3 MB | 0.7666 |
| ConvNeXtV2-Nano + EfficientNetV2-S | 70.8 MB | 0.7565 |

The score is the mean average precision, 70% on normal and 30% on damaged close-ups. Chosen among the models with files of at most 100 MB: **DINOv2-S + EfficientNetV2-S**.

Test patients, before → after:

| Finding | Teeth with it | Sensitivity | Specificity | Precision | AUROC |
| --- | --- | --- | --- | --- | --- |
| Decay | 358 | 0.804 → 0.698 | 0.956 → 0.972 | 0.756 → 0.809 | 0.965 → 0.96 |
| Cavity | 21 | 0.524 → 0.476 | 0.985 → 0.989 | 0.478 → 0.526 | 0.947 → 0.96 |
| Crack | 5 | 0.4 → 0.4 | 0.999 → 0.994 | 0.667 → 0.286 | 0.946 → 0.947 |
| Filling | 51 | 0.765 → 0.647 | 0.961 → 0.983 | 0.629 → 0.767 | 0.968 → 0.975 |
| Crown | 9 | 0.889 → 0.667 | 0.987 → 0.989 | 0.5 → 0.462 | 0.964 → 0.943 |

|  | Teeth | Before | After |
| --- | --- | --- | --- |
| Status of the tooth right | 638 | 85.7% | 83.9% |
| Worn teeth without decay, wrongly called decayed | 162 | 5.6% | 1.2% |
| All teeth without decay, wrongly called decayed | 2118 | 4.3% | 2.8% |

| Remaining tooth structure, four grades | Teeth | Exactly right, before | after | Balanced accuracy, before | after |
| --- | --- | --- | --- | --- | --- |
| Graded by hand | 16 | 75.0% | 62.5% | 0.523 | 0.409 |
| Grade computed from outlines | 662 | 96.7% | 96.7% | 0.59 | 0.6 |

On damaged close-ups:

| Close-ups | Mean AUROC | Decay: sensitivity | Decay: specificity |
| --- | --- | --- | --- |
| Normal | 0.958 → 0.957 | 0.804 → 0.698 | 0.956 → 0.972 |
| JPEG, quality 12 | 0.9478 → 0.9342 | 0.665 → 0.723 | 0.977 → 0.97 |
| Blurred | 0.9112 → 0.94 | 0.536 → 0.656 | 0.985 → 0.976 |
| Noise | 0.9342 → 0.9282 | 0.64 → 0.668 | 0.981 → 0.973 |
| Dark | 0.9416 → 0.9538 | 0.763 → 0.707 | 0.954 → 0.972 |
| Yellow light | 0.9638 → 0.9544 | 0.799 → 0.712 | 0.955 → 0.965 |
| Low resolution | 0.9402 → 0.9484 | 0.67 → 0.676 | 0.971 → 0.975 |

What this means: the new models call fewer healthy and worn teeth decayed, and a tooth they call decayed more often is.
In return they miss more decayed teeth on normal close-ups, because the cut-off is stricter. The models themselves are
not clearly better than before: their AUROC is the same on normal close-ups, a little higher on blurred, dark and
low-resolution ones, and a little lower on compressed, noisy and yellow ones. The gain is the lower number of false
alarms, less decay missed on blurred, noisy and compressed close-ups, and files of half the size.

Cracks, crowns and cavities rest on few teeth. No collection used here labels stains, so stained teeth could only be
judged through worn teeth and by eye.

### The photo 01_crown.jpg

| Tooth, after (left to right in the photo) | Number before | Finding before | Finding after |
| --- | --- | --- | --- |
| 47 | 37 | crowned | crowned |
| 46 | 36 | crowned | crowned |
| 45 | 35 | filled | sound |
| 44 | 34 | decayed | sound |
| 43 | 33 | sound | sound |
| 42 | 32 | decayed | sound |
| 41 | 31 | decayed | decayed |
| 31 | 41 | decayed | decayed |
| 32 | 42 | decayed | decayed |
| 33 | 43 | sound | sound |
| 34 | 44 | decayed | sound |
| 37 | 47 | decayed | decayed |

Teeth called decayed: 7 before, 4 after. Missing teeth: 45, 46 before, 35, 36 after. The photo was taken in a mouth mirror, as the mirror edge and the real teeth below it show, so version 2 had left and right exchanged. Three of the four teeth still called decayed are lower front teeth (31, 32, 41) that look strongly worn rather than decayed. No dentist has examined this photo for the project, so the table shows a change and not an accuracy.

### All sample photos

| Photo | Teeth, before | Teeth, after | Missing, before | Missing, after | Decayed, before | Decayed, after |
| --- | --- | --- | --- | --- | --- | --- |
| 01_crown.jpg | 12 | 12 | 45, 46 | 35, 36 | 7 | 4 |
| 02_filling.jpg | 13 | 14 | none | none | 3 | 4 |
| 03_decay.jpg | 28 | 28 | none | none | 3 | 1 |
| 04_decay_and_filling.jpg | 12 | 14 | none | none | 1 | 1 |
| 05_front_view.jpg | 25 | 25 | none | none | 0 | 0 |
| 06_left_side.jpg | 20 | 20 | none | none | 0 | 0 |
| 07_right_side.jpg | 12 | 13 | 15 | 15 | 0 | 0 |
| 08_upper_teeth_from_below.jpg | 14 | 14 | none | none | 6 | 2 |
| 09_lower_teeth_from_above.jpg | 14 | 14 | none | none | 2 | 1 |
| 10_case_retractors_frontal.jpg | 27 | 26 | none | none | 0 | 0 |
| 11_case_no_retractors_frontal.jpg | 21 | 22 | none | none | 0 | 0 |
| 12_case_retractors_left_lateral.jpg | 15 | 15 | none | none | 1 | 0 |
| 13_case_retractors_maxillary_occlusal.jpg | 12 | 13 | none | none | 1 | 1 |
| 14_case_retractors_mandibular.jpg | 14 | 14 | none | none | 5 | 5 |

These photos have no dentist's labels. The table shows what changed and not what is right.

## 5. New photographs from the internet

| Photographs | Photos | Visible teeth | Found, before → after | Numbered right, before → after | Wrong number, after | Left and right exchanged, after | Box without a tooth, after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Adult teeth | 80 | 1045 | 60.8 % → 91.0 % | 35.9 % → 75.3 % | 130, 104 of them marked as uncertain | 34 | 24 |
| Milk teeth or both kinds | 15 | 181 | 69.1 % → 94.5 % | 40.9 % → 49.7 % | 81, 53 of them marked as uncertain | 0 | 0 |
| All | 95 | 1226 | 62.0 % → 91.5 % | 36.6 % → 71.5 % | 211, 157 of them marked as uncertain | 34 | 24 |

95 photographs from Wikimedia Commons, chosen from 165 downloaded ones before the app had seen any of them, and run once. No rule and no model was changed afterwards. None of them is in the training data (compared with 20,877 training pictures). The teeth were judged by eye on enlarged pictures, not by a dentist, so single teeth may be judged wrongly; 33 teeth whose number cannot be told from the photograph are left out. Adult photographs and photographs with milk teeth are counted apart: the app knows no milk tooth numbers, and a milk tooth counted as right when it got the number of the permanent tooth at its place. The old app was compared with the same readings; teeth that only the old app found are not credited to it (it drew 49 boxes at other places), so its share could be up to 4 points higher. "Left and right exchanged" are two side photographs; the app asked for a check of the sides in both. Of 9 missing teeth offered, 2 were right and 7 wrong; at least 5 visible gaps were not offered. 20 photographs had no fault and 18 had one or two. Two photographs of a mouth from the side gave no tooth at all. The usual faults: one tooth skipped, so that all teeth behind it are one number off; lower front teeth photographed from the tongue side called upper teeth; the second jaw overlooked when one jaw fills the photograph; photographs of one or two teeth alone. Another 66 internet photographs were looked at while the rules were made. They are not counted here, because the rules were made with them in view.

## 6. Speed and memory without a graphics card

| Measured | Result | Limit in the task |
| --- | --- | --- |
| One photo, middle value | 2.9 s | 15 s |
| One photo, slowest | 5.0 s (28 teeth) | 15 s |
| Photos over 15 s | 0 of 69 | 0 |
| Start of the app until all models are loaded | 6.1 s |  |
| Largest memory use | 2.11 GB | 3 GB |
| Largest model file | 86.6 MB (photo_model.pt) | 100 MB |

AMD Ryzen 5 7600 limited to four of its six cores, no graphics card, 69 photos, whole analysis from the file to the findings of every tooth. An older processor is slower. Files: tooth_detector.pt 45.3 MB, tooth_lesion_model.pt 43.3 MB, tooth_lesion_model_2.pt 40.9 MB, photo_model.pt 86.6 MB.

## 7. What was tried and not used

| What was tried | Result (tune patients) | Decision |
| --- | --- | --- |
| Detector looks once at 960 pixels | Right numbers on damaged clinic photos 76.6 %, against about 81 % with two looks | Two looks (640 and 960) joined |
| Detector looks at smaller sizes for photos stored small (512 and 360 pixels) | Never better than 640 and 960: 95.3 % against 95.5 % (IOP, 512 pixels), 80.4 % against 81.2 % (clinic) | Not used |
| Detector looks at 1280 instead of 960 pixels | Normal photos 95.82 % in both (IOP), 79.2 % against 80.5 % (clinic); strongly compressed photos 90.1 % against 92.8 % (IOP), 84.5 % against 83.6 % (clinic). The detector was trained at 960 pixels | 960 stays; it is also faster |
| The whole-photo model says whether the upper or the lower jaw is shown | Right on 69 of 86 IOP photos and on 34 of 89 clinic photos | Not used; the detector's own numbers decide |
| Every single tooth with a number of the other jaw gets the number of its neighbours | Right numbers fell from 96.18 % to 95.94 % (IOP), missed gaps rose from 3 to 6 of 11 | Only in photos that show one jaw |
| A missing tooth is offered only when the centres are 1.6 tooth widths apart | Missed 4 of 11 real gaps on clean IOP photos; 1.5 misses 3, with one more false gap | 1.5 |
| Left and right decided from the features of the whole-photo model | 1 to 3 of 86 reversed tune photos stayed on the wrong side, and direct photos of smiling mouths from the internet were turned round | Replaced by the detector's own description of the photo: 0 of 86 wrong, and the direct smiling photos stay as they are |
| The left/right helper trained on clean photos only | On small, strongly compressed copies of the tune photos only 51.5 % right numbers: many side photos stayed on the wrong side | Trained again with damaged copies and 2,802 ordinary photos: 81.1 % |
| A cavity score on a strongly worn tooth without signs of decay does not count as decay | Would change 5 of 7,596 teeth of the dev and select patients (none labelled as decayed) and 3 of 2,476 test teeth, of which 2 are labelled as a cavity | Not used: too few examples, and wrong for 2 of the 3 |

All trials were judged on the tune patients and on internet photos already seen. The detector and the rules for the numbers were not changed after the first run on the test patients, but the left/right helper was changed three times. The clean test photos were therefore run four times: 92.30 %, 92.80 %, 91.80 % and again 92.30 % right numbers. The last run counts. The second change was made after weak results on small compressed photos had been seen in the tune and in the test patients, so the test numbers for such photos are not fully independent.


### Published models for tooth numbers

| Model | Licence | Teeth found | Numbered right | Used |
| --- | --- | --- | --- | --- |
| Version 2 of this project | - | 98.98% | 93.61% | replaced |
| This version | - | 99.14% | 92.3% | **yes** |
| [TLNM](https://github.com/h4ppy0wl/teeth_localization_and_numbering), Mask R-CNN, University of Oulu | MIT | 71.53% | 58.79% | no |
| [FDI_Intraoral](https://huggingface.co/Frallex/FDI_Intraoral), YOLO26x | none given; the file names AGPL-3.0 | 77.9% | 31.96% | no |
| [SegmentAnyTooth](https://github.com/thangngoc89/SegmentAnyTooth) | weights only with a signed form | not tested | not tested | no |
| [IOP-Compass](https://github.com/AImageLab-zip/IOP-Compass), Mask R-CNN | weights only on request | not tested | not tested | no |
| [Tooth-level caries pipeline](https://github.com/leoaranguiz/tooth-level-caries-pipeline), SegFormer | weights not published | not tested | not tested | no |

All were run on the same 240 undamaged test photographs of IOP-Compass, with the same scoring. The published models were tried on the photographs as stored and with the side views turned round, with and without the rules of version 2 (the YOLO model only with them); the better way on the tune patients is shown. TLNM knows no wisdom teeth, which are 48 of the 4208 labelled teeth. Both models were made from other photographs than IOP-Compass, which makes this test harder for them. FDI_Intraoral was not tested on the clinic photographs, because it comes from that same collection and may have been trained on them.

## 8. What these results do not show

- They were measured on photograph collections and not in a clinic.
- The treatment plans were not validated. The rules were written with the 20 dentist-planned cases in view.
- The internet photographs were judged by eye and not by a dentist.
