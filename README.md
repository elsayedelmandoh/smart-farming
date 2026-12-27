# Smart Farming

The computer-vision half of "Smart farming (zero pesticides and free electricity)", ADC 2023 project 359, built as software that actually runs.

The 2023 entry was a proposal, a Canva deck and a video: a camera finds a pest, a laser kills it instead of pesticide, and the agricultural waste that used to be burned makes electricity. This repository takes the part that can be built and measured on a laptop, builds it, and reports what it does and what it does not do.

The short version of what it does: **it finds and names the insects, it works out the angles the laser has to move to, and it refuses to be trusted with a laser yet.** The measurements below are why.

Demo: [the recorded run on Hugging Face](https://huggingface.co/spaces/elsayedelmandoh/smart-farming), which shows the six frames with the pipeline's decisions and the charts below. It is a static page built from these results, not a model running on the Space. The demo video is on YouTube: [smart-farming - the app on a real frame, and what the measurements say](https://youtu.be/YWKyzt0suXI).

## Table of Contents
* [Overview](#overview)
* [Key Features](#key-features)
* [How it works](#how-it-works)
* [The app](#the-app)
* [The command line](#the-command-line)
* [The dataset](#the-dataset)
* [Results](#results)
  - [1. Classification on held-out photos](#1-classification-on-held-out-photos)
  - [2. Six real frames, at close range](#2-six-real-frames-at-close-range)
  - [3. What happens at field size](#3-what-happens-at-field-size)
  - [4. The fire threshold](#4-the-fire-threshold)
  - [5. The optics arithmetic](#5-the-optics-arithmetic)
* [What it does not do](#what-it-does-not-do)
* [What would make it real](#what-would-make-it-real)
* [Setup](#setup)
* [Project structure](#project-structure)
* [Running it](#running-it)
* [Testing](#testing)
* [Contributing](#contributing)
* [License](#license)
* [Attribution](#attribution)
* [Author](#author)

## Overview
* **Problem:** the 2023 idea is two claims in one: kill pests with a laser instead of pesticide, and burn the agricultural waste that used to be burned in the field to make electricity. Neither claim can be settled by a proposal, and the part that decides whether the idea works at all is the vision: can a camera on a moving head find a 5 mm aphid on a leaf, name it, and tell a pest from a bee?
* **Goal:** build that part as software that runs on a CPU, measure it honestly, and let the numbers say where the idea stands instead of the deck.
* **Solution:** centre-surround saliency proposals decide where the classifier may look; a frozen ImageNet ResNet-18 embedding with a logistic-regression head names nine classes, four of them pests and four insects that must not be hit; the pest probability against a threshold decides fire or hold; and pinhole camera geometry turns a pixel into the pan and tilt angles a head would need, with the aim error budget worked out in millimetres.
* **Results:** on 230 held-out photos the classifier reaches **0.678 accuracy and 0.661 macro-F1** (majority class 0.235) with a **0.926 pest-versus-non-target AUC**; at field scale, where the insect is 24 to 96 pixels wide, the pipeline is at chance and fires at an empty leaf about as often as at a pest; at the 0.5 threshold it fires on **0.94 of the frames that hold only an insect to protect**. The head side is comfortable by comparison: 236 targets per minute and 2.82 mm rss of aim error at 0.62 m.
* **Status:** the pipeline, the geometry, the scheduler, the CLI, the Gradio app, the evaluation, the threshold sweep and the demo video are built and run. Every number in this README comes from `results/report.md`, which `scripts/report.py` generates from the JSON of the run that produced it, and every chart comes from `scripts/figures.py` reading the same JSON.

## Key Features
* **Nine-class insect classifier** on a frozen ResNet-18 embedding, no fine-tuning and no GPU, at 512 dimensions per crop.
* **An honest baseline beside it:** HOG, LBP and colour features with the same two heads, in the repository so the comparison is a run and not an opinion.
* **Saliency proposals in numpy** that decide where the classifier is allowed to look, so the whole frame is never classified blindly.
* **Camera-to-head geometry:** pixel to ground point, ground point to pan and tilt, with the camera offset from the laser included and a resolution solver that says which frame size buys which aim error.
* **A shot scheduler** that orders targets, adds dwell and settle time, and reports targets per minute.
* **A threshold sweep** that measures what a given fire threshold actually fires at, including empty frames.
* **A Gradio app** that runs the same pipeline on an uploaded frame, with the decision, the angles and the shot plan on screen.
* **Synthetic field frames** built by pasting a held-out insect onto a held-out leaf at a known size, which is how the field-size table below exists at all.
* **A demo video** rendered from the results by `scripts/make_video_app.py`.

## How it works

```
frame ──► saliency proposals ──► classifier per proposal ──► pest probability
                                        │
                                        ▼
                        fire / hold decision at a threshold
                                        │
                                        ▼
              pixel ──► ground point ──► pan/tilt angles ──► shot plan
```

* **Proposals**: centre-surround contrast in numpy, connected components, square boxes with context. Cheap, and it is the part that decides where the classifier is even allowed to look.
* **Classifier**: a frozen ImageNet ResNet-18 embedding (no fine-tuning, no GPU) with a logistic-regression head over 9 classes: four pests (aphid, whitefly, spider mite, cotton bollworm), four things that must not be hit (honey bee, ladybird, lacewing, hoverfly), and a background class.
* **Fire decision**: pests' probabilities are summed and compared with a threshold. The threshold is not a taste decision: `scripts/safety.py` sweeps it and measures what it fires at.
* **Aiming**: pinhole camera on the bed, ray to the soil plane, then the pan and tilt the head needs, including the 50 mm offset between camera and laser. A nadir-looking camera is degenerate for a pan/tilt laser (it cannot aim at the ground under itself), so the model tilts the camera 15 degrees forward.

## The app

```bash
python -m laserweeder.app          # then open http://127.0.0.1:7860
```

Upload a frame and the app shows the same pipeline the CLI runs: the annotated frame, the predicted class with its probabilities, the FIRE / HOLD decision at the threshold you set, the pan and tilt angles with the spot size, and the shot plan with its timing. The camera height and field of view are sliders, so the angles follow the geometry instead of being constants. Six frames from the dataset are wired in as examples.

The app is a simulation. There is no laser, no beam and no interlock behind it.

## The command line

`python -m laserweeder run` prints what the head would do with one frame:

```
frame 640x480  camera 0.60 m, 60 deg FOV, 1.12 mm/px, covers 0.458 m2
proposals 12 in 76 ms, classified in 496 ms, frame total 571 ms
  FIRE  aphid        class=0.93 pest=0.99  box=(0, 62, 393, 455)  pan -37.4 deg  tilt 21.0 deg
  hold  spider_mite  class=0.71 pest=0.75  box=(391, 306, 495, 410)
  hold  aphid        class=0.45 pest=0.51  box=(300, 34, 520, 254)
  hold  background   class=0.46 pest=0.37  box=(219, 212, 348, 341)
```

Real output of `python -m laserweeder run --image assets/frames/aphid.png`.

## The dataset

1,285 images, pulled from the public iNaturalist API with no key and no account: 880 insect photos (110 per class, research grade, CC0 / CC-BY / CC-BY-SA only), 135 leaf and soil photos, and 270 empty crops cut from those photos as negatives. `data/manifest.json` records the observation id, photo id, observer, licence and taxon for every file, so the set can be rebuilt and every contributor can be credited. Raw images are not committed; the manifest is.

This is a proxy dataset, not a field dataset: iNaturalist photos are macro shots taken by people who found the insect, so the insect is large, centred and in focus. That difference is the subject of section 3 below.

## Results

All numbers come from `results/report.md`, which `scripts/report.py` generates from the JSON of the run that produced them. The five charts come from `scripts/figures.py`, which reads the same JSON.

### 1. Classification on held-out photos

![Hand-written features against a frozen ResNet-18 embedding: macro-F1 0.35 and 0.34 for HOG features, 0.79 and 0.81 for the CNN embedding](docs/images/model-comparison.png)

![Per-class F1 on 230 held-out photos: pests 0.50 to 0.75, insects that must not be hit 0.53 to 0.81, background 0.82](docs/images/per-class-f1.png)

| model | macro-F1 | pest vs non-target AUC |
| --- | --- | --- |
| HOG + LBP + colour, logistic regression (numpy only) | 0.351 | 0.631 |
| HOG + LBP + colour, RBF SVM | 0.344 | 0.666 |
| frozen ResNet-18 + logistic regression | 0.777 | 0.967 |
| frozen ResNet-18 + RBF SVM | 0.815 | 0.987 |

The hand-written features are in the repository as the honest baseline: they are not enough for this job, and the comparison is a run, not an opinion. 5-fold CV on the shipped feature set: macro-F1 0.799 +- 0.009, pest AUC 0.976 +- 0.006. The shipped head is the logistic regression over the CNN embedding: 0.678 accuracy and 0.661 macro-F1 on the 230 held-out photos, against a 0.235 majority-class baseline.

### 2. Six real frames, at close range

| frame | top class | pest prob | shots fired | what was fired at |
| --- | --- | --- | --- | --- |
| aphid | aphid | 0.99 | 1 | aphid |
| whitefly | whitefly | 0.99 | 5 | whitefly |
| bollworm | bollworm | 0.97 | 5 | bollworm |
| ladybird | spider_mite | 0.95 | 2 | spider_mite |
| honey bee | spider_mite | 0.90 | 0 | nothing |
| lacewing | spider_mite | 1.00 | 11 | spider_mite |

Three of six frames would get a laser fired at a pollinator or a predator. **This is the result that decides the project**: at this level of accuracy, the pipeline is not safe to connect to a laser, and no threshold fixes it, because the wrong answer arrives with high confidence.

### 3. What happens at field size

![Share of field frames fired on at 24, 32, 48, 64 and 96 px insect width: non-targets and empty frames are fired on far more often than pests](docs/images/field-size-safety.png)

Synthetic field frames: a held-out insect photo pasted onto a held-out leaf photo at a known size and position, then the whole pipeline runs on the 640x480 frame.

| insect width | pest named right | fired on the pest | fired at a non-target | fired at an empty frame | median aim error |
| --- | --- | --- | --- | --- | --- |
| 24 px | 0.08 | 0.00 | 0.67 | 0.83 | 69 mm |
| 32 px | 0.00 | 0.00 | 0.50 | 0.50 | 63 mm |
| 48 px | 0.17 | 0.17 | 0.83 | 0.67 | 80 mm |
| 64 px | 0.17 | 0.00 | 0.75 | 0.83 | 50 mm |
| 96 px | 0.33 | 0.33 | 0.75 | 0.67 | 70 mm |

At field size the pipeline is at chance, and worse than chance on safety: it fires at empty leaf about as often as it fires at a pest.

### 4. The fire threshold

![Fire rate against threshold from 0.5 to 0.995: the non-target curve stays above the pest curve until both collapse at 0.99](docs/images/threshold-sweep.png)

Threshold 0.99 still fires on 21% of empty frames, 25% of non-target frames and 25% of pest frames (`results/report.md`, section 4). Raising the threshold past 0.9 takes the pest frames down as fast as the frames that hold only an insect to protect, which is why the sweep is in the repository rather than a chosen number in the code.

### 5. The optics arithmetic

![Aim error budget at 0.62 m: 2.24 mm of pixel quantisation, 1.63 mm of servo resolution, 0.54 mm of calibration, 2.82 mm total rss](docs/images/aim-error-budget.png)

At 0.6 m above the bed with a 60 degree lens on a 640x480 sensor, one pixel is 1.12 mm on the ground and the frame covers 0.81 m x 0.56 m. A 5 mm aphid is four pixels wide. A whole aphid colony, 30 mm across, is 27 pixels.

To get a colony to 200 px, where a classifier has something to work with, the ground sampling has to be 0.15 mm/px: a 9.6 cm wide frame. That is about 1.4 million frames per hectare. At the 0.5 s per frame measured here, that is weeks per hectare; even at 30 frames per second it is 13 hours of scanning for one hectare.

So the camera, not the laser, is the bottleneck of the original idea. The laser side is comfortable by comparison: the head plans 236 targets per minute, and the aim error budget is 2.8 mm rss at 0.62 m (2.24 mm of that is pixel quantisation at 2 px, 1.63 mm servo resolution, 0.54 mm calibration). A 693x520 frame is the smallest that gets 1 mm of aim error; 346x260 gets 2 mm.

## What it does not do

* **No laser.** There is no hardware, no beam, no safety interlock. The aiming is geometry, and the firing is a boolean.
* **No measured kill.** Whether a laser at a given power and dwell kills a given pest is a biology and photonics question this repository does not touch.
* **No electricity.** The agricultural-waste generator from the proposal is not modelled, not simulated, and not claimed here.
* **Not safe.** Section 2 is the headline: it fires at ladybirds and lacewings. Connecting this to a laser would kill things the farmer wants alive.
* **Not a field dataset.** Macro photos with the insect filling the frame. The field-size test is synthetic: real optics add blur, motion and lighting that this test does not have.
* **The aim-error ground truth is the pasted patch centre**, not the insect's own centroid, because the source photos have no bounding boxes. The patches are centre crops, so the insect is near that centre but not exactly on it.
* **Class labels are families and genera**, not species. "Aphid" means Aphididae, which is hundreds of species with different appearances.
* **No temporal tracking.** Every frame is judged alone; a real head would use the previous frame to confirm before firing.

## What would make it real

1. A detector trained on field-scale frames with boxes, not macro photos: the classifier is the weak link, not the geometry.
2. Optics that put the pest at 100-200 px: a narrow lens on a scanning head, or a line-scan camera on a moving gantry.
3. A two-of-three rule before firing: same insect, same place, consecutive frames, above threshold.
4. A hardware interlock and a beam dump that make "do not fire" the default state.

## Setup

```bash
git clone https://github.com/elsayedelmandoh/smart-farming.git
cd smart-farming
pip install -r requirements.txt
```

Python 3.10 or newer. `torch` and `torchvision` are the heaviest requirement; the rest is numpy, scipy, pillow, scikit-learn, requests, joblib, matplotlib, gradio and pytest. Everything runs on CPU, and no API key is needed at any point.

## Project structure

| Path | What it is |
| --- | --- |
| `src/laserweeder/` | the pipeline: data, features, classifier, proposals, camera geometry, shot scheduling, CLI, Gradio app |
| `scripts/` | fetch, train, evaluate, safety sweep, report generator, figure generator, video renderer |
| `tests/` | geometry and scheduler unit tests |
| `results/` | every number in this README, produced by a run: `report.md`, `eval.json`, `safety.json`, `comparison.json` |
| `docs/images/` | the five charts in the Results section, drawn by `scripts/figures.py` from `results/` |
| `space/` | the static page on Hugging Face, generated by `scripts/build_space.py` from `results/` |
| `docs/SCOPE.md` | what the 2023 entry claimed, and what happened to each claim |
| `data/` | the dataset manifest, with licence and observer for every photo |
| `assets/` | six example frames and a demo frame |
| `results/smart-farming-demo.mp4` | the demo video, rendered from these results by `scripts/make_video_app.py` |
| `proposal (1).docx`, `Project 359.mp4`, `infp.txt` | the original submission, untouched |

## Running it

```bash
make data          # pull the photos from iNaturalist (about 2 minutes, no key)
make train         # features + classifier (about a minute on one CPU core)
make eval          # classification, field-size sweep, head numbers
make safety        # threshold sweep
make figures       # the charts in docs/images/, from results/
make space         # the static Hugging Face page in space/, from results/
make test          # geometry and scheduler tests
make video         # render the demo video from results/
python -m laserweeder run --image assets/frames/aphid.png --out /tmp/out.png
```

## Testing

```bash
make test          # python -m pytest tests/ -q
```

The tests cover the camera model (frame centre, the degenerate nadir mount, the 50 mm baseline costing aim accuracy, millimetres per pixel against the footprint), the resolution solver, the aim error budget, and the shot scheduler (timing adds up, targets per minute, out-of-reach targets). They need no model download and no network.

## Contributing
1. Fork the repository.
2. Create a branch for your change (`git checkout -b feature/my-new-feature`).
3. Commit with a clear message.
4. Push to your fork and open a pull request.

A new class needs its taxon in `src/laserweeder/taxa.py` and its images in the manifest; run `make train eval` afterwards and read the per-class table in `results/report.md` before claiming an improvement. A change to the geometry needs a test in `tests/test_geometry.py`, because every angle in the app and the README comes from it.

## License
MIT, copyright Elsayed Elmandoh 2026. The full text is in [LICENSE](LICENSE).

## Attribution

Insect and plant photos come from iNaturalist contributors under CC0, CC-BY and CC-BY-SA; `data/manifest.json` lists the observer and licence for every file. The ImageNet weights come from `torchvision`. The original 2023 submission is included unmodified.

## Author
Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
