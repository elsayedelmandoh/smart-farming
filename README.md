# smart-farming

The computer-vision half of "Smart farming (zero pesticides and free electricity)",
ADC 2023 project 359, built as software that actually runs.

The 2023 entry was a proposal, a Canva deck and a video: a camera finds a pest, a
laser kills it instead of pesticide, and the agricultural waste that used to be
burned makes electricity. This repository takes the part that can be built and
measured on a laptop, builds it, and reports what it does and what it does not do.

The short version of what it does: **it finds and names the insects, it works out
the angles the laser has to move to, and it refuses to be trusted with a laser
yet.** The measurements below are why.

## Demo

Also on YouTube: [smart-farming - the app on a real frame, and what the measurements say](https://youtu.be/YWKyzt0suXI).

Hugging Face: [smart-farming](https://huggingface.co/spaces/elsayedelmandoh/smart-farming) - the Space behind the demo.

## What is here

| Path | What it is |
| --- | --- |
| `src/laserweeder/` | the pipeline: data, features, classifier, proposals, camera geometry, shot scheduling, CLI, Gradio app |
| `scripts/` | fetch, train, evaluate, safety sweep, report generator |
| `tests/` | geometry and scheduler unit tests |
| `results/` | every number in this README, produced by a run: `report.md`, `eval.json`, `safety.json`, `comparison.json` |
| `docs/SCOPE.md` | what the 2023 entry claimed, and what happened to each claim |
| `results/smart-farming-demo.mp4` | the demo video, rendered from these results by `scripts/make_video.py` |
| `proposal (1).docx`, `Project 359.mp4`, `infp.txt` | the original submission, untouched |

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

* **Proposals**: centre-surround contrast in numpy, connected components, square
  boxes with context. Cheap, and it is the part that decides where the classifier
  is even allowed to look.
* **Classifier**: a frozen ImageNet ResNet-18 embedding (no fine-tuning, no GPU)
  with a logistic-regression head over 9 classes: four pests (aphid, whitefly,
  spider mite, cotton bollworm), four things that must not be hit (honey bee,
  ladybird, lacewing, hoverfly), and a background class.
* **Fire decision**: pests' probabilities are summed and compared with a
  threshold. The threshold is not a taste decision: `scripts/safety.py` sweeps it
  and measures what it fires at.
* **Aiming**: pinhole camera on the bed, ray to the soil plane, then the pan and
  tilt the head needs, including the 50 mm offset between camera and laser. A
  nadir-looking camera is degenerate for a pan/tilt laser (it cannot aim at the
  ground under itself), so the model tilts the camera 15 degrees forward.

## Running it

```bash
pip install -r requirements.txt
make data          # pull the photos from iNaturalist (about 2 minutes, no key)
make train         # features + classifier (about a minute on one CPU core)
make eval          # classification, field-size sweep, head numbers
make safety        # threshold sweep
make test          # geometry and scheduler tests
make video         # render the demo video from results/
python -m laserweeder run --image assets/frames/aphid.png --out /tmp/out.png
```

## The app

```bash
python -m laserweeder.app          # then open http://127.0.0.1:7860
```

Upload a frame and the app shows the same pipeline the CLI runs: the annotated
frame, the predicted class with its probabilities, the FIRE / HOLD decision at
the threshold you set, the pan and tilt angles with the spot size, and the shot
plan with its timing. The camera height and field of view are sliders, so the
angles follow the geometry instead of being constants. Six frames from the
dataset are wired in as examples.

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

1,285 images, pulled from the public iNaturalist API with no key and no account:
880 insect photos (110 per class, research grade, CC0 / CC-BY / CC-BY-SA only),
135 leaf and soil photos, and 270 empty crops cut from those photos as negatives.
`data/manifest.json` records the observation id, photo id, observer, licence and
taxon for every file, so the set can be rebuilt and every contributor can be
credited. Raw images are not committed; the manifest is.

This is a proxy dataset, not a field dataset: iNaturalist photos are macro shots
taken by people who found the insect, so the insect is large, centred and in
focus. That difference is the subject of section 3 below.

## Results

All numbers come from `results/report.md`, which `scripts/report.py` generates
from the JSON of the run that produced them.

### 1. Classification on held-out photos

| model | macro-F1 | pest vs non-target AUC |
| --- | --- | --- |
| HOG + LBP + colour, logistic regression (numpy only) | 0.351 | 0.631 |
| HOG + LBP + colour, RBF SVM | 0.344 | 0.666 |
| frozen ResNet-18 + logistic regression | 0.777 | 0.967 |
| frozen ResNet-18 + RBF SVM | 0.815 | 0.987 |

The hand-written features are in the repository as the honest baseline: they are
not enough for this job, and the comparison is a run, not an opinion. 5-fold CV on
the shipped feature set: macro-F1 0.799 +- 0.009, pest AUC 0.976 +- 0.006.

### 2. Six real frames, at close range

| frame | top class | pest prob | shots fired | what was fired at |
| --- | --- | --- | --- | --- |
| aphid | aphid | 0.99 | 1 | aphid |
| whitefly | whitefly | 0.99 | 5 | whitefly |
| bollworm | bollworm | 0.97 | 5 | bollworm |
| ladybird | spider_mite | 0.95 | 2 | spider_mite |
| honey bee | spider_mite | 0.90 | 0 | nothing |
| lacewing | spider_mite | 1.00 | 11 | spider_mite |

Three of six frames would get a laser fired at a pollinator or a predator. **This
is the result that decides the project**: at this level of accuracy, the pipeline
is not safe to connect to a laser, and no threshold fixes it, because the wrong
answer arrives with high confidence.

### 3. What happens at field size

Synthetic field frames: a held-out insect photo pasted onto a held-out leaf photo
at a known size and position, then the whole pipeline runs on the 640x480 frame.

| insect width | pest named right | fired on the pest | fired at a non-target | fired at an empty frame | median aim error |
| --- | --- | --- | --- | --- | --- |
| 24 px | 0.08 | 0.00 | 0.67 | 0.83 | 69 mm |
| 32 px | 0.00 | 0.00 | 0.50 | 0.50 | 63 mm |
| 48 px | 0.17 | 0.17 | 0.83 | 0.67 | 80 mm |
| 64 px | 0.17 | 0.00 | 0.75 | 0.83 | 50 mm |
| 96 px | 0.33 | 0.33 | 0.75 | 0.67 | 70 mm |

At field size the pipeline is at chance, and worse than chance on safety: it fires
at empty leaf about as often as it fires at a pest. Threshold 0.99 still fires on
21% of empty frames, 25% of non-target frames and 25% of pest frames
(`results/report.md`, section 4).

### 4. The optics arithmetic

At 0.6 m above the bed with a 60 degree lens on a 640x480 sensor, one pixel is
1.12 mm on the ground and the frame covers 0.81 m x 0.56 m. A 5 mm aphid is four
pixels wide. A whole aphid colony, 30 mm across, is 27 pixels.

To get a colony to 200 px, where a classifier has something to work with, the
ground sampling has to be 0.15 mm/px: a 9.6 cm wide frame. That is about 1.4
million frames per hectare. At the 0.5 s per frame measured here, that is weeks
per hectare; even at 30 frames per second it is 13 hours of scanning for one
hectare.

So the camera, not the laser, is the bottleneck of the original idea. The laser
side is comfortable by comparison: the head plans 236 targets per minute, and the
aim error budget is 2.8 mm rss at 0.62 m (2.24 mm of that is pixel quantisation at
2 px, 1.63 mm servo resolution, 0.54 mm calibration). A 693x520 frame is the
smallest that gets 1 mm of aim error; 346x260 gets 2 mm.

## What it does not do

* **No laser.** There is no hardware, no beam, no safety interlock. The aiming is
  geometry, and the firing is a boolean.
* **No measured kill.** Whether a laser at a given power and dwell kills a given
  pest is a biology and photonics question this repository does not touch.
* **No electricity.** The agricultural-waste generator from the proposal is not
  modelled, not simulated, and not claimed here.
* **Not safe.** Section 2 is the headline: it fires at ladybirds and lacewings.
  Connecting this to a laser would kill things the farmer wants alive.
* **Not a field dataset.** Macro photos with the insect filling the frame. The
  field-size test is synthetic: real optics add blur, motion and lighting that
  this test does not have.
* **The aim-error ground truth is the pasted patch centre**, not the insect's own
  centroid, because the source photos have no bounding boxes. The patches are
  centre crops, so the insect is near that centre but not exactly on it.
* **Class labels are families and genera**, not species. "Aphid" means
  Aphididae, which is hundreds of species with different appearances.
* **No temporal tracking.** Every frame is judged alone; a real head would use the
  previous frame to confirm before firing.

## What would make it real

1. A detector trained on field-scale frames with boxes, not macro photos: the
   classifier is the weak link, not the geometry.
2. Optics that put the pest at 100-200 px: a narrow lens on a scanning head, or a
   line-scan camera on a moving gantry.
3. A two-of-three rule before firing: same insect, same place, consecutive frames,
   above threshold.
4. A hardware interlock and a beam dump that make "do not fire" the default state.

## Attribution

Insect and plant photos come from iNaturalist contributors under CC0, CC-BY and
CC-BY-SA; `data/manifest.json` lists the observer and licence for every file. The
ImageNet weights come from `torchvision`. The original 2023 submission is
included unmodified.

---

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
