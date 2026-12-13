# What the 2023 entry claimed, and what this repository does about it

Source: `proposal (1).docx` and `Project 359.mp4`, both in this repository.

| Claim in the entry | Status here |
| --- | --- |
| Computer vision detects pests on crops | **Built and measured.** 9-class classifier on 880 held-out-split photos: macro-F1 0.777, pest-vs-non-target AUC 0.967. At field size it is at chance; see README section 3. |
| A laser kills the pest instead of pesticide | **Geometry built, hardware absent.** Pixel to ground point to pan/tilt, with a 2.8 mm aim error budget and a 236 targets/min plan. No laser, no measured kill. |
| Supervised learning predicts the percentage of pesticide saved | **Not built.** A percentage saved needs a spray programme to compare against; the entry never stated one. Nothing in this repository estimates it. |
| Electricity from burning agricultural waste (rice straw, solar + thermoelectric) | **Not built, not modelled.** Out of scope for a software repository, and a number here would be invented. |
| Air filter for the smoke | **Not built.** |
| Hardware: ESP32 camera, Arduino Uno, 3D-printed parts, laser | **Not built.** The pipeline is the software that would drive that hardware. |

## Why the scope is the vision half

The entry's own deliverables split into hardware, biology and software. The
software claim ("detect pests, aim at them") is the one that can be built and
falsified on a laptop, so it is the one this repository builds and falsifies. The
result is that the software half is not yet good enough to justify the hardware
half, which is worth knowing before anyone spends 5,390 EGP on parts.
