PY ?= python3
export PYTHONPATH := src

data:
	$(PY) -m laserweeder.fetch --root . --per-class 110 --backgrounds 45

features:
	$(PY) -c "from pathlib import Path; from laserweeder.model import build_features; build_features(Path('.'))"

train:
	$(PY) scripts/train.py --root .

eval:
	$(PY) scripts/evaluate.py

safety:
	$(PY) scripts/safety.py

app:
	$(PY) -m laserweeder.app

figures:
	$(PY) scripts/figures.py

space:
	$(PY) scripts/build_space.py

video:
	$(PY) scripts/make_video_app.py

test:
	$(PY) -m pytest tests/ -q

demo:
	$(PY) -m laserweeder run --image assets/demo-frame.png --out results/demo-frame-annotated.png

all: test data train eval safety figures
