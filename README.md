# Human Locomotion using Neural Control

Neuromuscular walker based on Geyer & Herr 2010 — Hill-type muscles with reflex
control, on a 2D 7-segment planar walker simulated in MuJoCo.

## Install

```bash
pip install -r requirements.txt
```

## Run

From the repo root:

```bash
# launch the walker from mid-stride; records walking.mp4 and a diagnostic plot
python scripts/walking.py
```

Edit `DURATION_S` and `SPEED` near the top of `walking.py` to change how long
to simulate and the playback speed of the recorded video.

## Layout

- `walker/assets/walker.xml` — MuJoCo skeleton (7 bodies, root locked to sagittal plane)
- `models/muscle.py` — Hill-type muscle (CE/SE/PE/BE), stateless force computation, has two variants of muscle model: `Muscle2005` and `Muscle2010` (default).
- `models/moment_arm.py` — analytical MTU lengths and moment arms (Geyer Table III)
- `models/specs.py` — typed view over per-muscle config
- `delay/buffer.py` — StateBuffer + MuscleBuffer for neural transport delays
- `env/walker.py` — owns MuJoCo + muscle state, exposes `step(stims) -> sensors`
- `control/reflex.py` — `ReflexController` with stance / swing reflex laws
- `utils/plotting.py` — diagnostic plot helpers
- `utils/video.py` — mp4 recorder
- `config.yaml` — all numerical parameters (paper Table I/II/III/IV)
- `scripts/walking.py` — main entry point (sim + video + plots)

Some parameters need retuning as the contact models in this implementation (MuJoCo) are different from the original work. 