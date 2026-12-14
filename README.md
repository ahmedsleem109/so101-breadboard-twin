# SO-101 Breadboard Twin: a robot arm wires an ultrasonic sensor to an Arduino

A simulated SO-101 arm builds a real electronics circuit on a digital twin of a
real desk. It plugs 4 jumper wires and an HC-SR04 ultrasonic sensor into a
breadboard, then connects the Arduino to the laptop with a USB cable. The
sketch "runs", and the sensor measures real distances in the sim: wave a hand
in front of it and the serial monitor prints the centimetres.

| Jumper wires into the breadboard | USB cable: Arduino to laptop | It works: distance on the serial port |
|---|---|---|
| ![jumpers](docs/media/bb_jumpers.gif) | ![usb](docs/media/bb_usb.gif) | ![works](docs/media/bb_works.gif) |

## What is in here

- **Physics build** (`scripts/p4_build.py`): the full task in MuJoCo, with
  position-controlled joints and inverse kinematics (IK) for every pick and
  insert. 7 parts in total: 4 jumpers, the sensor, USB-B into the Arduino and
  USB-A into the laptop.
- **Twin scene** (`scripts/twin.py`, `assets/`): Arduino Uno, breadboard
  (2.54 mm pitch) and HC-SR04 at their real sizes, textured from photos.
  Jumper and USB cables are MuJoCo cable composites. The sensor is a MuJoCo
  rangefinder. The "netlist" check reads the serial output only once all the
  right holes are filled.
- **Desk**: the desk surface is a height map measured from a scan of a real
  desk (`assets/twin/desk_height.npz`). You do **not** need any video or scan
  to run the project.
- **Optional scan pipeline** (for your own desk): photos → COLMAP poses
  (`sfm.py`) → Gaussian splat (`train_splat.py`) → cleanup (`clean_masks.py`,
  `clean3d.py`) → desk plane and part poses (`objects3d.py`, `parts3d.py`) →
  sim robot composited into the real scene (`compose.py`). The GIFs above were
  made this way.

## How to run

You need Linux, Python 3.10+ and ffmpeg. No GPU is needed for the plain
MuJoCo version.

```bash
git clone https://github.com/ahmedsleem109/so101-breadboard-twin.git
cd so101-breadboard-twin

# SO-101 arm model (TheRobotStudio, used as is)
git clone --depth 1 https://github.com/TheRobotStudio/SO-ARM100.git third_party/SO-ARM100

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# physics only: runs the whole build and prints each step (fast)
./run.sh scripts/p4_build.py --norender

# video with plain MuJoCo rendering -> results/p4_build.mp4
./run.sh scripts/p4_build.py --plain
```

The log prints a `SEATED <part> in [holes]` line for each part and the serial
output at the end.

To use your own desk scan, run the optional pipeline scripts in the order above
(each script's docstring lists its inputs and outputs). This needs a CUDA GPU,
plus `torch`, `gsplat` and `pycolmap`. Once `out/splat/twin/top.npz` exists,
it replaces the shipped desk height map, and `p4_build.py` without `--plain`
composites the robot into your scan.

## Sim-only simplifications

These are stated openly. On real hardware, these steps would need real solutions:

- **Grasp rule:** when the jaws close within 8 mm of a part's grasp point, the
  part is welded to the gripper. There is no friction grasp.
- **Insertion rule:** a pin counts as inserted when it is within tolerance of
  its hole and pressed down. It is then welded at the seated height.
- Parts start pin-down in a foam block, because the 5-joint arm can only insert
  straight down and cannot turn a part over in its hand.
- Held parts weigh at least 50 g in the physics (very light bodies make the
  weld unstable). Loose parts do not collide with each other.
- The "sketch" is a rule: correct wiring + USB to the laptop → power LED on →
  the rangefinder distance is printed to the serial monitor.

## Layout

```
scripts/p4_build.py     the scripted physics build + recorder
scripts/twin.py         scene builder (parts, holes, cables, desk), insertion/netlist logic
scripts/compose.py      robot-into-scan compositor (optional, needs your scan)
assets/parts/           part meshes, photo textures, hole layouts
assets/twin/            generated MJCF scenes, arm base pose, camera, desk height map
```

Third-party: the SO-101 model comes from
[TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) and is
not included here.
