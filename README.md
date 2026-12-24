<div align="center">

# Code Any Shape

### Feedforward 3D Program Generation from a Single Image

[Zehan Zheng](https://dyfcalid.github.io/)<sup>1\*</sup> &nbsp;
[Wei Cao](https://vveicao.github.io/)<sup>2\*</sup> &nbsp;
[Chenlong Wang](https://lucky-wang-chenlong.github.io/)<sup>1\*</sup> &nbsp;
[Xingrui Wang](https://xingruiwang.github.io/)<sup>1</sup> &nbsp;
[Esther Xu Fei](https://estherrrrrxu.github.io/)<sup>1</sup> &nbsp;
[Jianwen Xie](https://people.stat.ucla.edu/jxie/)<sup>3</sup> <br>
[Yaoyao Liu](https://yaoyaoliu.web.illinois.edu/)<sup>2†</sup> &nbsp;
[Jieneng Chen](https://www.jienengchen.com/)<sup>4†</sup> &nbsp;
[Alan Yuille](https://scholar.google.com/citations?user=FJ-huxgAAAAJ&hl=en)<sup>1†</sup>

<sup>1</sup>Johns Hopkins University &nbsp; <sup>2</sup>University of Illinois Urbana-Champaign &nbsp; <sup>3</sup>Lambda &nbsp; <sup>4</sup>Stanford University <br>
<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Equal advising

<a href="https://dyfcalid.github.io/code-any-shape/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-1f6feb?logo=googlechrome&logoColor=white"></a>
<a href="https://arxiv.org/abs/2612.11712"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.11712-b31b1b?logo=arxiv&logoColor=white"></a>
<a href="https://huggingface.co/papers/2612.11712"><img alt="Paper page" src="https://img.shields.io/badge/%F0%9F%A4%97%20Paper-2612.11712-ffcc4d"></a>
<a href="https://huggingface.co/spaces/Dyfcalid/code-any-shape"><img alt="Demo" src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Demo-ffcc4d"></a>
<a href="https://huggingface.co/Dyfcalid/code-any-shape-4b"><img alt="Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-Code--Any--Shape--4B-ffcc4d"></a>
<a href="https://huggingface.co/datasets/Dyfcalid/CAS-600K"><img alt="Dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CAS--600K-ffcc4d"></a>
<a href="https://pypi.org/project/geofunc/"><img alt="GeoFunc on PyPI" src="https://img.shields.io/pypi/v/geofunc?label=GeoFunc&logo=pypi&logoColor=white&color=3775a9"></a>
<a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-blue"></a>

<img src="assets/teaser.webp" width="100%" alt="Change a number in a Code-Any-Shape program and the shape follows (gear teeth, booth panes, mount pitch), then the title: one image in, an editable 3D program out">

</div>

**One image in, an editable 3D program out.** Code-Any-Shape is a 4B vision-language model that reads one image of
an object and writes a [GeoFunc](#geofunc) program in a single forward pass. Blender runs the program to rebuild the
shape, and the shape stays editable through its code: change a number and the shape follows.

## News

- **2026-12** · GeoFunc 1.1.0: one package with no Blender curve add-on needed. [Optional] GeoFunc now supports running
  in the `bpy` module (latest 5.2 LTS) without separate Blender installation: `pip install -U "geofunc[bpy]"` (Python
  3.13).
- **2026-12** · Results on [Sand3D-Bench](https://github.com/Sandflow-ai/sandflow-evals) added ([Results](#results)):
  Code-Any-Shape still leads the open models in Rigid F1.
- **2026-12** · [#3 Paper of the day](https://huggingface.co/papers/2612.11712) on Hugging Face Daily Papers.
- **2026-12** · Paper, project page and online demo released, with GeoFunc 1.0 on PyPI, the model weights, the
  inference and evaluation code, CAS-Bench and a pilot release of CAS-600K.

## Overview

<img src="assets/overview.jpg" width="100%" alt="GeoFunc covers five domains; Code-Any-Shape writes a program from one image in a single pass">

- **Editable.** The output is a program: parts are functions, and key sizes are often named constants.
- **Feedforward.** One forward pass per shape; the render-and-compare loop moves from inference into training.
- **General.** One language for mechanical parts, architecture, household items, vehicles and organic forms.

## Installation

Linux, Python 3.11 or newer, and an NVIDIA GPU with 16 GB of memory.

```bash
git clone https://github.com/dyfcalid/code-any-shape.git
cd code-any-shape
pip install -e .                # or pip install -e ".[vllm]" for fast batch generation
```

This also installs [GeoFunc](#geofunc) from PyPI. Its programs run in **Blender 5.0.1** by default (corresponding to the
paper). Download `blender-5.0.1-linux-x64.tar.xz` from
[download.blender.org](https://download.blender.org/release/Blender5.0/), unpack it and tell GeoFunc where it is:

```bash
export GEOFUNC_BLENDER=/path/to/blender-5.0.1-linux-x64/blender
geofunc doctor                  # checks the runtime, the sandbox and Blender, then runs one program
```

**Without a Blender install.** GeoFunc can also run in Blender 5.2.6 as a Python module (`bpy`, about 1.1 GB).
Programs, mesh inputs and `cas render` then all run in it:

```bash
pip install "geofunc[bpy]"      # on Python 3.13; on another Python: geofunc setup
export GEOFUNC_RUNTIME=bpy
```

This is another Blender version: note that there may be very slight differences in the mesh generated by programs when
run in different versions of Blender.

## Quick start

<img src="assets/quickstart.webp" width="100%" alt="cas generate writes a GeoFunc program from an image of a skateboard; with RADIUS changed, cas run builds it again with bigger wheels">

```bash
cas generate examples/images/skateboard.png
```

The model writes `outputs/skateboard.py` (on another GPU a few digits may differ), and Blender builds
`outputs/skateboard.glb` from it:

```python
LENGTH = 1.02
WIDTH = .372
RADIUS = .054
DECK_RIBS = 3

def geometry():
    length, w, r = (LENGTH, WIDTH, RADIUS)
    z = r * 2.5 + .03
    deck = gf.weld(gf.union([gf.box((length - w, w, .0225), at=(0, 0, z)),
        gf.cylinder(w / 2, .0225, at=(-(length - w) / 2, 0, z), segments=48),
        gf.cylinder(w / 2, .0225, at=((length - w) / 2, 0, z), segments=48)]))
    parts = [deck]
    for sx in (-1, 1):
        x = sx * length * .34
        parts += [gf.cylinder(.0105, along=((x, -w * .59, r), (x, w * .59, r)), segments=12),
            gf.box((length * .1, w * .22, z - r), at=(x, 0, (z + r) / 2 - .009))]
        for sy in (-1, 1):
            parts.append(gf.cylinder(r, .048, at=(x, sy * w * .55, r), rotation=(math.pi / 2, 0, 0), segments=48))
    for i in range(DECK_RIBS):
        parts.append(gf.box((.0045, w * .76, .003), at=(length * .47 * ((i + .5) / DECK_RIBS - .5), 0, z + .012)))
    return gf.assembly(parts)
```

Change a constant, for example `RADIUS = .08` for bigger wheels, and build it again:

```bash
cas run outputs/skateboard.py
```

**From a mesh.** A mesh (GLB, glTF, OBJ, STL, PLY or FBX) is first rendered the way the training images were
rendered, and the Chamfer distance between the program's shape and the input is printed at the end.

```bash
cas generate examples/meshes/penguin.glb
cas generate my_part.stl --rotate x90     # turn it upright first (degrees, Blender's axes, Z up)
cas render my_part.stl                    # only the image the model reads
```

**From other images.** The model was trained on gray renderings of single objects, seen upright from one angle
(`examples/images`). Any other image of one object on a plain background, or with an alpha mask, is converted first:
background to black, the object reframed and turned gray. On a busy background, cut the object out first, for example
with [rembg](https://github.com/danielgatis/rembg). For real-world photos, there may be significant gaps in both
appearance and pose, which can limit the model's performance. In such cases, the following approaches can be
considered:

- **Gray re-render** (appearance): estimate the surface normals, such as [MoGe-2](https://github.com/microsoft/MoGe),
  and shade them like clay.
- **Rebuild a mesh** (appearance and pose): reconstruct the object, such as
  [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), then give the mesh to `cas generate`, which
  renders it gray from the training angle (check it with `cas render` and set it upright with `--rotate`).

We provide corresponding preprocessing implementations in the
[online demo](https://huggingface.co/spaces/Dyfcalid/code-any-shape).

**In Python.**

```python
from code_any_shape import CodeAnyShape, run_program

model = CodeAnyShape()                               # Dyfcalid/code-any-shape-4b
program = model.generate("examples/images/gear.png").text
run_program(program, "gear.glb")
```

`model.generate` decodes greedily; pass `temperature=0.2` to sample. For many images, `cas generate --backend vllm`
decodes them in one batch, several times faster.

## GeoFunc

<img src="assets/geofunc_vocabulary.jpg" width="100%" alt="The GeoFunc vocabulary: 86 words in 11 families">

GeoFunc is a functional geometry language embedded in Python. Its 86 words in 11 families cover CAD features, mesh
modeling and procedural operations. A program imports nothing and defines `geometry()`, which returns the shape built
from `gf` words; lengths are plain numbers and angles are radians. Every word is a pure function, every program has
one canonical spelling, and execution in Blender is deterministic.

The package lives in [`geofunc/`](geofunc), with the [language specification](geofunc/docs/spec.md) and the
[word reference](geofunc/docs/api.md). To run programs without the model, `pip install geofunc`.

## CAS-Bench

CAS-Bench is the evaluation set of the paper: 2,000 held-out shapes across the five domains, each with the image the
model reads and the reference mesh. It is the `cas-bench` configuration of
[CAS-600K](https://huggingface.co/datasets/Dyfcalid/CAS-600K) on the Hugging Face Hub, and `cas bench` downloads it on
first use (`--data` reads a local copy).

```bash
cas bench --out runs/code-any-shape-4b
```

It writes a program for every shape, executes it and scores its mesh. Decoding is greedy; pass a temperature such as
`--temperature 0.2` to sample instead. Both meshes are centred and scaled to a unit longest side, without any
alignment, and a failure counts as 0.

| Metric | Meaning |
|---|---|
| Exec | programs that build a mesh |
| Succ. | shapes within a Chamfer distance of 0.02, the main metric |
| F@0.02 | F-score at a distance threshold of 0.02 |
| IoU-s. | volumetric IoU on a 64³ grid |

Every step resumes where it stopped; `summary.md` in the run directory holds the table. To score another method:

```bash
# GeoFunc programs: a JSONL file with {"id", "text"} per line
cas bench --out runs/mine --predictions programs.jsonl
# meshes from any method: <id>.glb (or .obj, .ply, .stl), in the frame of the reference meshes (glTF, Y up)
cas bench --out runs/mine --meshes my_meshes/
```

## Results

<img src="assets/results.png" width="100%" alt="Code-Any-Shape against the three strongest proprietary models on CAS-Bench (success rate 80.7% against 47.5%, 44.3% and 36.0%, the proprietary models writing Blender Python in a single pass without tools) and against the three strongest prior entries on 3DCodeBench, CADBench and BenchCAD">

<img src="assets/sand3d_results.png" width="100%" alt="Rigid F1 on Sand3D-Bench, scored with Sandflow's own harness: on all 600 assets GPT-6.2 Sol 0.717, Code-Any-Shape 0.677, Dust 9B 0.666 and Dust 4B 0.663; excluding the nature scenes (300 assets) Code-Any-Shape 0.749, GPT-6.2 Sol 0.744, Dust 4B 0.651 and Dust 9B 0.648">

<p align="center">
  <img src="assets/cost.png" width="75%" alt="Accuracy versus cost per object: Code-Any-Shape reaches F@0.02 80.5 at $0.0027, on par with the GPT-6 Astra coding agents at about 1/200 of their cost"><br>
  <em>Accuracy versus cost on 20 CAS-Bench test items.</em>
</p>

## Release plan

- [x] Paper, project page and online demo
- [x] Inference and CAS-Bench evaluation code
- [x] GeoFunc runtime (`pip install geofunc`)
- [x] Code-Any-Shape-4B weights
- [x] CAS-Bench data
- [x] CAS-600K pilot release
- [ ] CAS-600K full release
- [ ] Training code (SFT and RL)

## Star History

If you find Code-Any-Shape helpful, please give it a star ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=dyfcalid/code-any-shape)](https://star-history.com/#dyfcalid/code-any-shape&Date)

## Citation

```bibtex
@article{zheng2026codeanyshape,
  title   = {Code Any Shape: Feedforward 3D Program Generation from a Single Image},
  author  = {Zheng, Zehan and Cao, Wei and Wang, Chenlong and Wang, Xingrui and Xu Fei, Esther and
             Xie, Jianwen and Liu, Yaoyao and Chen, Jieneng and Yuille, Alan},
  journal = {arXiv preprint arXiv:2612.11712},
  year    = {2026}
}
```

## License

The code and the model weights are released under the [Apache 2.0 license](LICENSE). Third-party parts of GeoFunc
keep their licenses ([geofunc/NOTICE](geofunc/NOTICE)), and so do the examples ([examples/README.md](examples/README.md)).
Code-Any-Shape is fine-tuned from
[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), and its programs run in [Blender](https://www.blender.org/).
