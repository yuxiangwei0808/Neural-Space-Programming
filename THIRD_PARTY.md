# Third-party material

**Fly body** (`nsp/walk/data/body.mjb`, `geometry.npz`). Compiled from the NeuroMechFly model in
[FlyGym](https://github.com/NeLy-EPFL/flygym) 2.1.0, by Sibo Wang-Chen and colleagues at EPFL, under the Apache License
2.0 (`nsp/walk/data/LICENSE-flygym.txt`). We changed it: torque actuators on 42 leg joints, a flat floor, contact
pairs between floor and body, and a neutral starting pose, saved in MuJoCo's binary format. Please cite

> Wang-Chen et al. NeuroMechFly v2: simulating embodied sensorimotor control in adult *Drosophila*. Nature Methods, 2024.

**Navigation cell table** (`nsp/nav/cells.csv`). Names of the 302 neurons of *Caenorhabditis elegans*, and the signs of
cells with a known transmitter. The names follow Cook et al., and the transmitters come from the
[OpenWorm](https://openworm.org) project's owmeta database (version 0.12.3), which collects them from Serrano-Saiz et
al. (Cell, 2013), Pereira et al. (eLife, 2015), Gendrel et al. (eLife, 2016) and Bentley et al. (PLoS Computational
Biology, 2016). The table holds no connections. The models chose all wiring. Please cite

> Cook et al. Whole-animal connectomes of both *Caenorhabditis elegans* sexes. Nature, 2019.

**Wiring code** (`networks/*/*/code.py`). Written by GPT-6 Astra, GPT-6.1 Sol and Gemini 4 Neon in response to the
prompts in `prompts/`. We publish it unedited.
