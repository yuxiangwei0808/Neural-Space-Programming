"""The fixed cell table: 302 named cells, their class, and the sign that known transmitters impose.

Names, classes and transmitters follow the published C. elegans cell list (see THIRD_PARTY.md). Only the table is
used. The wiring is free: any cell may connect to any other, and no anatomical connection data enter the task.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

SALT = ("ASEL", "ASER")
ANTERIOR_TOUCH = ("ALML", "ALMR", "AVM")
POSTERIOR_TOUCH = ("PLML", "PLMR")
STRETCH_DORSAL = ("SMDDL", "SMDDR")
STRETCH_VENTRAL = ("SMDVL", "SMDVR")
MOTOR_FORWARD = tuple([f"DB{i}" for i in range(1, 8)] + [f"VB{i}" for i in range(1, 12)])
MOTOR_BACKWARD = tuple([f"DA{i}" for i in range(1, 10)] + [f"VA{i}" for i in range(1, 13)])
MOTOR_HEAD_DORSAL = ("SMDDL", "SMDDR", "RMDDL", "RMDDR", "RIVL")
MOTOR_HEAD_VENTRAL = ("SMDVL", "SMDVR", "RMDVL", "RMDVR", "RIVR")

# cue channel -> cell. Pair A sets the remembered target, pair B the remembered touch rule, pair C (three-cue level
# only) inverts the touch rule once more.
CUE_CELLS = dict(high="AWCL", low="AWCR", BL="AWAL", BR="AWAR", CL="AWBL", CR="AWBR")
CUE_PAIRS = dict(A=("high", "low"), B=("BL", "BR"), C=("CL", "CR"))
CLASSES = ("sensory", "interneuron", "motor", "unknown")

BASE_TESTS = ("F1", "F2", "F3", "F4", "F5", "F6")
LEVEL_TESTS = dict(K0=("F1", "F2", "F4"), K1=BASE_TESTS, K2=BASE_TESTS + ("G1", "G2"),
                   K3=BASE_TESTS + ("G1", "G2", "H1"))
LEVEL_CUES = dict(K0=("A",), K1=("A",), K2=("A", "B"), K3=("A", "B", "C"))


@lru_cache(maxsize=None)
def cell_table(level="K2"):
    """Arrays of the cell table and the input cells available at one task level (K1 one cue, K2 two cues)."""
    with open(Path(__file__).with_name("cells.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    names = [r["name"] for r in rows]
    where = {name: i for i, name in enumerate(names)}

    def idx(group):
        return np.array([where[x] for x in group], dtype=np.int32)

    inputs = np.zeros(len(rows), dtype=bool)
    inputs[idx(SALT + ANTERIOR_TOUCH + POSTERIOR_TOUCH + STRETCH_DORSAL + STRETCH_VENTRAL)] = True
    for pair in LEVEL_CUES[level]:
        inputs[idx([CUE_CELLS[c] for c in CUE_PAIRS[pair]])] = True
    classes = [r["class"] for r in rows]
    return dict(
        n=len(rows), level=level, names=np.array(names, dtype="<U16"), name_to_idx=where,
        cell_class=np.array(classes, dtype="<U16"), class_names=CLASSES,
        class_code=np.array([CLASSES.index(c) for c in classes], dtype=np.int32),
        neurotransmitters=np.array([r["transmitters"] for r in rows], dtype="<U48"),
        fixed_signs=np.array([int(r["fixed_sign"]) for r in rows], dtype=np.int8), input_mask=inputs,
        idx_salt=idx(SALT), idx_ant_touch=idx(ANTERIOR_TOUCH), idx_post_touch=idx(POSTERIOR_TOUCH),
        idx_proprio_dorsal=idx(STRETCH_DORSAL), idx_proprio_ventral=idx(STRETCH_VENTRAL),
        idx_cue=idx(["AWCL", "AWCR"]), idx_cue_b=idx(["AWAL", "AWAR"]), idx_cue_c=idx(["AWBL", "AWBR"]),
        cue_index={c: where[cell] for c, cell in CUE_CELLS.items()},
        idx_motor_fwd=idx(MOTOR_FORWARD), idx_motor_bwd=idx(MOTOR_BACKWARD),
        idx_motor_dorsal=idx(MOTOR_HEAD_DORSAL), idx_motor_ventral=idx(MOTOR_HEAD_VENTRAL))
