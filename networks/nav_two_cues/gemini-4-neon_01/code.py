def build(context):
    n = int(context["n"])
    fixed_signs = np.asarray(context["fixed_signs"], dtype=np.int8)
    input_mask = np.asarray(context["input_mask"], dtype=np.bool_)

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -75.0, dtype=np.float64)
    theta = np.full(n, -40.0, dtype=np.float64)
    beta = np.full(n, 0.20, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, 1).astype(np.int8)

    idx_salt = [int(i) for i in context["idx_salt"]]
    idx_ant = [int(i) for i in context["idx_ant_touch"]]
    idx_post = [int(i) for i in context["idx_post_touch"]]
    idx_cue = [int(i) for i in context["idx_cue"]]
    idx_fwd = [int(i) for i in context["idx_motor_fwd"]]
    idx_bwd = [int(i) for i in context["idx_motor_bwd"]]
    idx_dorsal = [int(i) for i in context["idx_motor_dorsal"]]
    idx_ventral = [int(i) for i in context["idx_motor_ventral"]]
    inter_idx = [int(i) for i in context["idx_interneurons"]]

    exc_fixed = [i for i in inter_idx if int(fixed_signs[i]) == 1]
    inh_fixed = [i for i in inter_idx if int(fixed_signs[i]) == -1]
    sel_inter = [i for i in inter_idx if int(fixed_signs[i]) == 0]

    n_exc_need = 162
    n_inh_need = 66
    exc_from_sel = n_exc_need - len(exc_fixed)
    inh_from_sel = n_inh_need - len(inh_fixed)

    exc_pool = []
    for i in exc_fixed:
        exc_pool.append(i)
    for i in sel_inter[:exc_from_sel]:
        exc_pool.append(i)

    inh_pool = []
    for i in inh_fixed:
        inh_pool.append(i)
    for i in sel_inter[exc_from_sel:exc_from_sel + inh_from_sel]:
        inh_pool.append(i)

    for i in exc_pool:
        signs[i] = 1
    for i in inh_pool:
        signs[i] = -1

    exc_pos = [0]
    inh_pos = [0]

    def take_exc(count):
        start = exc_pos[0]
        exc_pos[0] = start + count
        return exc_pool[start:start + count]

    def take_inh(count):
        start = inh_pos[0]
        inh_pos[0] = start + count
        return inh_pool[start:start + count]

    def set_params(cells, tm, el, th, bt, bs, ig):
        for c in cells:
            tau_m[c] = tm
            e_leak[c] = el
            theta[c] = th
            beta[c] = bt
            bias[c] = bs
            input_gain[c] = ig

    chem_map = {}
    gap_map = {}

    def connect(srcs, dsts, total_w):
        if len(srcs) == 0 or len(dsts) == 0:
            return
        w = float(total_w) / float(len(srcs))
        for u in srcs:
            for v in dsts:
                if u != v:
                    key = (u, v)
                    chem_map[key] = chem_map.get(key, 0.0) + w

    def connect_rec(cells, total_w):
        k = len(cells)
        if k < 2:
            return
        w = float(total_w) / float(k - 1)
        for u in cells:
            for v in cells:
                if u != v:
                    key = (u, v)
                    chem_map[key] = chem_map.get(key, 0.0) + w

    def connect_gap_ring(cells, w):
        k = len(cells)
        if k < 2:
            return
        for idx in range(k):
            u = cells[idx]
            v = cells[(idx + 1) % k]
            if u != v:
                a = u if u < v else v
                b = v if u < v else u
                gap_map[(a, b)] = float(w)

    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]

    set_params(awcl, 25.0, -75.0, -45.0, 0.50, 0.0, 60.0)
    set_params(awcr, 25.0, -75.0, -45.0, 0.50, 0.0, 60.0)
    set_params(idx_ant, 25.0, -75.0, -48.0, 0.50, 0.0, 60.0)
    set_params(idx_post, 25.0, -75.0, -48.0, 0.50, 0.0, 60.0)
    set_params(asel, 30.0, -75.0, -55.0, 0.18, 0.0, 60.0)
    set_params(aser, 30.0, -75.0, -55.0, 0.18, 0.0, 60.0)

    set_params(idx_fwd, 50.0, -44.0, -45.0, 0.25, 0.0, 0.0)
    set_params(idx_bwd, 50.0, -75.0, -45.0, 0.40, 0.0, 0.0)
    set_params(idx_dorsal, 40.0, -45.0, -45.0, 0.15, 0.0, 0.0)
    set_params(idx_ventral, 40.0, -45.0, -45.0, 0.15, 0.0, 0.0)

    osc_p0 = take_inh(4)
    osc_p1 = take_inh(4)
    osc_p2 = take_inh(4)
    osc_p3 = take_inh(4)
    osc_p4 = take_inh(4)
    asel_i = take_inh(4)
    aser_i = take_inh(4)
    cue_any_i = take_inh(4)
    mem_1l_i = take_inh(4)
    mem_1r_i = take_inh(4)
    rev_fwd_i = take_inh(6)
    arrest_i = take_inh(10)
    release_det = take_inh(10)

    mem_1l = take_exc(10)
    mem_1r = take_exc(10)
    arm2_gate = take_exc(4)
    arm2 = take_exc(8)
    dec_ll = take_exc(4)
    dec_rr = take_exc(4)
    dec_lr = take_exc(4)
    dec_rl = take_exc(4)
    same_mem = take_exc(10)
    diff_mem = take_exc(10)

    steer_s_d1 = take_exc(3)
    steer_s_d2 = take_exc(3)
    steer_s_v1 = take_exc(3)
    steer_s_v2 = take_exc(3)
    uturn_s = take_exc(4)

    steer_d_d1 = take_exc(3)
    steer_d_d2 = take_exc(3)
    steer_d_v1 = take_exc(3)
    steer_d_v2 = take_exc(3)
    uturn_d = take_exc(4)

    rev_al = take_exc(6)
    rev_pr = take_exc(6)
    rev_bwd = take_exc(6)
    acc_pl = take_exc(6)
    acc_ar = take_exc(6)
    acc_out = take_exc(8)
    pinch_det = take_exc(12)
    arrest = take_exc(12)

    set_params(osc_p0, 250.0, -35.0, -40.0, 0.60, 3.0, 0.0)
    for stage in [osc_p1, osc_p2, osc_p3, osc_p4]:
        set_params(stage, 250.0, -47.0, -40.0, 0.60, 15.0, 0.0)
    osc_stages = [osc_p0, osc_p1, osc_p2, osc_p3, osc_p4]
    for idx in range(5):
        connect(osc_stages[idx], osc_stages[(idx + 1) % 5], 3.0)
        connect_gap_ring(osc_stages[idx], 0.25)
    connect(osc_p0, idx_ventral, 0.75)
    connect(osc_p4, idx_dorsal, 0.75)

    set_params(asel_i, 25.0, -75.0, -44.0, 0.16, 0.0, 0.0)
    set_params(aser_i, 25.0, -75.0, -44.0, 0.16, 0.0, 0.0)
    connect(asel, asel_i, 1.50)
    connect(aser, aser_i, 1.50)
    connect_gap_ring(asel_i, 0.25)
    connect_gap_ring(aser_i, 0.25)

    set_params(cue_any_i, 20.0, -75.0, -45.0, 0.60, 0.0, 0.0)
    connect(awcl, cue_any_i, 2.00)
    connect(awcr, cue_any_i, 2.00)
    connect_gap_ring(cue_any_i, 0.25)

    set_params(mem_1l, 100.0, -75.0, -40.0, 0.60, 0.0, 0.0)
    set_params(mem_1r, 100.0, -75.0, -40.0, 0.60, 0.0, 0.0)
    connect_rec(mem_1l, 1.60)
    connect_rec(mem_1r, 1.60)
    connect_gap_ring(mem_1l, 0.25)
    connect_gap_ring(mem_1r, 0.25)
    connect(awcl, mem_1l, 1.60)
    connect(awcr, mem_1r, 1.60)

    set_params(mem_1l_i, 25.0, -75.0, -42.0, 0.60, 0.0, 0.0)
    set_params(mem_1r_i, 25.0, -75.0, -42.0, 0.60, 0.0, 0.0)
    connect(mem_1l, mem_1l_i, 2.00)
    connect(mem_1r, mem_1r_i, 2.00)
    connect(mem_1r_i, mem_1l, 4.00)
    connect(mem_1l_i, mem_1r, 4.00)
    connect_gap_ring(mem_1l_i, 0.25)
    connect_gap_ring(mem_1r_i, 0.25)

    set_params(arm2_gate, 120.0, -75.0, -40.0, 0.60, 0.0, 0.0)
    connect(mem_1l, arm2_gate, 1.80)
    connect(mem_1r, arm2_gate, 1.80)
    connect(cue_any_i, arm2_gate, 6.00)
    connect_gap_ring(arm2_gate, 0.25)

    set_params(arm2, 100.0, -75.0, -40.0, 0.60, 0.0, 0.0)
    connect_rec(arm2, 1.60)
    connect(arm2_gate, arm2, 1.60)
    connect_gap_ring(arm2, 0.25)

    for dec in [dec_ll, dec_rr, dec_lr, dec_rl]:
        set_params(dec, 40.0, -75.0, -40.5, 0.80, -15.0, 0.0)
        connect(arm2, dec, 0.50)
        connect_gap_ring(dec, 0.25)

    connect(mem_1l, dec_ll, 0.50)
    connect(awcl, dec_ll, 0.50)
    connect(mem_1r_i, dec_ll, 2.00)

    connect(mem_1r, dec_rr, 0.50)
    connect(awcr, dec_rr, 0.50)
    connect(mem_1l_i, dec_rr, 2.00)

    connect(mem_1l, dec_lr, 0.50)
    connect(awcr, dec_lr, 0.50)
    connect(mem_1r_i, dec_lr, 2.00)

    connect(mem_1r, dec_rl, 0.50)
    connect(awcl, dec_rl, 0.50)
    connect(mem_1l_i, dec_rl, 2.00)

    set_params(same_mem, 80.0, -75.0, -40.0, 0.60, 0.0, 0.0)
    set_params(diff_mem, 80.0, -75.0, -40.0, 0.60, 0.0, 0.0)
    connect_rec(same_mem, 1.60)
    connect_rec(diff_mem, 1.60)
    connect_gap_ring(same_mem, 0.25)
    connect_gap_ring(diff_mem, 0.25)
    connect(dec_ll, same_mem, 1.60)
    connect(dec_rr, same_mem, 1.60)
    connect(dec_lr, diff_mem, 1.60)
    connect(dec_rl, diff_mem, 1.60)

    steer_specs = [
        (steer_s_d1, same_mem, asel, aser_i, osc_p4, osc_p1, idx_dorsal),
        (steer_s_d2, same_mem, aser, asel_i, osc_p0, osc_p3, idx_dorsal),
        (steer_s_v1, same_mem, aser, asel_i, osc_p4, osc_p1, idx_ventral),
        (steer_s_v2, same_mem, asel, aser_i, osc_p0, osc_p3, idx_ventral),
        (steer_d_d1, diff_mem, aser, asel_i, osc_p4, osc_p1, idx_dorsal),
        (steer_d_d2, diff_mem, asel, aser_i, osc_p0, osc_p3, idx_dorsal),
        (steer_d_v1, diff_mem, asel, aser_i, osc_p4, osc_p1, idx_ventral),
        (steer_d_v2, diff_mem, aser, asel_i, osc_p0, osc_p3, idx_ventral),
    ]
    for pop, mode_pop, salt_exc, salt_inh, blk1, blk2, motor_dst in steer_specs:
        set_params(pop, 35.0, -75.0, -22.0, 0.50, -15.0, 0.0)
        connect(mode_pop, pop, 2.60)
        connect(salt_exc, pop, 1.60)
        connect(salt_inh, pop, 1.00)
        connect(blk1, pop, 6.00)
        connect(blk2, pop, 6.00)
        connect(pop, motor_dst, 1.40)
        connect_gap_ring(pop, 0.25)

    set_params(uturn_s, 60.0, -75.0, -20.5, 0.75, -15.0, 0.0)
    connect(same_mem, uturn_s, 2.60)
    connect(aser, uturn_s, 2.40)
    connect(asel_i, uturn_s, 1.00)
    connect(uturn_s, idx_dorsal, 1.00)
    connect_gap_ring(uturn_s, 0.25)

    set_params(uturn_d, 60.0, -75.0, -20.5, 0.75, -15.0, 0.0)
    connect(diff_mem, uturn_d, 2.60)
    connect(asel, uturn_d, 2.40)
    connect(aser_i, uturn_d, 1.00)
    connect(uturn_d, idx_dorsal, 1.00)
    connect_gap_ring(uturn_d, 0.25)

    for pop in [rev_al, rev_pr, acc_pl, acc_ar]:
        set_params(pop, 250.0, -75.0, -41.5, 0.65, -15.0, 0.0)
        connect_gap_ring(pop, 0.25)

    connect(mem_1l, rev_al, 0.80)
    connect(idx_ant, rev_al, 0.80)
    connect(mem_1r, rev_pr, 0.80)
    connect(idx_post, rev_pr, 0.80)

    connect(mem_1l, acc_pl, 0.80)
    connect(idx_post, acc_pl, 0.80)
    connect(mem_1r, acc_ar, 0.80)
    connect(idx_ant, acc_ar, 0.80)

    set_params(rev_bwd, 250.0, -75.0, -50.0, 0.50, 0.0, 0.0)
    set_params(rev_fwd_i, 250.0, -75.0, -50.0, 0.50, 0.0, 0.0)
    connect(rev_al, rev_bwd, 2.00)
    connect(rev_pr, rev_bwd, 2.00)
    connect(rev_al, rev_fwd_i, 2.00)
    connect(rev_pr, rev_fwd_i, 2.00)
    connect(rev_bwd, idx_bwd, 2.50)
    connect(rev_fwd_i, idx_fwd, 5.00)
    connect_gap_ring(rev_bwd, 0.25)
    connect_gap_ring(rev_fwd_i, 0.25)

    set_params(acc_out, 250.0, -75.0, -50.0, 0.50, 0.0, 0.0)
    connect(acc_pl, acc_out, 2.00)
    connect(acc_ar, acc_out, 2.00)
    connect(acc_out, idx_fwd, 2.50)
    connect_gap_ring(acc_out, 0.25)

    set_params(pinch_det, 35.0, -75.0, -41.5, 0.65, -15.0, 0.0)
    connect(idx_ant, pinch_det, 0.80)
    connect(idx_post, pinch_det, 0.80)
    connect_gap_ring(pinch_det, 0.25)

    set_params(release_det, 20.0, -75.0, -41.5, 0.65, -15.0, 0.0)
    connect(awcl, release_det, 0.80)
    connect(awcr, release_det, 0.80)
    connect(release_det, mem_1l, 5.00)
    connect(release_det, mem_1r, 5.00)
    connect_gap_ring(release_det, 0.25)

    set_params(arrest, 80.0, -75.0, -40.0, 0.60, 0.0, 0.0)
    connect_rec(arrest, 1.60)
    connect(pinch_det, arrest, 1.60)
    connect(release_det, arrest, 4.50)
    connect_gap_ring(arrest, 0.25)

    set_params(arrest_i, 50.0, -75.0, -42.0, 0.60, 0.0, 0.0)
    connect(arrest, arrest_i, 2.00)
    connect(arrest_i, idx_fwd, 8.00)
    connect(arrest_i, idx_bwd, 8.00)
    connect_gap_ring(arrest_i, 0.25)

    input_gain = np.where(input_mask, input_gain, 0.0).astype(np.float64)

    chem_items = sorted(chem_map.items())
    chem_src = np.array([k[0] for k, w in chem_items], dtype=np.int32)
    chem_dst = np.array([k[1] for k, w in chem_items], dtype=np.int32)
    chem_w = np.clip(np.array([w for k, w in chem_items], dtype=np.float64), 1e-4, 50.0)

    gap_items = sorted(gap_map.items())
    gap_u = np.array([k[0] for k, w in gap_items], dtype=np.int32)
    gap_v = np.array([k[1] for k, w in gap_items], dtype=np.int32)
    gap_w = np.clip(np.array([w for k, w in gap_items], dtype=np.float64), 1e-4, 50.0)

    def join_lists(list_of_lists):
        out = []
        for sub in list_of_lists:
            for item in sub:
                out.append(int(item))
        return out

    groups = [
        {"family": "B1", "cells": join_lists([same_mem, diff_mem])},
        {"family": "B1", "cells": join_lists([steer_s_d1, steer_s_d2, steer_s_v1, steer_s_v2, uturn_s])},
        {"family": "B2", "cells": join_lists([rev_al, rev_pr])},
        {"family": "B2", "cells": join_lists([rev_bwd, rev_fwd_i])},
        {"family": "B3", "cells": join_lists([pinch_det])},
        {"family": "B3", "cells": join_lists([arrest])},
        {"family": "B4", "cells": join_lists([steer_d_d1, steer_d_d2, steer_d_v1, steer_d_v2, uturn_d])},
        {"family": "B4", "cells": join_lists([acc_pl, acc_ar])},
    ]

    return {
        "parameters": {
            "tau_m": tau_m,
            "e_leak": e_leak,
            "theta": theta,
            "beta": beta,
            "input_gain": input_gain,
            "bias": bias,
        },
        "signs": signs,
        "chem_sources": chem_src,
        "chem_destinations": chem_dst,
        "chem_weights": chem_w,
        "gap_u": gap_u,
        "gap_v": gap_v,
        "gap_weights": gap_w,
        "groups": groups,
    }
