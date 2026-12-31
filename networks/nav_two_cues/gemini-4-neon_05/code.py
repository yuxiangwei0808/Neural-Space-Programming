def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)
    inter_ids = [int(x) for x in context['idx_interneurons']]

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant = [int(x) for x in context['idx_ant_touch']]
    idx_post = [int(x) for x in context['idx_post_touch']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_dors = [int(x) for x in context['idx_motor_dorsal']]
    idx_vent = [int(x) for x in context['idx_motor_ventral']]

    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -75.0, dtype=np.float64)
    theta = np.full(n, -30.0, dtype=np.float64)
    beta = np.full(n, 0.5, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.full(n, -15.0, dtype=np.float64)

    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        fs = int(fixed_signs[i])
        if fs != 0:
            signs[i] = fs

    pos_fixed = [i for i in inter_ids if int(fixed_signs[i]) == 1]
    neg_fixed = [i for i in inter_ids if int(fixed_signs[i]) == -1]
    free_inter = [i for i in inter_ids if int(fixed_signs[i]) == 0]
    ptrs = [0, 0, 0, len(free_inter) - 1]

    def alloc(sign_val, count):
        out = []
        for k in range(count):
            if sign_val > 0:
                if ptrs[0] < len(pos_fixed):
                    cid = pos_fixed[ptrs[0]]
                    ptrs[0] = ptrs[0] + 1
                else:
                    cid = free_inter[ptrs[2]]
                    ptrs[2] = ptrs[2] + 1
                signs[cid] = 1
            else:
                if ptrs[1] < len(neg_fixed):
                    cid = neg_fixed[ptrs[1]]
                    ptrs[1] = ptrs[1] + 1
                else:
                    cid = free_inter[ptrs[3]]
                    ptrs[3] = ptrs[3] - 1
                signs[cid] = -1
            out.append(cid)
        return out

    def set_params(cells, tau, el, th, be, bi):
        for c in cells:
            tau_m[c] = tau
            e_leak[c] = el
            theta[c] = th
            beta[c] = be
            bias[c] = bi

    chem_map = {}
    gap_map = {}

    def connect(srcs, dsts, w):
        for s in srcs:
            for d in dsts:
                if s != d:
                    key = (s, d)
                    chem_map[key] = chem_map.get(key, 0.0) + w

    def add_ring_gap(cells, g):
        m = len(cells)
        for k in range(m):
            u = cells[k]
            v = cells[(k + 1) % m]
            if u != v:
                key = (u, v) if u < v else (v, u)
                gap_map[key] = gap_map.get(key, 0.0) + g

    # Sensory neurons
    for c in idx_cue:
        if bool(input_mask[c]):
            input_gain[c] = 60.0
    set_params(idx_cue, 20.0, -70.0, -40.0, 0.5, 0.0)

    for c in idx_ant:
        if bool(input_mask[c]):
            input_gain[c] = 60.0
    for c in idx_post:
        if bool(input_mask[c]):
            input_gain[c] = 60.0
    set_params(idx_ant, 20.0, -70.0, -45.0, 0.5, 0.0)
    set_params(idx_post, 20.0, -70.0, -45.0, 0.5, 0.0)

    for c in idx_salt:
        if bool(input_mask[c]):
            input_gain[c] = 60.0
    set_params(idx_salt, 80.0, -70.0, -54.5, 0.45, 0.0)

    # Motor readouts
    n_fwd = len(idx_fwd)
    n_cruise = max(1, min(n_fwd - 1, int(round(0.64 * n_fwd)))) if n_fwd >= 2 else n_fwd
    fwd_cruise = idx_fwd[:n_cruise]
    fwd_boost = idx_fwd[n_cruise:]
    set_params(fwd_cruise, 30.0, -35.0, -45.0, 0.6, 15.0)
    set_params(fwd_boost, 30.0, -70.0, -40.0, 0.6, 0.0)
    set_params(idx_bwd, 30.0, -70.0, -40.0, 0.6, 0.0)

    n_dors = len(idx_dors)
    n_turn = max(1, int(round(0.62 * n_dors)))
    dors_turn = idx_dors[:n_turn]
    dors_rest = idx_dors[n_turn:]
    set_params(dors_turn, 30.0, -70.0, -40.0, 0.6, 0.0)
    set_params(dors_rest, 30.0, -75.0, -30.0, 0.6, -15.0)
    set_params(idx_vent, 30.0, -75.0, -30.0, 0.6, -15.0)

    # Module 1: Cue input relays
    l_inh = alloc(-1, 3)
    r_inh = alloc(-1, 3)
    not_l = alloc(-1, 3)
    not_r = alloc(-1, 3)
    set_params(l_inh, 20.0, -70.0, -40.0, 0.6, 0.0)
    set_params(r_inh, 20.0, -70.0, -40.0, 0.6, 0.0)
    set_params(not_l, 20.0, -35.0, -45.0, 0.6, 15.0)
    set_params(not_r, 20.0, -35.0, -45.0, 0.6, 15.0)

    connect(awcl, l_inh, 10.0)
    connect(awcr, r_inh, 10.0)
    connect(l_inh, not_l, 5.5)
    connect(r_inh, not_r, 5.5)

    # Module 2: First-letter distributed latches (M1_L, M1_R) and post-pulse-1 ARM latch
    m1_l = alloc(1, 10)
    m1_r = alloc(1, 10)
    m1_l_inh = alloc(-1, 3)
    m1_r_inh = alloc(-1, 3)
    not_m1_l = alloc(-1, 3)
    not_m1_r = alloc(-1, 3)
    arm = alloc(1, 10)
    arm_inh = alloc(-1, 3)
    not_arm = alloc(-1, 3)

    set_params(m1_l, 250.0, -75.0, -15.0, 0.8, -15.0)
    set_params(m1_r, 250.0, -75.0, -15.0, 0.8, -15.0)
    set_params(m1_l_inh, 30.0, -75.0, -15.0, 0.8, -15.0)
    set_params(m1_r_inh, 30.0, -75.0, -15.0, 0.8, -15.0)
    set_params(not_m1_l, 25.0, -35.0, -45.0, 0.6, 15.0)
    set_params(not_m1_r, 25.0, -35.0, -45.0, 0.6, 15.0)
    set_params(arm, 200.0, -75.0, -22.0, 0.7, -15.0)
    set_params(arm_inh, 30.0, -75.0, -15.0, 0.8, -15.0)
    set_params(not_arm, 25.0, -35.0, -45.0, 0.6, 15.0)

    connect(m1_l, m1_l, 1.1)
    connect(m1_r, m1_r, 1.1)
    add_ring_gap(m1_l, 0.1)
    add_ring_gap(m1_r, 0.1)
    connect(awcl, m1_l, 7.5)
    connect(awcr, m1_r, 7.5)
    connect(m1_r_inh, m1_l, 3.0)
    connect(m1_l_inh, m1_r, 3.0)
    connect(m1_l, m1_l_inh, 0.85)
    connect(m1_r, m1_r_inh, 0.85)
    connect(m1_l_inh, not_m1_l, 5.5)
    connect(m1_r_inh, not_m1_r, 5.5)

    connect(arm, arm, 1.5)
    add_ring_gap(arm, 0.1)
    connect(m1_l, arm, 0.5)
    connect(m1_r, arm, 0.5)
    connect(l_inh, arm, 0.95)
    connect(r_inh, arm, 0.95)
    connect(arm, arm_inh, 0.85)
    connect(arm_inh, not_arm, 5.5)

    # Module 3: Match / Mismatch comparators and distributed latches (G1, G2)
    c_ll = alloc(1, 3)
    c_rr = alloc(1, 3)
    c_lr = alloc(1, 3)
    c_rl = alloc(1, 3)
    m2_same = alloc(1, 10)
    m2_diff = alloc(1, 10)
    m2_same_inh = alloc(-1, 2)
    m2_diff_inh = alloc(-1, 2)
    not_m2_same = alloc(-1, 3)
    not_m2_diff = alloc(-1, 3)

    set_params(c_ll, 40.0, -70.0, -35.0, 0.6, 0.0)
    set_params(c_rr, 40.0, -70.0, -35.0, 0.6, 0.0)
    set_params(c_lr, 40.0, -70.0, -35.0, 0.6, 0.0)
    set_params(c_rl, 40.0, -70.0, -35.0, 0.6, 0.0)
    set_params(m2_same, 80.0, -75.0, -15.0, 0.8, -15.0)
    set_params(m2_diff, 80.0, -75.0, -15.0, 0.8, -15.0)
    set_params(m2_same_inh, 30.0, -75.0, -15.0, 0.8, -15.0)
    set_params(m2_diff_inh, 30.0, -75.0, -15.0, 0.8, -15.0)
    set_params(not_m2_same, 25.0, -35.0, -45.0, 0.6, 15.0)
    set_params(not_m2_diff, 25.0, -35.0, -45.0, 0.6, 15.0)

    connect(awcl, c_ll, 10.0)
    connect(not_arm, c_ll, 8.0)
    connect(not_m1_l, c_ll, 8.0)

    connect(awcr, c_rr, 10.0)
    connect(not_arm, c_rr, 8.0)
    connect(not_m1_r, c_rr, 8.0)

    connect(awcr, c_lr, 10.0)
    connect(not_arm, c_lr, 8.0)
    connect(not_m1_l, c_lr, 8.0)

    connect(awcl, c_rl, 10.0)
    connect(not_arm, c_rl, 8.0)
    connect(not_m1_r, c_rl, 8.0)

    connect(m2_same, m2_same, 1.1)
    connect(m2_diff, m2_diff, 1.1)
    add_ring_gap(m2_same, 0.1)
    add_ring_gap(m2_diff, 0.1)
    connect(c_ll, m2_same, 3.5)
    connect(c_rr, m2_same, 3.5)
    connect(c_lr, m2_diff, 3.5)
    connect(c_rl, m2_diff, 3.5)
    connect(m2_diff_inh, m2_same, 6.0)
    connect(m2_same_inh, m2_diff, 6.0)
    connect(m2_same, m2_same_inh, 0.85)
    connect(m2_diff, m2_diff_inh, 0.85)
    connect(m2_same_inh, not_m2_same, 8.0)
    connect(m2_diff_inh, not_m2_diff, 8.0)

    # Module 4: Salt detectors, unresolved-word spin guard, and falling-edge peak-locking turn latch (G7)
    asel_hi = alloc(1, 3)
    aser_hi = alloc(1, 3)
    asel_lo_inh = alloc(-1, 3)
    aser_lo_inh = alloc(-1, 3)
    bad_att = alloc(1, 3)
    bad_rep = alloc(1, 3)
    seen_good_att = alloc(1, 3)
    seen_good_rep = alloc(1, 3)
    stop_att = alloc(-1, 3)
    stop_rep = alloc(-1, 3)
    turn_latch = alloc(1, 10)
    turn_inh = alloc(-1, 3)
    not_turn = alloc(-1, 3)
    fail_spin = alloc(1, 4)

    set_params(asel_hi, 40.0, -75.0, -20.0, 0.8, -15.0)
    set_params(aser_hi, 40.0, -75.0, -20.0, 0.8, -15.0)
    set_params(asel_lo_inh, 40.0, -75.0, -20.0, 0.8, -15.0)
    set_params(aser_lo_inh, 40.0, -75.0, -20.0, 0.8, -15.0)
    set_params(bad_att, 30.0, -70.0, -35.0, 0.6, 0.0)
    set_params(bad_rep, 30.0, -70.0, -35.0, 0.6, 0.0)
    set_params(seen_good_att, 80.0, -70.0, -35.0, 0.6, 0.0)
    set_params(seen_good_rep, 80.0, -70.0, -35.0, 0.6, 0.0)
    set_params(stop_att, 60.0, -70.0, -35.0, 0.6, 0.0)
    set_params(stop_rep, 60.0, -70.0, -35.0, 0.6, 0.0)
    set_params(turn_latch, 40.0, -75.0, -15.0, 0.8, -15.0)
    set_params(turn_inh, 30.0, -75.0, -15.0, 0.8, -15.0)
    set_params(not_turn, 25.0, -35.0, -45.0, 0.6, 15.0)
    set_params(fail_spin, 40.0, -70.0, -35.0, 0.6, 0.0)

    connect(asel, asel_hi, 9.2)
    connect(aser, aser_hi, 9.2)
    connect(asel, asel_lo_inh, 13.5)
    connect(aser, aser_lo_inh, 13.5)

    connect(aser_hi, bad_att, 3.5)
    connect(not_m2_same, bad_att, 8.0)
    connect(asel_hi, bad_rep, 3.5)
    connect(not_m2_diff, bad_rep, 8.0)

    connect(seen_good_att, seen_good_att, 5.0)
    connect(asel_hi, seen_good_att, 3.5)
    connect(not_m2_same, seen_good_att, 10.0)
    connect(not_turn, seen_good_att, 13.5)

    connect(seen_good_rep, seen_good_rep, 5.0)
    connect(aser_hi, seen_good_rep, 3.5)
    connect(not_m2_diff, seen_good_rep, 10.0)
    connect(not_turn, seen_good_rep, 13.5)

    connect(seen_good_att, stop_att, 3.5)
    connect(asel_lo_inh, stop_att, 10.0)
    connect(seen_good_rep, stop_rep, 3.5)
    connect(aser_lo_inh, stop_rep, 10.0)

    connect(turn_latch, turn_latch, 1.1)
    add_ring_gap(turn_latch, 0.1)
    connect(bad_att, turn_latch, 3.5)
    connect(bad_rep, turn_latch, 3.5)
    connect(stop_att, turn_latch, 11.0)
    connect(stop_rep, turn_latch, 11.0)
    connect(turn_latch, turn_inh, 0.85)
    connect(turn_inh, not_turn, 5.5)
    connect(turn_latch, dors_turn, 1.5)

    # Active tight circling when armed without a resolved match/mismatch latch
    connect(arm, fail_spin, 1.0)
    connect(m2_same_inh, fail_spin, 12.0)
    connect(m2_diff_inh, fail_spin, 12.0)
    connect(fail_spin, dors_turn, 2.5)

    # Module 5: Touch relays, context-gated routing (G3, G4), and motor drivers (G8)
    ant_det = alloc(1, 3)
    post_det = alloc(1, 3)
    ant_inh = alloc(-1, 3)
    post_inh = alloc(-1, 3)
    gate_l_ant = alloc(1, 4)
    gate_r_post = alloc(1, 4)
    gate_l_post = alloc(1, 4)
    gate_r_ant = alloc(1, 4)
    rev_driver = alloc(1, 8)
    rev_inh = alloc(-1, 4)
    acc_driver = alloc(1, 4)

    set_params(ant_det, 20.0, -70.0, -35.0, 0.6, 0.0)
    set_params(post_det, 20.0, -70.0, -35.0, 0.6, 0.0)
    set_params(ant_inh, 20.0, -70.0, -35.0, 0.6, 0.0)
    set_params(post_inh, 20.0, -70.0, -35.0, 0.6, 0.0)
    set_params(gate_l_ant, 30.0, -70.0, -35.0, 0.6, 0.0)
    set_params(gate_r_post, 30.0, -70.0, -35.0, 0.6, 0.0)
    set_params(gate_l_post, 30.0, -70.0, -35.0, 0.6, 0.0)
    set_params(gate_r_ant, 30.0, -70.0, -35.0, 0.6, 0.0)
    set_params(rev_driver, 250.0, -70.0, -45.0, 0.6, 0.0)
    set_params(rev_inh, 30.0, -70.0, -40.0, 0.6, 0.0)
    set_params(acc_driver, 250.0, -70.0, -45.0, 0.6, 0.0)

    w_ant = 12.0 / float(max(1, len(idx_ant)))
    w_post = 12.0 / float(max(1, len(idx_post)))
    connect(idx_ant, ant_det, w_ant)
    connect(idx_ant, ant_inh, w_ant)
    connect(idx_post, post_det, w_post)
    connect(idx_post, post_inh, w_post)

    connect(ant_det, gate_l_ant, 4.0)
    connect(not_m1_l, gate_l_ant, 10.0)
    connect(post_det, gate_r_post, 4.0)
    connect(not_m1_r, gate_r_post, 10.0)

    connect(post_det, gate_l_post, 4.0)
    connect(not_m1_l, gate_l_post, 10.0)
    connect(ant_det, gate_r_ant, 4.0)
    connect(not_m1_r, gate_r_ant, 10.0)

    connect(gate_l_ant, rev_driver, 2.5)
    connect(gate_r_post, rev_driver, 2.5)
    connect(rev_driver, rev_inh, 1.5)
    connect(rev_driver, idx_bwd, 1.8)
    connect(rev_inh, idx_fwd, 6.0)
    connect(rev_inh, dors_turn, 9.0)
    connect(rev_inh, bad_att, 6.0)
    connect(rev_inh, bad_rep, 6.0)

    connect(gate_l_post, acc_driver, 2.5)
    connect(gate_r_ant, acc_driver, 2.5)
    connect(acc_driver, fwd_boost, 3.0)

    # Module 6: Pinch coincidence arrest (G5, G6) and dual-cue release
    not_ant = alloc(-1, 3)
    not_post = alloc(-1, 3)
    pinch_det = alloc(1, 8)
    rel_det = alloc(-1, 4)
    arrest = alloc(1, 10)
    arrest_inh = alloc(-1, 4)

    set_params(not_ant, 20.0, -35.0, -45.0, 0.6, 15.0)
    set_params(not_post, 20.0, -35.0, -45.0, 0.6, 15.0)
    set_params(pinch_det, 30.0, -70.0, -35.0, 0.6, 0.0)
    set_params(rel_det, 30.0, -70.0, -35.0, 0.6, 0.0)
    set_params(arrest, 40.0, -75.0, -15.0, 0.8, -15.0)
    set_params(arrest_inh, 30.0, -75.0, -15.0, 0.8, -15.0)

    connect(ant_inh, not_ant, 5.5)
    connect(post_inh, not_post, 5.5)
    connect(ant_det, pinch_det, 2.0)
    connect(post_det, pinch_det, 2.0)
    connect(not_ant, pinch_det, 10.0)
    connect(not_post, pinch_det, 10.0)

    connect(awcl, rel_det, 6.0)
    connect(awcr, rel_det, 6.0)
    connect(not_l, rel_det, 10.0)
    connect(not_r, rel_det, 10.0)

    connect(arrest, arrest, 1.1)
    add_ring_gap(arrest, 0.1)
    connect(pinch_det, arrest, 1.5)
    connect(rel_det, arrest, 8.0)
    connect(arrest, arrest_inh, 0.85)

    connect(arrest_inh, idx_fwd, 6.0)
    connect(arrest_inh, idx_bwd, 9.0)
    connect(arrest_inh, dors_turn, 9.0)
    connect(arrest_inh, turn_latch, 8.0)
    connect(arrest_inh, fail_spin, 8.0)
    connect(arrest_inh, bad_att, 6.0)
    connect(arrest_inh, bad_rep, 6.0)
    connect(arrest_inh, gate_l_ant, 8.0)
    connect(arrest_inh, gate_r_post, 8.0)
    connect(arrest_inh, gate_l_post, 8.0)
    connect(arrest_inh, gate_r_ant, 8.0)

    chem_keys = sorted(chem_map.keys())
    chem_sources = np.array([k[0] for k in chem_keys], dtype=np.int32)
    chem_destinations = np.array([k[1] for k in chem_keys], dtype=np.int32)
    chem_weights = np.clip(np.array([chem_map[k] for k in chem_keys], dtype=np.float64), 1e-6, 50.0)

    gap_keys = sorted(gap_map.keys())
    gap_u = np.array([k[0] for k in gap_keys], dtype=np.int32)
    gap_v = np.array([k[1] for k in gap_keys], dtype=np.int32)
    gap_weights = np.clip(np.array([gap_map[k] for k in gap_keys], dtype=np.float64), 1e-6, 50.0)

    groups = [
        {'family': 'B1', 'cells': list(m2_same)},
        {'family': 'B1', 'cells': list(m2_diff)},
        {'family': 'B2', 'cells': list(gate_l_ant) + list(gate_r_post)},
        {'family': 'B2', 'cells': list(gate_l_post) + list(gate_r_ant)},
        {'family': 'B3', 'cells': list(pinch_det)},
        {'family': 'B3', 'cells': list(arrest)},
        {'family': 'B4', 'cells': list(turn_latch)},
        {'family': 'B4', 'cells': list(rev_driver)},
    ]

    return {
        'parameters': {
            'tau_m': tau_m,
            'e_leak': e_leak,
            'theta': theta,
            'beta': beta,
            'input_gain': input_gain,
            'bias': bias,
        },
        'signs': signs,
        'chem_sources': chem_sources,
        'chem_destinations': chem_destinations,
        'chem_weights': chem_weights,
        'gap_u': gap_u,
        'gap_v': gap_v,
        'gap_weights': gap_weights,
        'groups': groups,
    }
