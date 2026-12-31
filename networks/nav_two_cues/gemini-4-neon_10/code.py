def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant = [int(x) for x in context['idx_ant_touch']]
    idx_post = [int(x) for x in context['idx_post_touch']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    idx_ventral = [int(x) for x in context['idx_motor_ventral']]
    idx_inter = sorted([int(x) for x in context['idx_interneurons']])

    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]

    tau_m = np.full(n, 40.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -45.0, dtype=np.float64)
    beta = np.full(n, 0.40, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.ones(n, dtype=np.int8)

    for i in range(n):
        fs = int(fixed_signs[i])
        if fs != 0:
            signs[i] = fs
        else:
            signs[i] = 1

    inter_pos = [i for i in idx_inter if int(fixed_signs[i]) == 1]
    inter_neg = [i for i in idx_inter if int(fixed_signs[i]) == -1]
    inter_free = [i for i in idx_inter if int(fixed_signs[i]) == 0]

    need_exc_total = 183
    need_exc_free = need_exc_total - len(inter_pos)
    exc_pool = inter_pos + inter_free[:need_exc_free]
    inh_pool = inter_neg + inter_free[need_exc_free:]

    for i in exc_pool:
        signs[i] = 1
    for i in inh_pool:
        signs[i] = -1

    cursors = [0, 0]

    def take_exc(count):
        start = cursors[0]
        cursors[0] = start + count
        return exc_pool[start:start + count]

    def take_inh(count):
        start = cursors[1]
        cursors[1] = start + count
        return inh_pool[start:start + count]

    def set_params(cells, tm, el, th, bt, bs, ig=0.0):
        for c in cells:
            tau_m[c] = tm
            e_leak[c] = el
            theta[c] = th
            beta[c] = bt
            bias[c] = bs
            if bool(input_mask[c]):
                input_gain[c] = ig
            else:
                input_gain[c] = 0.0

    chem_map = {}
    gap_map = {}

    def add_chem(srcs, dsts, total_w):
        ns = len(srcs)
        if ns == 0 or len(dsts) == 0 or total_w <= 0.0:
            return
        w = float(total_w) / float(ns)
        for s in srcs:
            for d in dsts:
                if s != d:
                    key = (s, d)
                    chem_map[key] = chem_map.get(key, 0.0) + w

    def add_clique(cells, total_w):
        nc = len(cells)
        if nc <= 1 or total_w <= 0.0:
            return
        w = float(total_w) / float(nc - 1)
        for u in cells:
            for v in cells:
                if u != v:
                    key = (u, v)
                    chem_map[key] = chem_map.get(key, 0.0) + w

    def add_gap_clique(cells, total_g):
        nc = len(cells)
        if nc <= 1 or total_g <= 0.0:
            return
        g = float(total_g) / float(nc - 1)
        for idx_a in range(nc):
            u = cells[idx_a]
            for idx_b in range(idx_a + 1, nc):
                v = cells[idx_b]
                if u < v:
                    key = (u, v)
                else:
                    key = (v, u)
                gap_map[key] = gap_map.get(key, 0.0) + g

    # Sensory neurons
    set_params(idx_salt, 25.0, -70.0, -55.0, 0.30, 0.0, 60.0)
    set_params(idx_ant, 20.0, -70.0, -40.0, 0.40, 0.0, 60.0)
    set_params(idx_post, 20.0, -70.0, -40.0, 0.40, 0.0, 60.0)
    set_params(idx_cue, 20.0, -70.0, -40.0, 0.40, 0.0, 60.0)

    # Motor readout neurons (SMDD/SMDV have input_gain=0 so head CPG + steering control phi cleanly)
    set_params(idx_fwd, 40.0, -50.0, -50.0, 0.25, 1.0, 0.0)
    set_params(idx_bwd, 40.0, -70.0, -45.0, 0.35, 0.0, 0.0)
    set_params(idx_dorsal, 30.0, -65.0, -42.0, 0.20, 0.0, 0.0)
    set_params(idx_ventral, 30.0, -65.0, -42.0, 0.20, 0.0, 0.0)

    # --- Subsystem A: Event-driven Cue Word FSM (First-Letter + Match/Mismatch Latches) ---
    cue_any_inh = take_inh(6)
    f_left = take_exc(10)
    f_right = take_exc(10)
    f_left_inh = take_inh(6)
    f_right_inh = take_inh(6)
    arm = take_exc(10)
    awcl_2 = take_exc(6)
    awcr_2 = take_exc(6)
    g_ll = take_exc(4)
    g_rr = take_exc(4)
    g_lr = take_exc(4)
    g_rl = take_exc(4)
    m_match = take_exc(10)
    m_mismatch = take_exc(10)

    set_params(cue_any_inh, 20.0, -65.0, -45.0, 0.40, 0.0)
    set_params(f_left, 80.0, -75.0, -35.0, 0.50, -10.0)
    set_params(f_right, 80.0, -75.0, -35.0, 0.50, -10.0)
    set_params(f_left_inh, 30.0, -65.0, -45.0, 0.40, 0.0)
    set_params(f_right_inh, 30.0, -65.0, -45.0, 0.40, 0.0)
    set_params(arm, 200.0, -75.0, -35.0, 0.50, -10.0)
    set_params(awcl_2, 30.0, -75.0, -36.0, 0.60, -15.0)
    set_params(awcr_2, 30.0, -75.0, -36.0, 0.60, -15.0)
    set_params(g_ll, 30.0, -75.0, -36.0, 0.60, -15.0)
    set_params(g_rr, 30.0, -75.0, -36.0, 0.60, -15.0)
    set_params(g_lr, 30.0, -75.0, -36.0, 0.60, -15.0)
    set_params(g_rl, 30.0, -75.0, -36.0, 0.60, -15.0)
    set_params(m_match, 50.0, -75.0, -35.0, 0.50, -10.0)
    set_params(m_mismatch, 50.0, -75.0, -35.0, 0.50, -10.0)

    add_chem(awcl, cue_any_inh, 3.0)
    add_chem(awcr, cue_any_inh, 3.0)

    add_clique(f_left, 2.5)
    add_gap_clique(f_left, 0.25)
    add_clique(f_right, 2.5)
    add_gap_clique(f_right, 0.25)
    add_chem(awcl, f_left, 2.5)
    add_chem(awcr, f_right, 2.5)
    add_chem(f_left, f_left_inh, 3.0)
    add_chem(f_right, f_right_inh, 3.0)
    add_chem(f_left_inh, f_right, 8.0)
    add_chem(f_right_inh, f_left, 8.0)

    add_clique(arm, 10.0)
    add_gap_clique(arm, 0.25)
    add_chem(f_left, arm, 2.5)
    add_chem(f_right, arm, 2.5)
    add_chem(cue_any_inh, arm, 4.0)

    add_chem(arm, awcl_2, 1.0)
    add_chem(awcl, awcl_2, 1.0)
    add_chem(arm, awcr_2, 1.0)
    add_chem(awcr, awcr_2, 1.0)

    add_chem(f_left, g_ll, 1.0)
    add_chem(awcl_2, g_ll, 1.0)
    add_chem(f_right, g_rr, 1.0)
    add_chem(awcr_2, g_rr, 1.0)
    add_chem(f_left, g_lr, 1.0)
    add_chem(awcr_2, g_lr, 1.0)
    add_chem(f_right, g_rl, 1.0)
    add_chem(awcl_2, g_rl, 1.0)

    add_clique(m_match, 2.5)
    add_gap_clique(m_match, 0.25)
    add_clique(m_mismatch, 2.5)
    add_gap_clique(m_mismatch, 0.25)
    add_chem(g_ll, m_match, 3.0)
    add_chem(g_rr, m_match, 3.0)
    add_chem(g_lr, m_mismatch, 3.0)
    add_chem(g_rl, m_mismatch, 3.0)

    # --- Subsystem B: 5-Stage Inhibitory Ring Head CPG + Match/Mismatch Salt Klinotaxis ---
    ring = [take_inh(4), take_inh(4), take_inh(4), take_inh(4), take_inh(4)]
    ring_el = [-44.2, -45.4, -44.6, -45.2, -44.8]
    for idx_r in range(5):
        set_params(ring[idx_r], 250.0, ring_el[idx_r], -35.0, 0.50, 15.0)
        add_gap_clique(ring[idx_r], 0.25)
    for idx_r in range(5):
        add_chem(ring[idx_r], ring[(idx_r + 1) % 5], 4.0)

    osc_d = take_exc(6)
    osc_v = take_exc(6)
    set_params(osc_d, 30.0, -35.0, -45.0, 0.40, 10.0)
    set_params(osc_v, 30.0, -35.0, -45.0, 0.40, 10.0)
    add_chem(ring[1], osc_d, 4.0)
    add_chem(ring[4], osc_d, 4.0)
    add_chem(ring[0], osc_v, 4.0)
    add_chem(ring[3], osc_v, 4.0)
    add_chem(osc_d, idx_dorsal, 0.55)
    add_chem(osc_v, idx_ventral, 0.55)

    asel_inh = take_inh(4)
    aser_inh = take_inh(4)
    set_params(asel_inh, 25.0, -75.0, -40.0, 0.50, -15.0)
    set_params(aser_inh, 25.0, -75.0, -40.0, 0.50, -15.0)
    add_chem(asel, asel_inh, 2.0)
    add_chem(aser, aser_inh, 2.0)

    att_dd = take_exc(4)
    att_dv = take_exc(4)
    att_vv = take_exc(4)
    att_vd = take_exc(4)
    att_pturn = take_exc(4)
    for pop in [att_dd, att_dv, att_vv, att_vd]:
        set_params(pop, 25.0, -75.0, -33.0, 0.50, -15.0)
    set_params(att_pturn, 60.0, -75.0, -33.0, 0.50, -15.0)

    add_chem(m_match, att_dd, 1.2)
    add_chem(asel, att_dd, 1.2)
    add_chem(ring[1], att_dd, 8.0)
    add_chem(ring[4], att_dd, 8.0)
    add_chem(att_dd, idx_dorsal, 0.70)

    add_chem(m_match, att_dv, 1.2)
    add_chem(aser, att_dv, 1.2)
    add_chem(ring[0], att_dv, 8.0)
    add_chem(ring[3], att_dv, 8.0)
    add_chem(att_dv, idx_dorsal, 0.45)

    add_chem(m_match, att_vv, 1.2)
    add_chem(asel, att_vv, 1.2)
    add_chem(ring[0], att_vv, 8.0)
    add_chem(ring[3], att_vv, 8.0)
    add_chem(att_vv, idx_ventral, 0.70)

    add_chem(m_match, att_vd, 1.2)
    add_chem(aser, att_vd, 1.2)
    add_chem(ring[1], att_vd, 8.0)
    add_chem(ring[4], att_vd, 8.0)
    add_chem(att_vd, idx_ventral, 0.45)

    add_chem(m_match, att_pturn, 1.2)
    add_chem(aser, att_pturn, 1.2)
    add_chem(asel_inh, att_pturn, 4.0)
    add_chem(att_pturn, idx_dorsal, 0.18)

    avo_dd = take_exc(4)
    avo_dv = take_exc(4)
    avo_vv = take_exc(4)
    avo_vd = take_exc(4)
    avo_pturn = take_exc(4)
    for pop in [avo_dd, avo_dv, avo_vv, avo_vd]:
        set_params(pop, 25.0, -75.0, -33.0, 0.50, -15.0)
    set_params(avo_pturn, 60.0, -75.0, -33.0, 0.50, -15.0)

    add_chem(m_mismatch, avo_dd, 1.2)
    add_chem(aser, avo_dd, 1.2)
    add_chem(ring[1], avo_dd, 8.0)
    add_chem(ring[4], avo_dd, 8.0)
    add_chem(avo_dd, idx_dorsal, 0.70)

    add_chem(m_mismatch, avo_dv, 1.2)
    add_chem(asel, avo_dv, 1.2)
    add_chem(ring[0], avo_dv, 8.0)
    add_chem(ring[3], avo_dv, 8.0)
    add_chem(avo_dv, idx_dorsal, 0.45)

    add_chem(m_mismatch, avo_vv, 1.2)
    add_chem(aser, avo_vv, 1.2)
    add_chem(ring[0], avo_vv, 8.0)
    add_chem(ring[3], avo_vv, 8.0)
    add_chem(avo_vv, idx_ventral, 0.70)

    add_chem(m_mismatch, avo_vd, 1.2)
    add_chem(asel, avo_vd, 1.2)
    add_chem(ring[1], avo_vd, 8.0)
    add_chem(ring[4], avo_vd, 8.0)
    add_chem(avo_vd, idx_ventral, 0.45)

    add_chem(m_mismatch, avo_pturn, 1.2)
    add_chem(asel, avo_pturn, 1.2)
    add_chem(aser_inh, avo_pturn, 4.0)
    add_chem(avo_pturn, idx_dorsal, 0.18)

    # --- Subsystem C: Context-Gated Touch Reversal & Acceleration (B2 & B4) ---
    ant_rev = take_exc(6)
    ant_acc = take_exc(6)
    post_acc = take_exc(6)
    post_rev = take_exc(6)
    rev_exc = take_exc(6)
    rev_inh = take_inh(6)
    acc_exc = take_exc(6)

    for pop in [ant_rev, ant_acc, post_acc, post_rev]:
        set_params(pop, 30.0, -75.0, -36.0, 0.60, -15.0)
    for pop in [rev_exc, rev_inh, acc_exc]:
        set_params(pop, 250.0, -65.0, -45.0, 0.40, 0.0)

    add_chem(idx_ant, ant_rev, 1.0)
    add_chem(f_left, ant_rev, 1.0)
    add_chem(idx_ant, ant_acc, 1.0)
    add_chem(f_right, ant_acc, 1.0)

    add_chem(idx_post, post_acc, 1.0)
    add_chem(f_left, post_acc, 1.0)
    add_chem(idx_post, post_rev, 1.0)
    add_chem(f_right, post_rev, 1.0)

    add_chem(ant_rev, rev_exc, 3.0)
    add_chem(post_rev, rev_exc, 3.0)
    add_chem(ant_rev, rev_inh, 3.0)
    add_chem(post_rev, rev_inh, 3.0)
    add_chem(ant_acc, acc_exc, 3.0)
    add_chem(post_acc, acc_exc, 3.0)

    add_chem(rev_exc, idx_bwd, 3.5)
    add_chem(rev_inh, idx_fwd, 6.0)
    add_chem(acc_exc, idx_fwd, 4.0)

    # --- Subsystem D: B3 Pinch Arrest Latch & Dual-Cue Release ---
    pinch_det = take_exc(8)
    arrest = take_exc(6)
    arrest_inh = take_inh(6)
    dual_cue = take_exc(3)
    dual_cue_inh = take_inh(3)

    set_params(pinch_det, 30.0, -75.0, -36.0, 0.60, -15.0)
    set_params(arrest, 50.0, -75.0, -35.0, 0.50, -10.0)
    set_params(arrest_inh, 30.0, -65.0, -45.0, 0.40, 0.0)
    set_params(dual_cue, 20.0, -75.0, -36.0, 0.60, -15.0)
    set_params(dual_cue_inh, 20.0, -65.0, -45.0, 0.40, 0.0)

    add_chem(idx_ant, pinch_det, 1.0)
    add_chem(idx_post, pinch_det, 1.0)

    add_clique(arrest, 2.5)
    add_gap_clique(arrest, 0.25)
    add_chem(pinch_det, arrest, 3.0)
    add_chem(arrest, arrest_inh, 3.0)
    add_chem(arrest_inh, idx_fwd, 8.0)
    add_chem(arrest_inh, rev_exc, 8.0)
    add_chem(arrest_inh, acc_exc, 8.0)

    add_chem(awcl, dual_cue, 1.0)
    add_chem(awcr, dual_cue, 1.0)
    add_chem(dual_cue, dual_cue_inh, 3.0)
    add_chem(dual_cue_inh, arrest, 8.0)
    add_chem(dual_cue_inh, f_left, 8.0)
    add_chem(dual_cue_inh, f_right, 8.0)

    # Final safety clamp on input_gain
    input_gain = np.where(input_mask, input_gain, 0.0)

    chem_items = sorted(chem_map.items())
    chem_sources = np.array([item[0][0] for item in chem_items], dtype=np.int32)
    chem_destinations = np.array([item[0][1] for item in chem_items], dtype=np.int32)
    chem_weights = np.clip(np.array([item[1] for item in chem_items], dtype=np.float64), 1e-4, 50.0)

    gap_items = sorted(gap_map.items())
    gap_u = np.array([item[0][0] for item in gap_items], dtype=np.int32)
    gap_v = np.array([item[0][1] for item in gap_items], dtype=np.int32)
    gap_weights = np.clip(np.array([item[1] for item in gap_items], dtype=np.float64), 1e-4, 50.0)

    groups = [
        {'family': 'B1', 'cells': m_match + m_mismatch},
        {'family': 'B1', 'cells': att_dd + att_dv + att_vv + att_vd + att_pturn},
        {'family': 'B4', 'cells': avo_dd + avo_dv + avo_vv + avo_vd + avo_pturn},
        {'family': 'B2', 'cells': ant_rev + ant_acc},
        {'family': 'B2', 'cells': post_acc + post_rev},
        {'family': 'B4', 'cells': rev_exc + rev_inh + acc_exc},
        {'family': 'B3', 'cells': pinch_det},
        {'family': 'B3', 'cells': arrest + arrest_inh},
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
