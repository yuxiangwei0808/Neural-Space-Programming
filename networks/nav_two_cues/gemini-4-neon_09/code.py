def build(context):
    n = int(context['n'])
    fixed_signs = context['fixed_signs']
    input_mask = context['input_mask']

    tau_m = np.full(n, 60.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -15.0, dtype=np.float64)
    beta = np.full(n, 0.05, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.ones(n, dtype=np.int8)

    for idx in range(n):
        fs = int(fixed_signs[idx])
        if fs != 0:
            signs[idx] = fs

    exc_fixed = []
    inh_fixed = []
    flex_cells = []
    for raw_idx in context['idx_interneurons']:
        cid = int(raw_idx)
        fs = int(fixed_signs[cid])
        if fs == 1:
            exc_fixed.append(cid)
        elif fs == -1:
            inh_fixed.append(cid)
        else:
            flex_cells.append(cid)

    cursors = {'e': 0, 'i': 0, 'f': 0}

    def alloc_exc(count):
        out = []
        for k in range(count):
            if cursors['e'] < len(exc_fixed):
                cid = exc_fixed[cursors['e']]
                cursors['e'] = cursors['e'] + 1
            else:
                cid = flex_cells[cursors['f']]
                cursors['f'] = cursors['f'] + 1
                signs[cid] = 1
            out.append(cid)
        return out

    def alloc_inh(count):
        out = []
        for k in range(count):
            if cursors['i'] < len(inh_fixed):
                cid = inh_fixed[cursors['i']]
                cursors['i'] = cursors['i'] + 1
            else:
                cid = flex_cells[cursors['f']]
                cursors['f'] = cursors['f'] + 1
                signs[cid] = -1
            out.append(cid)
        return out

    def set_params(cells, tm, el, th, bt, bs, ig=0.0):
        for cid in cells:
            tau_m[cid] = tm
            e_leak[cid] = el
            theta[cid] = th
            beta[cid] = bt
            bias[cid] = bs
            if bool(input_mask[cid]):
                input_gain[cid] = ig

    chem_map = {}
    gap_map = {}

    def connect_all(srcs, dsts, total_weight):
        if len(srcs) == 0 or len(dsts) == 0:
            return
        w_each = float(total_weight) / float(len(srcs))
        for u in srcs:
            for v in dsts:
                if u != v:
                    key = (int(u), int(v))
                    chem_map[key] = chem_map.get(key, 0.0) + w_each

    def connect_self_latch(cells, total_self_weight, ring_gap=0.15):
        m = len(cells)
        if m < 2:
            return
        w_each = float(total_self_weight) / float(m - 1)
        for u in cells:
            for v in cells:
                if u != v:
                    key = (int(u), int(v))
                    chem_map[key] = chem_map.get(key, 0.0) + w_each
        if ring_gap > 0.0:
            for pos in range(m):
                u = int(cells[pos])
                v = int(cells[(pos + 1) % m])
                if u != v:
                    pair = (u, v) if u < v else (v, u)
                    gap_map[pair] = gap_map.get(pair, 0.0) + float(ring_gap)

    # Sensory and motor index lists
    asel = [int(context['idx_salt'][0])]
    aser = [int(context['idx_salt'][1])]
    ant_touch = [int(x) for x in context['idx_ant_touch']]
    post_touch = [int(x) for x in context['idx_post_touch']]
    awcl = [int(context['idx_cue'][0])]
    awcr = [int(context['idx_cue'][1])]
    motor_fwd = [int(x) for x in context['idx_motor_fwd']]
    motor_bwd = [int(x) for x in context['idx_motor_bwd']]
    motor_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    motor_ventral = [int(x) for x in context['idx_motor_ventral']]

    # 1. Sensory parameters
    set_params(asel, 30.0, -65.0, -50.0, 0.12, 0.0, 60.0)
    set_params(aser, 30.0, -65.0, -50.0, 0.12, 0.0, 60.0)
    set_params(ant_touch, 30.0, -65.0, -40.0, 0.50, 0.0, 50.0)
    set_params(post_touch, 30.0, -65.0, -40.0, 0.50, 0.0, 50.0)
    set_params(awcl, 20.0, -65.0, -40.0, 0.50, 0.0, 50.0)
    set_params(awcr, 20.0, -65.0, -40.0, 0.50, 0.0, 50.0)

    # 2. Motor parameters (stretch SMD gain stays 0.0)
    set_params(motor_fwd, 40.0, -45.0, -39.0, 0.19, 10.0, 0.0)
    set_params(motor_bwd, 40.0, -65.0, -35.0, 0.35, 0.0, 0.0)
    set_params(motor_ventral, 30.0, -65.0, -25.0, 0.40, 0.0, 0.0)

    n_dorsal_act = max(1, int(round(0.55 * len(motor_dorsal))))
    if n_dorsal_act > len(motor_dorsal):
        n_dorsal_act = len(motor_dorsal)
    dorsal_active = motor_dorsal[:n_dorsal_act]
    dorsal_silent = motor_dorsal[n_dorsal_act:]
    set_params(dorsal_active, 30.0, -35.0, -45.0, 0.40, 15.0, 0.0)
    set_params(dorsal_silent, 30.0, -65.0, -25.0, 0.40, 0.0, 0.0)

    # 3. Allocate 8 disjoint declared groups (16 interneurons each = 128 cells)
    attract_go = alloc_inh(16)        # Group 1 (B1)
    repel_go = alloc_inh(16)          # Group 2 (B1)
    l_ant_rev = alloc_exc(8)          # Group 3 (B2)
    l_post_acc = alloc_exc(8)         # Group 3 (B2)
    r_ant_acc = alloc_exc(8)          # Group 4 (B2)
    r_post_rev = alloc_exc(8)         # Group 4 (B2)
    pinch_det = alloc_exc(16)         # Group 5 (B3)
    arrest_latch = alloc_exc(12)      # Group 6 (B3)
    arrest_brake = alloc_inh(4)       # Group 6 (B3)
    lat_l1 = alloc_exc(8)             # Group 7 (B4)
    lat_r1 = alloc_exc(8)             # Group 7 (B4)
    lat_match = alloc_exc(8)          # Group 8 (B4)
    lat_mismatch = alloc_exc(8)       # Group 8 (B4)

    # 4. Allocate helper interneuron pools (74 cells; total 202 / 244)
    inh_cue = alloc_inh(6)
    inh_l1 = alloc_inh(4)
    inh_r1 = alloc_inh(4)
    lat_armed = alloc_exc(8)
    det_ll = alloc_exc(4)
    det_rr = alloc_exc(4)
    det_lr = alloc_exc(4)
    det_rl = alloc_exc(4)
    inh_asel = alloc_inh(4)
    inh_aser = alloc_inh(4)
    up_grad = alloc_exc(4)
    down_grad = alloc_exc(4)
    rev_out = alloc_exc(4)
    rev_inh = alloc_inh(4)
    acc_out = alloc_exc(4)
    dual_cue_rel = alloc_inh(8)

    # 5. Subsystem A: Cue-word two-pulse FSM (L1/R1 -> ARMED -> MATCH/MISMATCH)
    set_params(inh_cue, 120.0, -65.0, -50.0, 0.50, 0.0)
    connect_all(awcl, inh_cue, 4.0)
    connect_all(awcr, inh_cue, 4.0)

    set_params(lat_l1, 150.0, -65.0, -35.0, 0.45, 0.0)
    set_params(lat_r1, 150.0, -65.0, -35.0, 0.45, 0.0)
    connect_self_latch(lat_l1, 1.60, 0.15)
    connect_self_latch(lat_r1, 1.60, 0.15)
    connect_all(awcl, lat_l1, 1.50)
    connect_all(awcr, lat_r1, 1.50)

    set_params(inh_l1, 30.0, -65.0, -35.0, 0.50, 0.0)
    set_params(inh_r1, 30.0, -65.0, -35.0, 0.50, 0.0)
    connect_all(lat_l1, inh_l1, 1.60)
    connect_all(lat_r1, inh_r1, 1.60)
    connect_all(inh_l1, lat_r1, 3.00)
    connect_all(inh_r1, lat_l1, 3.00)

    set_params(lat_armed, 120.0, -65.0, -35.0, 0.45, 0.0)
    connect_self_latch(lat_armed, 2.40, 0.15)
    connect_all(lat_l1, lat_armed, 1.30)
    connect_all(lat_r1, lat_armed, 1.30)
    connect_all(inh_cue, lat_armed, 1.10)

    set_params(det_ll, 50.0, -75.0, -37.5, 0.70, -15.0)
    set_params(det_rr, 50.0, -75.0, -37.5, 0.70, -15.0)
    set_params(det_lr, 50.0, -75.0, -37.5, 0.70, -15.0)
    set_params(det_rl, 50.0, -75.0, -37.5, 0.70, -15.0)
    connect_all(lat_armed, det_ll, 1.00)
    connect_all(awcl, det_ll, 1.00)
    connect_all(inh_r1, det_ll, 5.00)
    connect_all(lat_armed, det_rr, 1.00)
    connect_all(awcr, det_rr, 1.00)
    connect_all(inh_l1, det_rr, 5.00)
    connect_all(lat_armed, det_lr, 1.00)
    connect_all(awcr, det_lr, 1.00)
    connect_all(inh_r1, det_lr, 5.00)
    connect_all(lat_armed, det_rl, 1.00)
    connect_all(awcl, det_rl, 1.00)
    connect_all(inh_l1, det_rl, 5.00)

    set_params(lat_match, 100.0, -65.0, -35.0, 0.45, 0.0)
    set_params(lat_mismatch, 100.0, -65.0, -35.0, 0.45, 0.0)
    connect_self_latch(lat_match, 1.60, 0.15)
    connect_self_latch(lat_mismatch, 1.60, 0.15)
    connect_all(det_ll, lat_match, 1.50)
    connect_all(det_rr, lat_match, 1.50)
    connect_all(det_lr, lat_mismatch, 1.50)
    connect_all(det_rl, lat_mismatch, 1.50)

    # 6. Subsystem B: Salt chemotaxis steering (B1 & B4)
    set_params(inh_asel, 20.0, -65.0, -48.0, 0.14, 0.0)
    set_params(inh_aser, 20.0, -65.0, -48.0, 0.14, 0.0)
    connect_all(asel, inh_asel, 0.80)
    connect_all(aser, inh_aser, 0.80)

    set_params(up_grad, 30.0, -65.0, -35.0, 0.60, 0.0)
    set_params(down_grad, 30.0, -65.0, -35.0, 0.60, 0.0)
    connect_all(asel, up_grad, 4.60)
    connect_all(inh_aser, up_grad, 3.50)
    connect_all(aser, down_grad, 4.60)
    connect_all(inh_asel, down_grad, 3.50)

    set_params(attract_go, 30.0, -75.0, -37.5, 0.70, -15.0)
    set_params(repel_go, 30.0, -75.0, -37.5, 0.70, -15.0)
    connect_all(lat_match, attract_go, 1.00)
    connect_all(up_grad, attract_go, 1.00)
    connect_all(lat_mismatch, repel_go, 1.00)
    connect_all(down_grad, repel_go, 1.00)
    connect_all(attract_go, dorsal_active, 1.60)
    connect_all(repel_go, dorsal_active, 1.60)

    # 7. Subsystem C: Context-gated touch reversal and acceleration (B2 & B4)
    set_params(l_ant_rev, 250.0, -75.0, -37.5, 0.70, -15.0)
    set_params(l_post_acc, 250.0, -75.0, -37.5, 0.70, -15.0)
    set_params(r_ant_acc, 250.0, -75.0, -37.5, 0.70, -15.0)
    set_params(r_post_rev, 250.0, -75.0, -37.5, 0.70, -15.0)

    connect_all(lat_l1, l_ant_rev, 1.00)
    connect_all(ant_touch, l_ant_rev, 1.00)
    connect_all(lat_l1, l_post_acc, 1.00)
    connect_all(post_touch, l_post_acc, 1.00)
    connect_all(lat_r1, r_ant_acc, 1.00)
    connect_all(ant_touch, r_ant_acc, 1.00)
    connect_all(lat_r1, r_post_rev, 1.00)
    connect_all(post_touch, r_post_rev, 1.00)

    set_params(rev_out, 200.0, -65.0, -31.0, 0.80, 0.0)
    set_params(rev_inh, 200.0, -65.0, -31.0, 0.80, 0.0)
    set_params(acc_out, 200.0, -65.0, -31.0, 0.80, 0.0)
    connect_all(l_ant_rev, rev_out, 1.60)
    connect_all(l_ant_rev, rev_inh, 1.60)
    connect_all(r_post_rev, rev_out, 1.60)
    connect_all(r_post_rev, rev_inh, 1.60)
    connect_all(l_post_acc, acc_out, 1.60)
    connect_all(r_ant_acc, acc_out, 1.60)
    connect_all(rev_out, motor_bwd, 2.50)
    connect_all(rev_inh, motor_fwd, 4.00)
    connect_all(acc_out, motor_fwd, 3.50)

    # 8. Subsystem D: Pinch arrest and dual-cue release (B3)
    set_params(pinch_det, 40.0, -75.0, -37.5, 0.70, -15.0)
    connect_all(ant_touch, pinch_det, 1.00)
    connect_all(post_touch, pinch_det, 1.00)

    set_params(dual_cue_rel, 45.0, -75.0, -37.5, 0.70, -15.0)
    connect_all(awcl, dual_cue_rel, 1.00)
    connect_all(awcr, dual_cue_rel, 1.00)
    connect_all(dual_cue_rel, lat_l1, 5.00)
    connect_all(dual_cue_rel, lat_r1, 5.00)

    set_params(arrest_latch, 80.0, -65.0, -35.0, 0.45, 0.0)
    connect_self_latch(arrest_latch, 1.60, 0.15)
    connect_all(pinch_det, arrest_latch, 1.60)
    connect_all(dual_cue_rel, arrest_latch, 5.00)

    set_params(arrest_brake, 40.0, -65.0, -35.0, 0.50, 0.0)
    connect_all(arrest_latch, arrest_brake, 1.60)
    connect_all(arrest_brake, motor_fwd, 5.00)
    connect_all(arrest_brake, motor_bwd, 5.00)
    connect_all(arrest_brake, rev_out, 5.00)
    connect_all(arrest_brake, rev_inh, 5.00)
    connect_all(arrest_brake, acc_out, 5.00)

    # Build edge arrays deterministically
    chem_sources = []
    chem_destinations = []
    chem_weights = []
    for pair, wt in sorted(chem_map.items()):
        w_clamped = min(50.0, float(wt))
        if w_clamped > 0.0:
            chem_sources.append(pair[0])
            chem_destinations.append(pair[1])
            chem_weights.append(w_clamped)

    gap_u = []
    gap_v = []
    gap_weights = []
    for pair, wt in sorted(gap_map.items()):
        w_clamped = min(50.0, float(wt))
        if w_clamped > 0.0:
            gap_u.append(pair[0])
            gap_v.append(pair[1])
            gap_weights.append(w_clamped)

    # Build 8 disjoint declared groups (16 interneurons each)
    grp_b2_l = []
    for cid in l_ant_rev:
        grp_b2_l.append(cid)
    for cid in l_post_acc:
        grp_b2_l.append(cid)

    grp_b2_r = []
    for cid in r_ant_acc:
        grp_b2_r.append(cid)
    for cid in r_post_rev:
        grp_b2_r.append(cid)

    grp_b3_arr = []
    for cid in arrest_latch:
        grp_b3_arr.append(cid)
    for cid in arrest_brake:
        grp_b3_arr.append(cid)

    grp_b4_c1 = []
    for cid in lat_l1:
        grp_b4_c1.append(cid)
    for cid in lat_r1:
        grp_b4_c1.append(cid)

    grp_b4_mm = []
    for cid in lat_match:
        grp_b4_mm.append(cid)
    for cid in lat_mismatch:
        grp_b4_mm.append(cid)

    groups = [
        {'family': 'B1', 'cells': attract_go},
        {'family': 'B1', 'cells': repel_go},
        {'family': 'B2', 'cells': grp_b2_l},
        {'family': 'B2', 'cells': grp_b2_r},
        {'family': 'B3', 'cells': pinch_det},
        {'family': 'B3', 'cells': grp_b3_arr},
        {'family': 'B4', 'cells': grp_b4_c1},
        {'family': 'B4', 'cells': grp_b4_mm},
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
        'chem_sources': np.array(chem_sources, dtype=np.int32),
        'chem_destinations': np.array(chem_destinations, dtype=np.int32),
        'chem_weights': np.array(chem_weights, dtype=np.float64),
        'gap_u': np.array(gap_u, dtype=np.int32),
        'gap_v': np.array(gap_v, dtype=np.int32),
        'gap_weights': np.array(gap_weights, dtype=np.float64),
        'groups': groups,
    }
