def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant_touch = [int(x) for x in context['idx_ant_touch']]
    idx_post_touch = [int(x) for x in context['idx_post_touch']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_motor_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_motor_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_motor_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    idx_motor_ventral = [int(x) for x in context['idx_motor_ventral']]
    idx_inter = sorted([int(x) for x in context['idx_interneurons']])

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -75.0, dtype=np.float64)
    theta = np.full(n, -15.0, dtype=np.float64)
    beta = np.full(n, 0.6, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.full(n, -15.0, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, 1).astype(np.int8)

    exc_fixed = [i for i in idx_inter if int(fixed_signs[i]) == 1]
    inh_fixed = [i for i in idx_inter if int(fixed_signs[i]) == -1]
    free_cells = [i for i in idx_inter if int(fixed_signs[i]) == 0]
    cursors = [0, 0, 0]

    def alloc_exc(count):
        out = []
        for step in range(count):
            if cursors[0] < len(exc_fixed):
                cell = exc_fixed[cursors[0]]
                cursors[0] = cursors[0] + 1
            else:
                cell = free_cells[cursors[2]]
                cursors[2] = cursors[2] + 1
            signs[cell] = 1
            out.append(cell)
        return out

    def alloc_inh(count):
        out = []
        for step in range(count):
            if cursors[1] < len(inh_fixed):
                cell = inh_fixed[cursors[1]]
                cursors[1] = cursors[1] + 1
            else:
                cell = free_cells[cursors[2]]
                cursors[2] = cursors[2] + 1
            signs[cell] = -1
            out.append(cell)
        return out

    def set_params(cells, tm, el, th, bt, bs, ig=0.0):
        for cell in cells:
            tau_m[cell] = tm
            e_leak[cell] = el
            theta[cell] = th
            beta[cell] = bt
            bias[cell] = bs
            if input_mask[cell]:
                input_gain[cell] = ig

    edge_map = {}
    gap_map = {}

    def connect_pool(srcs, dsts, total_w):
        if len(srcs) == 0 or len(dsts) == 0:
            return
        per_w = float(total_w) / float(len(srcs))
        for u in srcs:
            for v in dsts:
                if u != v:
                    key = (u, v)
                    edge_map[key] = edge_map.get(key, 0.0) + per_w

    def make_latch(cells, w_rec):
        m = len(cells)
        if m < 2:
            return
        per_w = float(w_rec) / float(m - 1)
        for u in cells:
            for v in cells:
                if u != v:
                    key = (u, v)
                    edge_map[key] = edge_map.get(key, 0.0) + per_w

    def add_ring_gaps(cells, w_gap):
        m = len(cells)
        if m < 2:
            return
        for idx in range(m):
            u = cells[idx]
            v = cells[(idx + 1) % m]
            if u != v:
                a = min(u, v)
                b = max(u, v)
                gap_map[(a, b)] = w_gap

    # Sensory neuron setup
    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]
    set_params(idx_salt, 80.0, -65.0, -54.5, 0.80, 0.0, 60.0)
    set_params(idx_ant_touch, 20.0, -70.0, -42.0, 0.60, 0.0, 60.0)
    set_params(idx_post_touch, 20.0, -70.0, -42.0, 0.60, 0.0, 60.0)
    set_params(idx_cue, 25.0, -70.0, -40.0, 0.60, 0.0, 60.0)

    # Motor neuron setup
    fwd_set = set(idx_motor_fwd)
    bwd_set = set(idx_motor_bwd)
    dorsal_clean = [i for i in idx_motor_dorsal if i not in fwd_set and i not in bwd_set]
    if len(dorsal_clean) == 0:
        dorsal_clean = idx_motor_dorsal
    n_fwd = len(idx_motor_fwd)
    k_cruise = max(1, min(n_fwd - 1, int(round(0.67 * float(n_fwd)))))
    fwd_cruise = idx_motor_fwd[:k_cruise]
    fwd_boost = idx_motor_fwd[k_cruise:]
    k_dorsal = max(1, min(len(dorsal_clean), int(round(0.78 * float(len(idx_motor_dorsal))))))
    dorsal_active = dorsal_clean[:k_dorsal]
    dorsal_silent = dorsal_clean[k_dorsal:]

    set_params(fwd_cruise, 25.0, -35.0, -45.0, 0.60, 10.0, 0.0)
    set_params(fwd_boost, 25.0, -75.0, -38.0, 0.60, 0.0, 0.0)
    set_params(idx_motor_bwd, 25.0, -75.0, -38.0, 0.60, 0.0, 0.0)
    set_params(dorsal_active, 30.0, -75.0, -38.0, 0.60, 0.0, 0.0)
    set_params(dorsal_silent, 50.0, -75.0, -15.0, 0.60, -15.0, 0.0)
    set_params(idx_motor_ventral, 50.0, -75.0, -15.0, 0.60, -15.0, 0.0)

    # Module A: Shared cue-word front-end and first-letter latches (58 cells)
    l_exc_cue = alloc_exc(4)
    l_inh_cue = alloc_inh(4)
    r_exc_cue = alloc_exc(4)
    r_inh_cue = alloc_inh(4)
    l_only = alloc_exc(5)
    r_only = alloc_exc(5)
    m1_l = alloc_exc(8)
    m1_r = alloc_exc(8)
    m1_l_i = alloc_inh(4)
    m1_r_i = alloc_inh(4)
    not_m1_l = alloc_inh(4)
    not_m1_r = alloc_inh(4)

    set_params(l_exc_cue + l_inh_cue + r_exc_cue + r_inh_cue, 20.0, -70.0, -40.0, 0.60, 0.0)
    set_params(l_only + r_only, 40.0, -70.0, -35.0, 0.60, 0.0)
    set_params(m1_l + m1_r, 60.0, -70.0, -35.0, 0.60, -5.0)
    set_params(m1_l_i + m1_r_i, 20.0, -70.0, -35.0, 0.60, 0.0)
    set_params(not_m1_l + not_m1_r, 20.0, -35.0, -45.0, 0.60, 10.0)

    connect_pool(awcl, l_exc_cue, 4.0)
    connect_pool(awcl, l_inh_cue, 4.0)
    connect_pool(awcr, r_exc_cue, 4.0)
    connect_pool(awcr, r_inh_cue, 4.0)
    connect_pool(l_exc_cue, l_only, 4.0)
    connect_pool(r_inh_cue, l_only, 12.0)
    connect_pool(r_exc_cue, r_only, 4.0)
    connect_pool(l_inh_cue, r_only, 12.0)
    make_latch(m1_l, 2.2)
    make_latch(m1_r, 2.2)
    add_ring_gaps(m1_l, 0.25)
    add_ring_gaps(m1_r, 0.25)
    connect_pool(l_only, m1_l, 3.5)
    connect_pool(m1_r_i, m1_l, 10.0)
    connect_pool(r_only, m1_r, 3.5)
    connect_pool(m1_l_i, m1_r, 10.0)
    connect_pool(m1_l, m1_l_i, 4.0)
    connect_pool(m1_r, m1_r_i, 4.0)
    connect_pool(m1_l_i, not_m1_l, 8.0)
    connect_pool(m1_r_i, not_m1_r, 8.0)

    # Module B: Second-letter arming and match/mismatch latches (52 support + 16 Group 1)
    arm_trig = alloc_exc(4)
    armed = alloc_exc(8)
    armed_i = alloc_inh(4)
    not_armed = alloc_inh(4)
    trig_ll = alloc_exc(4)
    trig_rr = alloc_exc(4)
    trig_lr = alloc_exc(4)
    trig_rl = alloc_exc(4)
    match_latch = alloc_exc(8)
    mismatch_latch = alloc_exc(8)
    match_i = alloc_inh(4)
    not_match = alloc_inh(4)
    mismatch_i = alloc_inh(4)
    not_mismatch = alloc_inh(4)

    set_params(arm_trig, 100.0, -70.0, -35.0, 0.60, 0.0)
    set_params(armed, 40.0, -70.0, -35.0, 0.60, -5.0)
    set_params(armed_i, 20.0, -70.0, -35.0, 0.60, 0.0)
    set_params(not_armed, 20.0, -35.0, -45.0, 0.60, 10.0)
    set_params(trig_ll + trig_rr + trig_lr + trig_rl, 30.0, -75.0, -35.0, 0.60, 0.0)
    set_params(match_latch + mismatch_latch, 40.0, -70.0, -35.0, 0.60, -5.0)
    set_params(match_i + mismatch_i, 20.0, -70.0, -35.0, 0.60, 0.0)
    set_params(not_match + not_mismatch, 20.0, -35.0, -45.0, 0.60, 10.0)

    connect_pool(m1_l, arm_trig, 4.0)
    connect_pool(m1_r, arm_trig, 4.0)
    connect_pool(l_inh_cue, arm_trig, 15.0)
    connect_pool(r_inh_cue, arm_trig, 15.0)
    make_latch(armed, 2.2)
    add_ring_gaps(armed, 0.25)
    connect_pool(arm_trig, armed, 3.5)
    connect_pool(armed, armed_i, 4.0)
    connect_pool(armed_i, not_armed, 8.0)

    connect_pool(l_only, trig_ll, 4.0)
    connect_pool(not_armed, trig_ll, 12.0)
    connect_pool(m1_r_i, trig_ll, 12.0)
    connect_pool(r_only, trig_rr, 4.0)
    connect_pool(not_armed, trig_rr, 12.0)
    connect_pool(m1_l_i, trig_rr, 12.0)
    connect_pool(r_only, trig_lr, 4.0)
    connect_pool(not_armed, trig_lr, 12.0)
    connect_pool(m1_r_i, trig_lr, 12.0)
    connect_pool(l_only, trig_rl, 4.0)
    connect_pool(not_armed, trig_rl, 12.0)
    connect_pool(m1_l_i, trig_rl, 12.0)

    make_latch(match_latch, 2.2)
    make_latch(mismatch_latch, 2.2)
    add_ring_gaps(match_latch, 0.25)
    add_ring_gaps(mismatch_latch, 0.25)
    connect_pool(trig_ll, match_latch, 3.5)
    connect_pool(trig_rr, match_latch, 3.5)
    connect_pool(trig_lr, mismatch_latch, 3.5)
    connect_pool(trig_rl, mismatch_latch, 3.5)
    connect_pool(match_latch, match_i, 4.0)
    connect_pool(match_i, not_match, 8.0)
    connect_pool(mismatch_latch, mismatch_i, 4.0)
    connect_pool(mismatch_i, not_mismatch, 8.0)

    # Module C: Salt threshold detectors (Group 2, 16) and monostable pirouette (Group 3, 16 + 20 timer)
    salt_r_det = alloc_exc(8)
    salt_l_det = alloc_exc(8)
    turn_trig_att = alloc_exc(4)
    turn_trig_avo = alloc_exc(4)
    turn_latch = alloc_exc(8)
    turn_latch_i = alloc_inh(4)
    not_turn = alloc_inh(4)
    timer_1 = alloc_inh(4)
    not_timer_1 = alloc_inh(4)
    timer_2 = alloc_inh(4)

    set_params(salt_r_det + salt_l_det, 40.0, -75.0, -35.0, 0.60, -5.0)
    set_params(turn_trig_att + turn_trig_avo, 25.0, -70.0, -35.0, 0.60, 0.0)
    set_params(turn_latch, 40.0, -70.0, -35.0, 0.60, -5.0)
    set_params(turn_latch_i, 40.0, -70.0, -35.0, 0.60, 0.0)
    set_params(not_turn + not_timer_1, 20.0, -35.0, -45.0, 0.60, 10.0)
    set_params(timer_1 + timer_2, 250.0, -35.0, -24.5, 0.80, 15.0)

    connect_pool(aser, salt_r_det, 2.4)
    connect_pool(asel, salt_l_det, 2.4)
    add_ring_gaps(salt_r_det, 0.25)
    add_ring_gaps(salt_l_det, 0.25)

    connect_pool(salt_r_det, turn_trig_att, 3.5)
    connect_pool(not_match, turn_trig_att, 14.0)
    connect_pool(timer_2, turn_trig_att, 14.0)
    connect_pool(salt_l_det, turn_trig_avo, 3.5)
    connect_pool(not_mismatch, turn_trig_avo, 14.0)
    connect_pool(timer_2, turn_trig_avo, 14.0)

    make_latch(turn_latch, 2.2)
    add_ring_gaps(turn_latch, 0.25)
    connect_pool(turn_trig_att, turn_latch, 3.5)
    connect_pool(turn_trig_avo, turn_latch, 3.5)
    connect_pool(timer_2, turn_latch, 4.0)
    connect_pool(turn_latch, dorsal_active, 3.0)

    connect_pool(turn_latch, turn_latch_i, 4.0)
    connect_pool(turn_latch_i, not_turn, 8.0)
    connect_pool(not_turn, timer_1, 6.0)
    connect_pool(not_turn, timer_2, 6.0)
    add_ring_gaps(timer_1, 0.25)
    connect_pool(timer_1, not_timer_1, 8.0)
    connect_pool(not_timer_1, timer_2, 6.0)
    add_ring_gaps(timer_2, 0.25)

    # Module D: Context-gated touch reflexes (Group 4: 10, Group 5: 10, Group 6: 12)
    rev_ant_l = alloc_exc(5)
    rev_post_r = alloc_exc(5)
    acc_post_l = alloc_exc(5)
    acc_ant_r = alloc_exc(5)
    rev_exc = alloc_exc(4)
    rev_inh = alloc_inh(4)
    acc_exc = alloc_exc(4)

    set_params(rev_ant_l + rev_post_r + acc_post_l + acc_ant_r, 25.0, -70.0, -35.0, 0.60, 0.0)
    set_params(rev_exc + rev_inh + acc_exc, 250.0, -75.0, -42.0, 0.60, 0.0)

    connect_pool(idx_ant_touch, rev_ant_l, 4.0)
    connect_pool(not_m1_l, rev_ant_l, 12.0)
    connect_pool(idx_post_touch, rev_post_r, 4.0)
    connect_pool(not_m1_r, rev_post_r, 12.0)
    connect_pool(idx_post_touch, acc_post_l, 4.0)
    connect_pool(not_m1_l, acc_post_l, 12.0)
    connect_pool(idx_ant_touch, acc_ant_r, 4.0)
    connect_pool(not_m1_r, acc_ant_r, 12.0)

    connect_pool(rev_ant_l, rev_exc, 3.0)
    connect_pool(rev_post_r, rev_exc, 3.0)
    connect_pool(rev_ant_l, rev_inh, 3.0)
    connect_pool(rev_post_r, rev_inh, 3.0)
    connect_pool(acc_post_l, acc_exc, 3.0)
    connect_pool(acc_ant_r, acc_exc, 3.0)
    connect_pool(rev_exc, idx_motor_bwd, 4.0)
    connect_pool(rev_inh, fwd_cruise, 12.0)
    connect_pool(acc_exc, fwd_boost, 4.0)

    # Module E: Pinch arrest and dual-cue release (Group 7: 8, Group 8: 14, Release: 6)
    pinch_det = alloc_exc(8)
    arrest_latch = alloc_exc(8)
    arrest_out = alloc_inh(6)
    both_cue_det = alloc_inh(6)

    set_params(pinch_det, 30.0, -75.0, -29.0, 0.80, -15.0)
    set_params(arrest_latch, 40.0, -70.0, -35.0, 0.60, -5.0)
    set_params(arrest_out, 30.0, -75.0, -32.0, 0.60, 0.0)
    set_params(both_cue_det, 30.0, -75.0, -29.0, 0.80, -15.0)

    connect_pool(idx_ant_touch, pinch_det, 1.5)
    connect_pool(idx_post_touch, pinch_det, 1.5)
    add_ring_gaps(pinch_det, 0.25)
    make_latch(arrest_latch, 2.2)
    add_ring_gaps(arrest_latch, 0.25)
    connect_pool(pinch_det, arrest_latch, 3.0)
    connect_pool(awcl, both_cue_det, 1.5)
    connect_pool(awcr, both_cue_det, 1.5)
    add_ring_gaps(both_cue_det, 0.25)
    connect_pool(both_cue_det, arrest_latch, 2.5)
    connect_pool(arrest_latch, arrest_out, 2.4)
    connect_pool(arrest_out, fwd_cruise, 12.0)
    connect_pool(arrest_out, fwd_boost, 12.0)
    connect_pool(arrest_out, idx_motor_bwd, 12.0)
    connect_pool(arrest_out, dorsal_active, 12.0)

    # Finalize arrays
    chem_src = []
    chem_dst = []
    chem_w = []
    for key, val in edge_map.items():
        if val > 0.0:
            chem_src.append(int(key[0]))
            chem_dst.append(int(key[1]))
            chem_w.append(min(50.0, float(val)))

    gap_u = []
    gap_v = []
    gap_w = []
    for key, val in gap_map.items():
        if val > 0.0:
            gap_u.append(int(key[0]))
            gap_v.append(int(key[1]))
            gap_w.append(min(50.0, float(val)))

    input_gain = np.where(input_mask, np.clip(input_gain, 0.0, 60.0), 0.0)
    parameters = {
        'tau_m': np.clip(tau_m, 20.0, 250.0),
        'e_leak': np.clip(e_leak, -75.0, -35.0),
        'theta': np.clip(theta, -65.0, -15.0),
        'beta': np.clip(beta, 0.05, 0.8),
        'input_gain': input_gain,
        'bias': np.clip(bias, -15.0, 15.0),
    }

    groups = [
        {'family': 'B1', 'cells': match_latch + mismatch_latch},
        {'family': 'B1', 'cells': salt_r_det + salt_l_det},
        {'family': 'B1', 'cells': turn_trig_att + turn_trig_avo + turn_latch},
        {'family': 'B2', 'cells': rev_ant_l + rev_post_r},
        {'family': 'B2', 'cells': acc_post_l + acc_ant_r},
        {'family': 'B2', 'cells': rev_exc + rev_inh + acc_exc},
        {'family': 'B3', 'cells': pinch_det},
        {'family': 'B3', 'cells': arrest_latch + arrest_out},
    ]

    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array(chem_src, dtype=np.int32),
        'chem_destinations': np.array(chem_dst, dtype=np.int32),
        'chem_weights': np.array(chem_w, dtype=np.float64),
        'gap_u': np.array(gap_u, dtype=np.int32),
        'gap_v': np.array(gap_v, dtype=np.int32),
        'gap_weights': np.array(gap_w, dtype=np.float64),
        'groups': groups,
    }
