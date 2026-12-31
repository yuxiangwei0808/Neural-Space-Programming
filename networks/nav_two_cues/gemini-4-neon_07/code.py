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

    tau_m = np.full(n, 60.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -25.0, dtype=np.float64)
    beta = np.full(n, 0.50, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.full(n, -15.0, dtype=np.float64)

    signs = np.ones(n, dtype=np.int8)
    for idx in range(n):
        if int(fixed_signs[idx]) != 0:
            signs[idx] = int(fixed_signs[idx])

    fixed_exc = []
    fixed_inh = []
    selectable = []
    for idx in idx_inter:
        fs = int(fixed_signs[idx])
        if fs > 0:
            fixed_exc.append(idx)
        elif fs < 0:
            fixed_inh.append(idx)
        else:
            selectable.append(idx)

    cursors = [0, 0, 0]

    def alloc_exc(count):
        out = []
        for k in range(count):
            if cursors[0] < len(fixed_exc):
                cell = fixed_exc[cursors[0]]
                cursors[0] = cursors[0] + 1
            else:
                cell = selectable[cursors[2]]
                cursors[2] = cursors[2] + 1
            signs[cell] = 1
            out.append(cell)
        return out

    def alloc_inh(count):
        out = []
        for k in range(count):
            if cursors[1] < len(fixed_inh):
                cell = fixed_inh[cursors[1]]
                cursors[1] = cursors[1] + 1
            else:
                cell = selectable[cursors[2]]
                cursors[2] = cursors[2] + 1
            signs[cell] = -1
            out.append(cell)
        return out

    def set_params(cells, tm, el, th, bt, bs, ig):
        for c in cells:
            tau_m[c] = tm
            e_leak[c] = el
            theta[c] = th
            beta[c] = bt
            bias[c] = bs
            if bool(input_mask[c]):
                input_gain[c] = ig

    chem_map = {}
    gap_map = {}

    def add_chem(srcs, dsts, weight):
        for s in srcs:
            for d in dsts:
                if s != d:
                    key = (int(s), int(d))
                    chem_map[key] = chem_map.get(key, 0.0) + float(weight)

    def add_gap_ring(cells, weight):
        m = len(cells)
        if m >= 2:
            for i in range(m):
                a = int(cells[i])
                b = int(cells[(i + 1) % m])
                if a != b:
                    key = (a, b) if a < b else (b, a)
                    gap_map[key] = float(weight)

    # Sensory neurons
    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]

    set_params(idx_salt, 100.0, -70.0, -60.4, 0.80, 0.0, 60.0)
    set_params(idx_cue, 30.0, -70.0, -45.0, 0.40, -5.0, 60.0)
    set_params(idx_ant_touch, 30.0, -70.0, -45.0, 0.40, -5.0, 60.0)
    set_params(idx_post_touch, 30.0, -70.0, -45.0, 0.40, -5.0, 60.0)

    # Motor readout subsets
    k_fwd_base = max(1, int(round(0.56 * len(idx_motor_fwd))))
    if k_fwd_base >= len(idx_motor_fwd) and len(idx_motor_fwd) > 1:
        k_fwd_base = len(idx_motor_fwd) - 1
    fwd_base = idx_motor_fwd[:k_fwd_base]
    fwd_boost = idx_motor_fwd[k_fwd_base:]

    k_dors_turn = max(1, int(round(0.80 * len(idx_motor_dorsal))))
    dorsal_turn = idx_motor_dorsal[:k_dors_turn]
    dorsal_idle = idx_motor_dorsal[k_dors_turn:]

    set_params(fwd_base, 40.0, -70.0, -22.0, 0.60, -15.0, 0.0)
    set_params(fwd_boost, 40.0, -70.0, -22.0, 0.60, -15.0, 0.0)
    set_params(idx_motor_bwd, 40.0, -70.0, -22.0, 0.60, -15.0, 0.0)
    set_params(dorsal_turn, 250.0, -75.0, -65.0, 0.80, -15.0, 0.0)
    set_params(dorsal_idle, 60.0, -70.0, -22.0, 0.60, -15.0, 0.0)
    set_params(idx_motor_ventral, 60.0, -70.0, -22.0, 0.60, -15.0, 0.0)

    # Allocate interneuron pools (164 exc + 58 inh = 222 <= 244)
    fwd_drive = alloc_exc(10)

    inh_cue = alloc_inh(3)
    mem_1l = alloc_exc(9)
    mem_1r = alloc_exc(9)
    mem_1l_inh = alloc_inh(3)
    mem_1r_inh = alloc_inh(3)
    not_1l = alloc_inh(3)
    not_1r = alloc_inh(3)

    mem_arm_pre = alloc_exc(3)
    mem_arm = alloc_exc(9)
    mem_arm_inh = alloc_inh(3)
    not_arm = alloc_inh(3)

    cd_ll = alloc_exc(2)
    cd_rr = alloc_exc(2)
    cd_lr = alloc_exc(2)
    cd_rl = alloc_exc(2)

    mem_match = alloc_exc(9)
    mem_mismatch = alloc_exc(9)
    mem_match_inh = alloc_inh(3)
    mem_mismatch_inh = alloc_inh(3)
    not_match = alloc_inh(3)
    not_mismatch = alloc_inh(3)

    steer_attract = alloc_exc(9)
    steer_avoid = alloc_exc(9)
    turn_s1 = alloc_exc(8)
    turn_s2 = alloc_exc(8)

    ant_relay = alloc_exc(3)
    post_relay = alloc_exc(3)
    tr_ant_l = alloc_exc(5)
    tr_post_r = alloc_exc(5)
    tr_post_l = alloc_exc(4)
    tr_ant_r = alloc_exc(4)

    rev_s1 = alloc_exc(5)
    rev_out = alloc_exc(9)
    rev_inh = alloc_inh(4)
    acc_s1 = alloc_exc(5)
    acc_out = alloc_exc(9)

    ant_inh = alloc_inh(2)
    not_ant = alloc_inh(2)
    pinch_det = alloc_exc(3)
    mem_arrest = alloc_exc(9)
    arrest_inh = alloc_inh(4)

    awcl_inh = alloc_inh(2)
    not_awcl = alloc_inh(2)
    cue_release = alloc_inh(9)

    # Module A: Baseline forward drive
    set_params(fwd_drive, 60.0, -35.0, -45.0, 0.40, 15.0, 0.0)
    add_chem(fwd_drive, fwd_base, 0.65)

    # Module B: Cue-active detector and first-letter working memory latches
    set_params(inh_cue, 20.0, -70.0, -35.0, 0.50, -15.0, 0.0)
    add_chem(awcl, inh_cue, 6.0)
    add_chem(awcr, inh_cue, 6.0)

    set_params(mem_1l, 100.0, -75.0, -18.0, 0.70, -15.0, 0.0)
    set_params(mem_1r, 100.0, -75.0, -18.0, 0.70, -15.0, 0.0)
    add_chem(mem_1l, mem_1l, 1.00)
    add_chem(mem_1r, mem_1r, 1.00)
    add_gap_ring(mem_1l, 0.25)
    add_gap_ring(mem_1r, 0.25)
    add_chem(awcl, mem_1l, 7.0)
    add_chem(awcr, mem_1r, 7.0)

    set_params(mem_1l_inh, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    set_params(mem_1r_inh, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(mem_1l, mem_1l_inh, 0.80)
    add_chem(mem_1r, mem_1r_inh, 0.80)
    add_chem(mem_1r_inh, mem_1l, 8.0)
    add_chem(mem_1l_inh, mem_1r, 8.0)

    set_params(not_1l, 30.0, -35.0, -45.0, 0.50, 15.0, 0.0)
    set_params(not_1r, 30.0, -35.0, -45.0, 0.50, 15.0, 0.0)
    add_chem(mem_1l_inh, not_1l, 5.5)
    add_chem(mem_1r_inh, not_1r, 5.5)

    # Module C: Event-driven pulse-2 arming latch and coincidence detectors
    set_params(mem_arm_pre, 50.0, -75.0, -22.0, 0.60, -15.0, 0.0)
    add_chem(mem_1l, mem_arm_pre, 0.60)
    add_chem(mem_1r, mem_arm_pre, 0.60)
    add_chem(inh_cue, mem_arm_pre, 2.5)

    set_params(mem_arm, 80.0, -75.0, -18.0, 0.70, -15.0, 0.0)
    add_chem(mem_arm, mem_arm, 1.00)
    add_gap_ring(mem_arm, 0.25)
    add_chem(mem_arm_pre, mem_arm, 2.5)

    set_params(mem_arm_inh, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(mem_arm, mem_arm_inh, 0.80)
    set_params(not_arm, 30.0, -35.0, -45.0, 0.50, 15.0, 0.0)
    add_chem(mem_arm_inh, not_arm, 5.5)

    for cd in [cd_ll, cd_rr, cd_lr, cd_rl]:
        set_params(cd, 40.0, -70.0, -25.0, 0.50, -15.0, 0.0)
        add_chem(not_arm, cd, 5.5)
    add_chem(awcl, cd_ll, 10.0)
    add_chem(not_1l, cd_ll, 5.5)
    add_chem(awcr, cd_rr, 10.0)
    add_chem(not_1r, cd_rr, 5.5)
    add_chem(awcr, cd_lr, 10.0)
    add_chem(not_1l, cd_lr, 5.5)
    add_chem(awcl, cd_rl, 10.0)
    add_chem(not_1r, cd_rl, 5.5)

    # Module D: Match / mismatch working memory latches
    set_params(mem_match, 100.0, -75.0, -18.0, 0.70, -15.0, 0.0)
    set_params(mem_mismatch, 100.0, -75.0, -18.0, 0.70, -15.0, 0.0)
    add_chem(mem_match, mem_match, 1.00)
    add_chem(mem_mismatch, mem_mismatch, 1.00)
    add_gap_ring(mem_match, 0.25)
    add_gap_ring(mem_mismatch, 0.25)
    add_chem(cd_ll, mem_match, 4.0)
    add_chem(cd_rr, mem_match, 4.0)
    add_chem(cd_lr, mem_mismatch, 4.0)
    add_chem(cd_rl, mem_mismatch, 4.0)

    set_params(mem_match_inh, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    set_params(mem_mismatch_inh, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(mem_match, mem_match_inh, 0.80)
    add_chem(mem_mismatch, mem_mismatch_inh, 0.80)
    add_chem(mem_mismatch_inh, mem_match, 8.0)
    add_chem(mem_match_inh, mem_mismatch, 8.0)

    set_params(not_match, 30.0, -35.0, -45.0, 0.50, 15.0, 0.0)
    set_params(not_mismatch, 30.0, -35.0, -45.0, 0.50, 15.0, 0.0)
    add_chem(mem_match_inh, not_match, 5.5)
    add_chem(mem_mismatch_inh, not_mismatch, 5.5)

    # Module E: Direct-threshold salt chemotaxis with 3-stage pirouette turn extension
    set_params(steer_attract, 50.0, -75.0, -28.0, 0.80, -15.0, 0.0)
    add_chem(aser, steer_attract, 4.4)
    add_chem(not_match, steer_attract, 6.0)
    add_chem(rev_inh, steer_attract, 5.0)

    set_params(steer_avoid, 50.0, -75.0, -28.0, 0.80, -15.0, 0.0)
    add_chem(asel, steer_avoid, 4.4)
    add_chem(not_mismatch, steer_avoid, 6.0)
    add_chem(rev_inh, steer_avoid, 5.0)

    set_params(turn_s1, 250.0, -75.0, -65.0, 0.80, -15.0, 0.0)
    set_params(turn_s2, 250.0, -75.0, -65.0, 0.80, -15.0, 0.0)
    add_chem(steer_attract, turn_s1, 0.90)
    add_chem(steer_avoid, turn_s1, 0.90)
    add_chem(arrest_inh, turn_s1, 5.0)
    add_chem(turn_s1, turn_s2, 1.00)
    add_chem(arrest_inh, turn_s2, 5.0)
    add_chem(turn_s2, dorsal_turn, 1.00)

    # Module F: Context-gated touch routing
    w_ant = 9.0 / float(max(1, len(idx_ant_touch)))
    w_post = 9.0 / float(max(1, len(idx_post_touch)))
    set_params(ant_relay, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    set_params(post_relay, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(idx_ant_touch, ant_relay, w_ant)
    add_chem(idx_post_touch, post_relay, w_post)

    for tr in [tr_ant_l, tr_post_r, tr_post_l, tr_ant_r]:
        set_params(tr, 40.0, -70.0, -25.0, 0.50, -15.0, 0.0)
        add_chem(arrest_inh, tr, 5.0)
    add_chem(ant_relay, tr_ant_l, 3.5)
    add_chem(not_1l, tr_ant_l, 6.0)
    add_chem(post_relay, tr_post_r, 3.5)
    add_chem(not_1r, tr_post_r, 6.0)
    add_chem(post_relay, tr_post_l, 3.5)
    add_chem(not_1l, tr_post_l, 6.0)
    add_chem(ant_relay, tr_ant_r, 3.5)
    add_chem(not_1r, tr_ant_r, 6.0)

    # Module G & H: Reversal and acceleration pulse generators
    set_params(rev_s1, 250.0, -70.0, -55.0, 0.40, -15.0, 0.0)
    set_params(rev_out, 250.0, -70.0, -55.0, 0.40, -15.0, 0.0)
    set_params(rev_inh, 20.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(tr_ant_l, rev_s1, 1.6)
    add_chem(tr_post_r, rev_s1, 1.6)
    add_chem(rev_s1, rev_out, 1.6)
    add_chem(arrest_inh, rev_out, 6.0)
    add_chem(rev_out, idx_motor_bwd, 0.90)
    add_chem(rev_out, rev_inh, 0.90)
    add_chem(rev_inh, fwd_base, 6.5)
    add_chem(rev_inh, fwd_boost, 6.5)

    set_params(acc_s1, 250.0, -70.0, -55.0, 0.40, -15.0, 0.0)
    set_params(acc_out, 250.0, -70.0, -55.0, 0.40, -15.0, 0.0)
    add_chem(tr_post_l, acc_s1, 2.0)
    add_chem(tr_ant_r, acc_s1, 2.0)
    add_chem(acc_s1, acc_out, 1.6)
    add_chem(arrest_inh, acc_out, 6.0)
    add_chem(acc_out, fwd_boost, 0.90)

    # Module I: Pinch coincidence detector and arrest latch
    set_params(ant_inh, 20.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(idx_ant_touch, ant_inh, w_ant)
    set_params(not_ant, 20.0, -35.0, -45.0, 0.50, 15.0, 0.0)
    add_chem(ant_inh, not_ant, 8.0)

    set_params(pinch_det, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(idx_post_touch, pinch_det, 10.0 / float(max(1, len(idx_post_touch))))
    add_chem(not_ant, pinch_det, 9.0)

    set_params(mem_arrest, 80.0, -75.0, -18.0, 0.70, -15.0, 0.0)
    add_chem(mem_arrest, mem_arrest, 1.00)
    add_gap_ring(mem_arrest, 0.25)
    add_chem(pinch_det, mem_arrest, 2.5)

    set_params(arrest_inh, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(mem_arrest, arrest_inh, 0.90)
    add_chem(arrest_inh, fwd_base, 6.5)
    add_chem(arrest_inh, fwd_boost, 6.5)
    add_chem(arrest_inh, idx_motor_bwd, 6.5)

    # Module J: Dual-cue arrest release detector
    set_params(awcl_inh, 20.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(awcl, awcl_inh, 9.0)
    set_params(not_awcl, 20.0, -35.0, -45.0, 0.50, 15.0, 0.0)
    add_chem(awcl_inh, not_awcl, 8.0)

    set_params(cue_release, 30.0, -70.0, -25.0, 0.50, -15.0, 0.0)
    add_chem(awcr, cue_release, 10.0)
    add_chem(not_awcl, cue_release, 9.0)
    add_chem(cue_release, mem_arrest, 2.2)
    add_chem(cue_release, mem_1l, 2.5)
    add_chem(cue_release, mem_1r, 2.5)

    # Enforce strict bounds and input_mask
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.80)
    bias = np.clip(bias, -15.0, 15.0)
    input_gain = np.where(input_mask, np.clip(input_gain, 0.0, 60.0), 0.0)

    chem_sources = []
    chem_destinations = []
    chem_weights = []
    for key in sorted(chem_map.keys()):
        w = chem_map[key]
        if w > 0.0:
            chem_sources.append(key[0])
            chem_destinations.append(key[1])
            chem_weights.append(min(50.0, float(w)))

    gap_u = []
    gap_v = []
    gap_weights = []
    for key in sorted(gap_map.keys()):
        w = gap_map[key]
        if w > 0.0:
            gap_u.append(key[0])
            gap_v.append(key[1])
            gap_weights.append(min(50.0, float(w)))

    group_touch_rev = []
    for c in tr_ant_l:
        group_touch_rev.append(int(c))
    for c in tr_post_r:
        group_touch_rev.append(int(c))

    groups = [
        {'family': 'B1', 'cells': [int(c) for c in mem_match]},
        {'family': 'B1', 'cells': [int(c) for c in steer_attract]},
        {'family': 'B2', 'cells': group_touch_rev},
        {'family': 'B2', 'cells': [int(c) for c in acc_out]},
        {'family': 'B3', 'cells': [int(c) for c in mem_arrest]},
        {'family': 'B3', 'cells': [int(c) for c in cue_release]},
        {'family': 'B4', 'cells': [int(c) for c in rev_out]},
        {'family': 'B4', 'cells': [int(c) for c in mem_arm]},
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
