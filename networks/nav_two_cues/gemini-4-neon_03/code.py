def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(i) for i in context['idx_salt']]
    idx_ant = [int(i) for i in context['idx_ant_touch']]
    idx_post = [int(i) for i in context['idx_post_touch']]
    idx_cue = [int(i) for i in context['idx_cue']]
    idx_fwd = [int(i) for i in context['idx_motor_fwd']]
    idx_bwd = [int(i) for i in context['idx_motor_bwd']]
    idx_dorsal = [int(i) for i in context['idx_motor_dorsal']]
    idx_ventral = [int(i) for i in context['idx_motor_ventral']]
    idx_inter = [int(i) for i in context['idx_interneurons']]

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -35.0, dtype=np.float64)
    beta = np.full(n, 0.40, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, np.int8(1)).astype(np.int8)

    fixed_exc = []
    fixed_inh = []
    free_inter = []
    for idx in idx_inter:
        fs = int(fixed_signs[idx])
        if fs == 1:
            fixed_exc.append(idx)
        elif fs == -1:
            fixed_inh.append(idx)
        else:
            free_inter.append(idx)

    exc_cursor = [0, 0]
    inh_cursor = [0, len(free_inter)]

    def alloc_exc(count):
        out = []
        for k in range(count):
            if exc_cursor[0] < len(fixed_exc):
                cell = fixed_exc[exc_cursor[0]]
                exc_cursor[0] = exc_cursor[0] + 1
            else:
                cell = free_inter[exc_cursor[1]]
                exc_cursor[1] = exc_cursor[1] + 1
            signs[cell] = np.int8(1)
            out.append(cell)
        return out

    def alloc_inh(count):
        out = []
        for k in range(count):
            if inh_cursor[0] < len(fixed_inh):
                cell = fixed_inh[inh_cursor[0]]
                inh_cursor[0] = inh_cursor[0] + 1
            else:
                inh_cursor[1] = inh_cursor[1] - 1
                cell = free_inter[inh_cursor[1]]
            signs[cell] = np.int8(-1)
            out.append(cell)
        return out

    def set_params(cells, tm, el, th, bt, bs):
        for c in cells:
            tau_m[c] = tm
            e_leak[c] = el
            theta[c] = th
            beta[c] = bt
            bias[c] = bs

    chem_map = {}
    gap_map = {}

    def add_chem(src, dst, weight):
        if src == dst or weight <= 0.0:
            return
        key = (int(src), int(dst))
        chem_map[key] = chem_map.get(key, 0.0) + float(weight)

    def add_gap(u, v, weight):
        if u == v or weight <= 0.0:
            return
        a = int(u) if u < v else int(v)
        b = int(v) if u < v else int(u)
        key = (a, b)
        gap_map[key] = gap_map.get(key, 0.0) + float(weight)

    def connect_all(srcs, dsts, total_weight):
        if len(srcs) == 0 or len(dsts) == 0:
            return
        w = float(total_weight) / float(len(srcs))
        for s in srcs:
            for d in dsts:
                if s != d:
                    add_chem(s, d, w)

    def connect_latch(pool, total_self_weight, gap_w):
        m = len(pool)
        if m < 2:
            return
        w = float(total_self_weight) / float(m - 1)
        for i in range(m):
            for j in range(m):
                if i != j:
                    add_chem(pool[i], pool[j], w)
            nxt = pool[(i + 1) % m]
            add_gap(pool[i], nxt, gap_w)

    # Sensory neurons
    set_params(idx_cue, 40.0, -65.0, -40.0, 0.50, 0.0)
    for c in idx_cue:
        input_gain[c] = 50.0

    set_params(idx_ant, 40.0, -65.0, -40.0, 0.50, 0.0)
    for c in idx_ant:
        input_gain[c] = 55.0

    set_params(idx_post, 40.0, -65.0, -40.0, 0.50, 0.0)
    for c in idx_post:
        input_gain[c] = 55.0

    set_params(idx_salt, 40.0, -65.0, -50.0, 0.08, 0.0)
    for c in idx_salt:
        input_gain[c] = 60.0

    # Motor readout neurons (SMD proprio cells remain at input_gain = 0.0)
    set_params(idx_fwd, 40.0, -65.0, -33.5, 0.30, 0.0)
    set_params(idx_bwd, 40.0, -65.0, -35.0, 0.40, 0.0)
    set_params(idx_dorsal, 40.0, -65.0, -35.0, 0.25, 0.0)
    set_params(idx_ventral, 40.0, -65.0, -35.0, 0.40, 0.0)

    # Allocate interneuron populations (182 exc + 38 inh = 220 <= 244)
    tonic_fwd = alloc_exc(24)
    steer_out = alloc_exc(14)

    first_l = alloc_exc(8)
    first_r = alloc_exc(8)
    first_l_inh = alloc_inh(4)
    first_r_inh = alloc_inh(4)
    cue_any_inh = alloc_inh(4)
    armed2 = alloc_exc(10)

    gate_ll = alloc_exc(3)
    gate_rr = alloc_exc(3)
    gate_lr = alloc_exc(3)
    gate_rl = alloc_exc(3)
    match_latch = alloc_exc(8)
    mismatch_latch = alloc_exc(8)

    asel_inh = alloc_inh(4)
    aser_inh = alloc_inh(4)
    need_turn_att = alloc_exc(4)
    need_turn_avo = alloc_exc(4)
    steer_att = alloc_exc(10)
    steer_avo = alloc_exc(10)

    ant_b2_relay = alloc_exc(5)
    post_b2_relay = alloc_exc(5)
    rev_ant_l = alloc_exc(5)
    rev_post_r = alloc_exc(5)
    acc_post_l = alloc_exc(5)
    acc_ant_r = alloc_exc(5)
    rev_pulse_exc = alloc_exc(6)
    rev_pulse_inh = alloc_inh(6)
    acc_pulse_exc = alloc_exc(6)

    pinch_det = alloc_exc(10)
    arrest_latch = alloc_exc(10)
    arrest_brake_inh = alloc_inh(6)
    dual_cue_inh = alloc_inh(6)

    # 1. Tonic forward drive
    set_params(tonic_fwd, 50.0, -35.0, -45.0, 0.40, 15.0)
    connect_all(tonic_fwd, idx_fwd, 1.00)

    # 2. Event-driven cue word decoder (First_L/R, Armed2, Match/Mismatch)
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]

    set_params(first_l, 120.0, -65.0, -35.0, 0.40, 0.0)
    set_params(first_r, 120.0, -65.0, -35.0, 0.40, 0.0)
    connect_latch(first_l, 4.0, 0.5)
    connect_latch(first_r, 4.0, 0.5)
    connect_all(awcl, first_l, 3.0)
    connect_all(awcr, first_r, 3.0)

    set_params(first_l_inh, 50.0, -65.0, -35.0, 0.50, 0.0)
    set_params(first_r_inh, 50.0, -65.0, -35.0, 0.50, 0.0)
    connect_all(first_l, first_l_inh, 5.0)
    connect_all(first_r, first_r_inh, 5.0)
    connect_all(first_l_inh, first_r, 12.0)
    connect_all(first_r_inh, first_l, 12.0)
    connect_all(dual_cue_inh, first_l, 12.0)
    connect_all(dual_cue_inh, first_r, 12.0)

    set_params(cue_any_inh, 160.0, -65.0, -55.0, 0.50, 0.0)
    connect_all(awcl, cue_any_inh, 6.0)
    connect_all(awcr, cue_any_inh, 6.0)

    set_params(armed2, 100.0, -65.0, -35.0, 0.50, 0.0)
    connect_latch(armed2, 8.0, 0.5)
    connect_all(first_l, armed2, 2.5)
    connect_all(first_r, armed2, 2.5)
    connect_all(cue_any_inh, armed2, 3.5)

    for gate in [gate_ll, gate_rr, gate_lr, gate_rl]:
        set_params(gate, 50.0, -75.0, -45.0, 0.80, -15.0)
        connect_all(armed2, gate, 0.71)
    connect_all(awcl, gate_ll, 0.71)
    connect_all(awcl, gate_rl, 0.71)
    connect_all(awcr, gate_rr, 0.71)
    connect_all(awcr, gate_lr, 0.71)
    connect_all(first_r_inh, gate_ll, 8.0)
    connect_all(first_r_inh, gate_lr, 8.0)
    connect_all(first_l_inh, gate_rr, 8.0)
    connect_all(first_l_inh, gate_rl, 8.0)

    set_params(match_latch, 100.0, -65.0, -35.0, 0.40, 0.0)
    set_params(mismatch_latch, 100.0, -65.0, -35.0, 0.40, 0.0)
    connect_latch(match_latch, 4.0, 0.5)
    connect_latch(mismatch_latch, 4.0, 0.5)
    connect_all(gate_ll, match_latch, 3.6)
    connect_all(gate_rr, match_latch, 3.6)
    connect_all(gate_lr, mismatch_latch, 3.6)
    connect_all(gate_rl, mismatch_latch, 3.6)

    # 3. Chemotaxis steering (B1 and B4)
    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    set_params(asel_inh, 40.0, -65.0, -35.0, 0.12, 0.0)
    set_params(aser_inh, 40.0, -65.0, -35.0, 0.12, 0.0)
    connect_all(asel, asel_inh, 2.0)
    connect_all(aser, aser_inh, 2.0)

    set_params(need_turn_att, 120.0, -35.0, -42.0, 0.60, 15.0)
    set_params(need_turn_avo, 120.0, -35.0, -42.0, 0.60, 15.0)
    connect_all(aser, need_turn_att, 12.0)
    connect_all(asel_inh, need_turn_att, 10.0)
    connect_all(asel, need_turn_avo, 12.0)
    connect_all(aser_inh, need_turn_avo, 10.0)

    set_params(steer_att, 60.0, -75.0, -45.0, 0.80, -15.0)
    set_params(steer_avo, 60.0, -75.0, -45.0, 0.80, -15.0)
    connect_all(match_latch, steer_att, 0.71)
    connect_all(need_turn_att, steer_att, 0.71)
    connect_all(mismatch_latch, steer_avo, 0.71)
    connect_all(need_turn_avo, steer_avo, 0.71)

    set_params(steer_out, 50.0, -65.0, -35.0, 0.40, 0.0)
    connect_all(steer_att, steer_out, 4.0)
    connect_all(steer_avo, steer_out, 4.0)
    connect_all(steer_out, idx_dorsal, 1.00)

    # 4. Context-gated touch reversal and acceleration (B2 and B4)
    set_params(ant_b2_relay, 50.0, -65.0, -35.0, 0.50, 0.0)
    set_params(post_b2_relay, 50.0, -65.0, -35.0, 0.50, 0.0)
    connect_all(idx_ant, ant_b2_relay, 4.5)
    connect_all(idx_post, post_b2_relay, 4.5)

    for route in [rev_ant_l, rev_post_r, acc_post_l, acc_ant_r]:
        set_params(route, 200.0, -75.0, -45.0, 0.80, -15.0)
    connect_all(ant_b2_relay, rev_ant_l, 0.71)
    connect_all(first_l, rev_ant_l, 0.71)
    connect_all(post_b2_relay, rev_post_r, 0.71)
    connect_all(first_r, rev_post_r, 0.71)
    connect_all(post_b2_relay, acc_post_l, 0.71)
    connect_all(first_l, acc_post_l, 0.71)
    connect_all(ant_b2_relay, acc_ant_r, 0.71)
    connect_all(first_r, acc_ant_r, 0.71)

    set_params(rev_pulse_exc, 250.0, -65.0, -50.0, 0.50, 0.0)
    set_params(rev_pulse_inh, 250.0, -65.0, -50.0, 0.50, 0.0)
    connect_all(rev_ant_l, rev_pulse_exc, 6.0)
    connect_all(rev_post_r, rev_pulse_exc, 6.0)
    connect_all(rev_ant_l, rev_pulse_inh, 6.0)
    connect_all(rev_post_r, rev_pulse_inh, 6.0)
    connect_all(rev_pulse_exc, idx_bwd, 4.0)
    connect_all(rev_pulse_inh, idx_fwd, 12.0)

    set_params(acc_pulse_exc, 250.0, -65.0, -50.0, 0.50, 0.0)
    connect_all(acc_post_l, acc_pulse_exc, 6.0)
    connect_all(acc_ant_r, acc_pulse_exc, 6.0)
    connect_all(acc_pulse_exc, idx_fwd, 3.0)

    # 5. Pinch arrest and dual-cue release (B3)
    set_params(pinch_det, 60.0, -75.0, -45.0, 0.80, -15.0)
    connect_all(idx_ant, pinch_det, 0.71)
    connect_all(idx_post, pinch_det, 0.71)

    set_params(arrest_latch, 80.0, -65.0, -35.0, 0.40, 0.0)
    connect_latch(arrest_latch, 4.0, 0.5)
    connect_all(pinch_det, arrest_latch, 3.0)
    connect_all(dual_cue_inh, arrest_latch, 10.0)

    set_params(arrest_brake_inh, 50.0, -65.0, -35.0, 0.50, 0.0)
    connect_all(arrest_latch, arrest_brake_inh, 5.0)
    connect_all(arrest_brake_inh, idx_fwd, 12.0)
    connect_all(arrest_brake_inh, idx_bwd, 12.0)

    set_params(dual_cue_inh, 40.0, -75.0, -45.0, 0.80, -15.0)
    connect_all(awcl, dual_cue_inh, 0.71)
    connect_all(awcr, dual_cue_inh, 0.71)

    # Enforce strict input_gain mask
    input_gain = np.where(input_mask, input_gain, 0.0).astype(np.float64)

    chem_items = sorted(chem_map.items())
    chem_sources = np.array([k[0] for k, w in chem_items], dtype=np.int32)
    chem_destinations = np.array([k[1] for k, w in chem_items], dtype=np.int32)
    chem_weights = np.clip(np.array([w for k, w in chem_items], dtype=np.float64), 1e-4, 50.0)

    gap_items = sorted(gap_map.items())
    gap_u = np.array([k[0] for k, w in gap_items], dtype=np.int32)
    gap_v = np.array([k[1] for k, w in gap_items], dtype=np.int32)
    gap_weights = np.clip(np.array([w for k, w in gap_items], dtype=np.float64), 1e-4, 50.0)

    b2_rev_group = []
    for c in rev_ant_l:
        b2_rev_group.append(int(c))
    for c in rev_post_r:
        b2_rev_group.append(int(c))

    b2_acc_group = []
    for c in acc_post_l:
        b2_acc_group.append(int(c))
    for c in acc_ant_r:
        b2_acc_group.append(int(c))

    b4_touch_group = []
    for c in ant_b2_relay:
        b4_touch_group.append(int(c))
    for c in post_b2_relay:
        b4_touch_group.append(int(c))

    groups = [
        {'family': 'B1', 'cells': [int(c) for c in steer_att]},
        {'family': 'B1', 'cells': [int(c) for c in steer_avo]},
        {'family': 'B2', 'cells': b2_rev_group},
        {'family': 'B2', 'cells': b2_acc_group},
        {'family': 'B3', 'cells': [int(c) for c in pinch_det]},
        {'family': 'B3', 'cells': [int(c) for c in arrest_latch]},
        {'family': 'B4', 'cells': [int(c) for c in armed2]},
        {'family': 'B4', 'cells': b4_touch_group},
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
