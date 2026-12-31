def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.float64)

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant = [int(x) for x in context['idx_ant_touch']]
    idx_post = [int(x) for x in context['idx_post_touch']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    idx_ventral = [int(x) for x in context['idx_motor_ventral']]
    inter_all = sorted([int(x) for x in context['idx_interneurons']])

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -68.0, dtype=np.float64)
    theta = np.full(n, -35.0, dtype=np.float64)
    beta = np.full(n, 0.5, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        if int(fixed_signs[i]) != 0:
            signs[i] = int(fixed_signs[i])

    fixed_pos = [i for i in inter_all if int(fixed_signs[i]) > 0]
    fixed_neg = [i for i in inter_all if int(fixed_signs[i]) < 0]
    free_cells = [i for i in inter_all if int(fixed_signs[i]) == 0]

    exc_supply = list(fixed_pos) + list(free_cells)
    exc_cursor = [0]

    def take_exc(count):
        start = exc_cursor[0]
        end = start + count
        exc_cursor[0] = end
        pool = exc_supply[start:end]
        for c in pool:
            signs[c] = 1
        return pool

    def set_params(pool, tau_v, el_v, th_v, be_v, bi_v, ig_v=0.0):
        for c in pool:
            tau_m[c] = tau_v
            e_leak[c] = el_v
            theta[c] = th_v
            beta[c] = be_v
            bias[c] = bi_v
            input_gain[c] = ig_v

    chem_map = {}
    gap_map = {}

    def connect(srcs, dsts, total_w):
        w = float(total_w) / float(len(srcs))
        for s in srcs:
            for d in dsts:
                if s != d:
                    chem_map[(s, d)] = chem_map.get((s, d), 0.0) + w

    def connect_self(pool, total_w):
        w = float(total_w) / float(len(pool) - 1)
        for s in pool:
            for d in pool:
                if s != d:
                    chem_map[(s, d)] = chem_map.get((s, d), 0.0) + w

    def add_pool_gaps(pool, w_gap=0.15):
        for k in range(len(pool) - 1):
            u = min(pool[k], pool[k + 1])
            v = max(pool[k], pool[k + 1])
            if u != v:
                gap_map[(u, v)] = w_gap

    # Allocate all excitatory interneuron pools (184 total)
    fwd_drive = take_exc(10)
    first_l = take_exc(8)
    first_r = take_exc(8)
    armed = take_exc(8)
    g_ll = take_exc(4)
    g_rr = take_exc(4)
    g_lr = take_exc(4)
    g_rl = take_exc(4)
    match_latch = take_exc(8)
    mismatch_latch = take_exc(8)

    asel_ac = take_exc(4)
    aser_ac = take_exc(4)
    down_grad = take_exc(4)
    up_grad = take_exc(4)
    c_dl = take_exc(4)
    c_vr = take_exc(4)
    c_dr = take_exc(4)
    c_vl = take_exc(4)

    steer_d_att = take_exc(4)
    steer_v_att = take_exc(4)
    steer_d_rep = take_exc(4)
    steer_v_rep = take_exc(4)
    uturn_att = take_exc(4)
    uturn_rep = take_exc(4)

    d_act = take_exc(3)
    v_act = take_exc(3)
    d_fat1 = take_exc(3)
    v_fat1 = take_exc(3)

    g_al = take_exc(6)
    g_ar = take_exc(6)
    g_pl = take_exc(6)
    g_pr = take_exc(6)
    rev_cmd = take_exc(6)
    acc_cmd = take_exc(6)

    pinch_and = take_exc(8)
    arrest_latch = take_exc(8)

    # Allocate all inhibitory interneuron pools (58 total) from disjoint supply
    used_free_exc = max(0, exc_cursor[0] - len(fixed_pos))
    inh_supply = list(fixed_neg) + list(free_cells[used_free_exc:])
    inh_cursor = [0]

    def take_inh(count):
        start = inh_cursor[0]
        end = start + count
        inh_cursor[0] = end
        pool = inh_supply[start:end]
        for c in pool:
            signs[c] = -1
        return pool

    inh_first_l = take_inh(6)
    inh_first_r = take_inh(6)
    any_cue = take_inh(6)

    asel_slow = take_inh(4)
    aser_slow = take_inh(4)

    d_inh = take_inh(3)
    v_inh = take_inh(3)
    d_fat2 = take_inh(3)
    v_fat2 = take_inh(3)

    rev_inh = take_inh(6)
    arrest_inh = take_inh(6)
    release_and = take_inh(8)

    # 1. Sensory neurons
    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]
    set_params(idx_salt, 20.0, -68.0, -45.0, 0.12, 0.0, 60.0)
    set_params(idx_ant, 25.0, -70.0, -42.0, 0.60, 0.0, 55.0)
    set_params(idx_post, 25.0, -70.0, -42.0, 0.60, 0.0, 55.0)
    set_params(idx_cue, 30.0, -70.0, -40.0, 0.60, 0.0, 55.0)

    # 2. Motor neurons (SMD stretch input_gain stays 0.0)
    set_params(idx_fwd, 40.0, -65.0, -32.0, 0.25, 0.0, 0.0)
    set_params(idx_bwd, 40.0, -65.0, -32.0, 0.40, 0.0, 0.0)
    set_params(idx_dorsal, 30.0, -65.0, -35.0, 0.20, 0.0, 0.0)
    set_params(idx_ventral, 30.0, -65.0, -35.0, 0.20, 0.0, 0.0)

    # 3. Tonic forward locomotion drive
    set_params(fwd_drive, 50.0, -35.0, -55.0, 0.60, 15.0)
    connect(fwd_drive, idx_fwd, 1.14)

    # 4. Event-driven 2-pulse cue-word state machine (LL, RR, LR, RL)
    set_params(first_l, 60.0, -70.0, -35.0, 0.60, -5.0)
    set_params(first_r, 60.0, -70.0, -35.0, 0.60, -5.0)
    connect_self(first_l, 6.0)
    connect_self(first_r, 6.0)
    connect(awcl, first_l, 2.0)
    connect(awcr, first_r, 2.0)

    set_params(inh_first_l, 25.0, -65.0, -35.0, 0.60, 0.0)
    set_params(inh_first_r, 25.0, -65.0, -35.0, 0.60, 0.0)
    connect(first_l, inh_first_l, 3.0)
    connect(first_r, inh_first_r, 3.0)
    connect(inh_first_l, first_r, 3.0)
    connect(inh_first_r, first_l, 3.0)

    set_params(any_cue, 250.0, -65.0, -52.0, 0.60, 0.0)
    connect(awcl, any_cue, 4.0)
    connect(awcr, any_cue, 4.0)

    set_params(armed, 60.0, -70.0, -35.0, 0.60, -5.0)
    connect_self(armed, 6.0)
    connect(first_l, armed, 2.0)
    connect(first_r, armed, 2.0)
    connect(any_cue, armed, 2.0)

    for gate in [g_ll, g_rr, g_lr, g_rl]:
        set_params(gate, 30.0, -75.0, -37.5, 0.70, -15.0)
    connect(awcl, g_ll, 1.0)
    connect(armed, g_ll, 1.0)
    connect(inh_first_r, g_ll, 6.0)

    connect(awcr, g_rr, 1.0)
    connect(armed, g_rr, 1.0)
    connect(inh_first_l, g_rr, 6.0)

    connect(awcr, g_lr, 1.0)
    connect(armed, g_lr, 1.0)
    connect(inh_first_r, g_lr, 6.0)

    connect(awcl, g_rl, 1.0)
    connect(armed, g_rl, 1.0)
    connect(inh_first_l, g_rl, 6.0)

    set_params(match_latch, 60.0, -70.0, -35.0, 0.60, -5.0)
    set_params(mismatch_latch, 60.0, -70.0, -35.0, 0.60, -5.0)
    connect_self(match_latch, 3.0)
    connect_self(mismatch_latch, 3.0)
    connect(g_ll, match_latch, 2.5)
    connect(g_rr, match_latch, 2.5)
    connect(g_lr, mismatch_latch, 2.5)
    connect(g_rl, mismatch_latch, 2.5)

    # 5. Mirror-symmetric half-center head CPG oscillator
    set_params(d_act, 40.0, -43.0, -45.0, 0.60, 13.0)
    set_params(v_act, 40.0, -45.0, -45.0, 0.60, 15.0)
    connect_self(d_act, 2.0)
    connect_self(v_act, 2.0)

    set_params(d_inh, 25.0, -65.0, -35.0, 0.60, 0.0)
    set_params(v_inh, 25.0, -65.0, -35.0, 0.60, 0.0)
    connect(d_act, d_inh, 3.0)
    connect(v_act, v_inh, 3.0)
    connect(d_inh, v_act, 2.5)
    connect(v_inh, d_act, 2.5)

    set_params(d_fat1, 250.0, -70.0, -51.5, 0.60, -10.0)
    set_params(v_fat1, 250.0, -70.0, -51.5, 0.60, -10.0)
    set_params(d_fat2, 250.0, -70.0, -51.5, 0.60, -10.0)
    set_params(v_fat2, 250.0, -70.0, -51.5, 0.60, -10.0)
    connect(d_act, d_fat1, 0.70)
    connect(v_act, v_fat1, 0.70)
    connect(d_fat1, d_fat2, 0.70)
    connect(v_fat1, v_fat2, 0.70)
    connect(d_fat2, d_act, 8.0)
    connect(v_fat2, v_act, 8.0)

    connect(d_act, idx_dorsal, 1.0)
    connect(v_act, idx_ventral, 1.0)

    # 6. Salt high-pass filtering, klinotaxis coincidence, and mode-gated steering
    set_params(asel_slow, 250.0, -65.0, -28.9, 0.095, 0.0)
    set_params(aser_slow, 250.0, -65.0, -28.9, 0.095, 0.0)
    connect(asel, asel_slow, 2.5)
    connect(aser, aser_slow, 2.5)

    set_params(asel_ac, 80.0, -40.0, -36.0, 0.50, 0.0)
    set_params(aser_ac, 80.0, -40.0, -36.0, 0.50, 0.0)
    connect(asel, asel_ac, 14.0)
    connect(asel_slow, asel_ac, 14.0)
    connect(aser, aser_ac, 14.0)
    connect(aser_slow, aser_ac, 14.0)

    set_params(down_grad, 250.0, -40.0, -36.5, 0.60, 0.0)
    set_params(up_grad, 250.0, -40.0, -36.5, 0.60, 0.0)
    connect(aser, down_grad, 5.0)
    connect(asel_slow, down_grad, 5.0)
    connect(asel, up_grad, 5.0)
    connect(aser_slow, up_grad, 5.0)

    for cpool in [c_dl, c_vr, c_dr, c_vl]:
        set_params(cpool, 40.0, -75.0, -37.5, 0.70, -15.0)
    connect(d_act, c_dl, 1.0)
    connect(asel_ac, c_dl, 1.0)
    connect(v_act, c_vr, 1.0)
    connect(aser_ac, c_vr, 1.0)
    connect(d_act, c_dr, 1.0)
    connect(aser_ac, c_dr, 1.0)
    connect(v_act, c_vl, 1.0)
    connect(asel_ac, c_vl, 1.0)

    for spool in [steer_d_att, steer_v_att, steer_d_rep, steer_v_rep, uturn_att, uturn_rep]:
        set_params(spool, 120.0, -75.0, -37.5, 0.70, -15.0)
    connect(match_latch, steer_d_att, 1.0)
    connect(c_dl, steer_d_att, 1.0)
    connect(c_vr, steer_d_att, 1.0)
    connect(steer_d_att, idx_dorsal, 1.4)

    connect(match_latch, steer_v_att, 1.0)
    connect(c_dr, steer_v_att, 1.0)
    connect(c_vl, steer_v_att, 1.0)
    connect(steer_v_att, idx_ventral, 1.4)

    connect(mismatch_latch, steer_d_rep, 1.0)
    connect(c_dr, steer_d_rep, 1.0)
    connect(c_vl, steer_d_rep, 1.0)
    connect(steer_d_rep, idx_dorsal, 1.4)

    connect(mismatch_latch, steer_v_rep, 1.0)
    connect(c_dl, steer_v_rep, 1.0)
    connect(c_vr, steer_v_rep, 1.0)
    connect(steer_v_rep, idx_ventral, 1.4)

    connect(match_latch, uturn_att, 1.0)
    connect(down_grad, uturn_att, 1.0)
    connect(uturn_att, idx_dorsal, 1.0)

    connect(mismatch_latch, uturn_rep, 1.0)
    connect(up_grad, uturn_rep, 1.0)
    connect(uturn_rep, idx_dorsal, 1.0)

    # 7. Context-gated touch routing and reversal/acceleration command (B2, B4)
    for tgate in [g_al, g_ar, g_pl, g_pr]:
        set_params(tgate, 30.0, -75.0, -37.5, 0.70, -15.0)
    connect(idx_ant, g_al, 1.0)
    connect(first_l, g_al, 1.0)
    connect(idx_ant, g_ar, 1.0)
    connect(first_r, g_ar, 1.0)
    connect(idx_post, g_pl, 1.0)
    connect(first_l, g_pl, 1.0)
    connect(idx_post, g_pr, 1.0)
    connect(first_r, g_pr, 1.0)

    set_params(rev_cmd, 250.0, -65.0, -55.0, 0.60, 0.0)
    set_params(acc_cmd, 250.0, -65.0, -55.0, 0.60, 0.0)
    set_params(rev_inh, 25.0, -65.0, -35.0, 0.60, 0.0)
    connect(g_al, rev_cmd, 5.0)
    connect(g_pr, rev_cmd, 5.0)
    connect(g_ar, acc_cmd, 5.0)
    connect(g_pl, acc_cmd, 5.0)
    connect(rev_cmd, idx_bwd, 3.0)
    connect(rev_cmd, rev_inh, 3.0)
    connect(rev_inh, idx_fwd, 6.0)
    connect(acc_cmd, idx_fwd, 2.5)

    # 8. Pinch coincidence arrest and double-cue release (B3)
    set_params(pinch_and, 30.0, -75.0, -37.5, 0.70, -15.0)
    connect(idx_ant, pinch_and, 1.0)
    connect(idx_post, pinch_and, 1.0)

    set_params(arrest_latch, 60.0, -70.0, -35.0, 0.60, -5.0)
    connect_self(arrest_latch, 3.0)
    connect(pinch_and, arrest_latch, 2.5)

    set_params(arrest_inh, 25.0, -65.0, -35.0, 0.60, 0.0)
    connect(arrest_latch, arrest_inh, 3.0)
    connect(arrest_inh, idx_fwd, 6.0)
    connect(arrest_inh, idx_bwd, 10.0)
    connect(arrest_inh, rev_cmd, 8.0)
    connect(arrest_inh, acc_cmd, 8.0)

    set_params(release_and, 30.0, -75.0, -37.5, 0.70, -15.0)
    connect(awcl, release_and, 1.0)
    connect(awcr, release_and, 1.0)
    connect(release_and, arrest_latch, 8.0)

    # Small intra-pool gap junctions for noise averaging
    all_pools = [
        fwd_drive, first_l, first_r, inh_first_l, inh_first_r, any_cue, armed,
        g_ll, g_rr, g_lr, g_rl, match_latch, mismatch_latch,
        asel_slow, aser_slow, asel_ac, aser_ac, down_grad, up_grad,
        c_dl, c_vr, c_dr, c_vl,
        steer_d_att, steer_v_att, steer_d_rep, steer_v_rep, uturn_att, uturn_rep,
        d_act, v_act, d_inh, v_inh, d_fat1, v_fat1, d_fat2, v_fat2,
        g_al, g_ar, g_pl, g_pr, rev_cmd, rev_inh, acc_cmd,
        pinch_and, arrest_latch, arrest_inh, release_and,
    ]
    for pool in all_pools:
        add_pool_gaps(pool, 0.15)

    input_gain = np.clip(input_gain * input_mask, 0.0, 60.0)
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.8)
    bias = np.clip(bias, -15.0, 15.0)

    chem_sources = []
    chem_destinations = []
    chem_weights = []
    for pair, w in sorted(chem_map.items()):
        if w > 0.0 and pair[0] != pair[1]:
            chem_sources.append(pair[0])
            chem_destinations.append(pair[1])
            chem_weights.append(min(50.0, float(w)))

    gap_u = []
    gap_v = []
    gap_weights = []
    for pair, w in sorted(gap_map.items()):
        if w > 0.0 and pair[0] != pair[1]:
            gap_u.append(pair[0])
            gap_v.append(pair[1])
            gap_weights.append(min(50.0, float(w)))

    groups = [
        {'family': 'B1', 'cells': list(match_latch) + list(mismatch_latch)},
        {'family': 'B1', 'cells': list(steer_d_att) + list(steer_v_att) + list(steer_d_rep) + list(steer_v_rep) + list(uturn_att) + list(uturn_rep)},
        {'family': 'B2', 'cells': list(g_al) + list(g_ar)},
        {'family': 'B2', 'cells': list(g_pl) + list(g_pr)},
        {'family': 'B3', 'cells': list(pinch_and)},
        {'family': 'B3', 'cells': list(arrest_latch) + list(arrest_inh)},
        {'family': 'B4', 'cells': list(c_dl) + list(c_vr) + list(c_dr) + list(c_vl) + list(down_grad) + list(up_grad)},
        {'family': 'B4', 'cells': list(rev_cmd) + list(rev_inh) + list(acc_cmd)},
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
