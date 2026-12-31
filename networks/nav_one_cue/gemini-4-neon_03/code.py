def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -20.0, dtype=np.float64)
    beta = np.full(n, 0.5, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        if int(fixed_signs[i]) != 0:
            signs[i] = int(fixed_signs[i])

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant = [int(x) for x in context['idx_ant_touch']]
    idx_post = [int(x) for x in context['idx_post_touch']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    idx_ventral = [int(x) for x in context['idx_motor_ventral']]
    idx_inter = sorted([int(x) for x in context['idx_interneurons']])

    asel = idx_salt[0]
    aser = idx_salt[1]
    awcl = idx_cue[0]
    awcr = idx_cue[1]

    exc_fixed = []
    inh_fixed = []
    free_inter = []
    for c in idx_inter:
        fs = int(fixed_signs[c])
        if fs > 0:
            exc_fixed.append(c)
        elif fs < 0:
            inh_fixed.append(c)
        else:
            free_inter.append(c)

    ptr = [0, 0, 0]

    def alloc_exc(count):
        out = []
        for k in range(count):
            if ptr[0] < len(exc_fixed):
                cid = exc_fixed[ptr[0]]
                ptr[0] = ptr[0] + 1
            else:
                cid = free_inter[ptr[2]]
                ptr[2] = ptr[2] + 1
                signs[cid] = 1
            out.append(cid)
        return out

    def alloc_inh(count):
        out = []
        for k in range(count):
            if ptr[1] < len(inh_fixed):
                cid = inh_fixed[ptr[1]]
                ptr[1] = ptr[1] + 1
            else:
                cid = free_inter[ptr[2]]
                ptr[2] = ptr[2] + 1
                signs[cid] = -1
            out.append(cid)
        return out

    def set_cell(cid, tm, el, th, bt, bs, ig):
        tau_m[cid] = tm
        e_leak[cid] = el
        theta[cid] = th
        beta[cid] = bt
        bias[cid] = bs
        if input_mask[cid]:
            input_gain[cid] = ig

    chem_map = {}
    gap_map = {}

    def add_chem(src, dst, w):
        s_id = int(src)
        d_id = int(dst)
        if s_id != d_id and w > 0.0:
            key = (s_id, d_id)
            chem_map[key] = chem_map.get(key, 0.0) + float(w)

    def add_gap(u, v, w):
        u_id = int(u)
        v_id = int(v)
        if u_id != v_id and w > 0.0:
            a = min(u_id, v_id)
            b = max(u_id, v_id)
            key = (a, b)
            gap_map[key] = gap_map.get(key, 0.0) + float(w)

    def set_relay(cid):
        set_cell(cid, 25.0, -65.0, -38.0, 0.50, 0.0, 0.0)

    def set_stretch(cid):
        set_cell(cid, 250.0, -70.0, -55.0, 0.80, 0.0, 0.0)

    def set_long_stretch(cid):
        set_cell(cid, 250.0, -75.0, -64.0, 0.80, 0.0, 0.0)

    def set_ring_cell(cid):
        set_cell(cid, 40.0, -65.0, -42.0, 0.50, 0.0, 0.0)

    def set_sharp(cid):
        set_cell(cid, 35.0, -65.0, -32.5, 0.80, 0.0, 0.0)

    def set_gate(cid):
        set_cell(cid, 30.0, -65.0, -38.0, 0.60, 0.0, 0.0)

    # Sensory input cells
    set_cell(asel, 150.0, -75.0, -58.0, 0.16, 0.0, 60.0)
    set_cell(aser, 150.0, -75.0, -58.0, 0.16, 0.0, 60.0)
    set_cell(awcl, 30.0, -70.0, -42.0, 0.50, 0.0, 60.0)
    set_cell(awcr, 30.0, -70.0, -42.0, 0.50, 0.0, 60.0)
    for cid in idx_ant:
        set_cell(cid, 20.0, -70.0, -42.0, 0.50, 0.0, 60.0)
    for cid in idx_post:
        set_cell(cid, 20.0, -70.0, -42.0, 0.50, 0.0, 60.0)

    # Motor readout cells (base vel ~ 0.340 mm/s, SMD stretch inputs at 0 gain)
    for cid in idx_fwd:
        set_cell(cid, 30.0, -55.0, -43.77, 0.20, 15.0, 0.0)
    for k in range(len(idx_fwd) - 1):
        add_gap(idx_fwd[k], idx_fwd[k + 1], 1.0)
    for cid in idx_bwd:
        set_cell(cid, 25.0, -65.0, -35.0, 0.40, 0.0, 0.0)
    for cid in idx_dorsal:
        set_cell(cid, 25.0, -65.0, -35.0, 0.16, 0.0, 0.0)
    for cid in idx_ventral:
        set_cell(cid, 50.0, -70.0, -20.0, 0.50, 0.0, 0.0)

    # Allocate 8 disjoint declared groups (8 interneurons each)
    g1_nav = alloc_exc(8)
    g2_upper = alloc_exc(8)
    g3_low_mem = alloc_exc(8)
    g4_ant = alloc_exc(8)
    g5_post = alloc_exc(8)
    g6_burst = alloc_exc(8)
    g7_reset = alloc_exc(7) + alloc_inh(1)
    g8_low_lower = alloc_exc(8)

    # Allocate auxiliary interneurons
    high_mem = alloc_exc(4)
    aux_exc = alloc_exc(17)
    raw_l_080 = aux_exc[0]
    raw_r_020 = aux_exc[1]
    raw_r_080 = aux_exc[2]
    raw_l_020 = aux_exc[3]
    exc_l_080 = aux_exc[4]
    asel_lin = aux_exc[5]
    diff_fast = aux_exc[6]
    diff_slow1 = aux_exc[7]
    diff_slow2 = aux_exc[8]
    cond2_high = aux_exc[9]
    upper_turn = aux_exc[10]
    cond1_low = aux_exc[11]
    ant_fast = aux_exc[12]
    arm1 = aux_exc[13]
    gap1 = aux_exc[14]
    gap_hold = aux_exc[15]
    coinc = aux_exc[16]

    aux_inh = alloc_inh(13)
    ref_inh = aux_inh[0]
    inh_l_080 = aux_inh[1]
    inh_r_020 = aux_inh[2]
    inh_r_080 = aux_inh[3]
    inh_l_020 = aux_inh[4]
    aser_lin = aux_inh[5]
    diff_slow3 = aux_inh[6]
    h_nav_good = aux_inh[7]
    g2_inh = aux_inh[8]
    low_inh = aux_inh[9]
    burst_inh = aux_inh[10]
    ant_inh = aux_inh[11]
    ant_inv_inh = aux_inh[12]

    # Constant tonic inhibitory reference (s = 1.0)
    set_cell(ref_inh, 20.0, -35.0, -65.0, 0.80, 15.0, 0.0)

    # HIGH-cue working memory ring (4 cells)
    for k in range(4):
        set_ring_cell(high_mem[k])
        add_chem(high_mem[k], high_mem[(k + 1) % 4], 2.5)
        add_chem(awcl, high_mem[k], 3.0)
    hm_out = high_mem[3]

    # G3 (F3): LOW-cue working memory ring (8 cells)
    for k in range(8):
        set_ring_cell(g3_low_mem[k])
        add_chem(g3_low_mem[k], g3_low_mem[(k + 1) % 8], 2.5)
        add_chem(awcr, g3_low_mem[k], 3.0)
    lm_out = g3_low_mem[7]
    set_relay(low_inh)
    add_chem(lm_out, low_inh, 2.5)

    # Exact steady-state sensor release at c = 0.20 and c = 0.80 (dC = 0)
    z_020 = 0.16 * (-75.0 + 60.0 * 0.20 * 0.20 + 58.0)
    s_020 = 1.0 / (1.0 + math.exp(-z_020))
    z_080 = 0.16 * (-75.0 + 60.0 * 0.20 * 0.80 + 58.0)
    s_080 = 1.0 / (1.0 + math.exp(-z_080))

    w_i_020 = 50.0 * s_020 - 0.5
    w_i_080 = 40.0 * s_080 - 0.5

    # Salt set-point comparators + sharpeners (c = 0.80 and c = 0.20)
    set_cell(raw_l_080, 250.0, -60.0, -40.0, 0.80, 0.0, 0.0)
    add_chem(asel, raw_l_080, 40.0)
    add_chem(ref_inh, raw_l_080, w_i_080)
    set_sharp(inh_l_080)
    add_chem(raw_l_080, inh_l_080, 2.0)
    set_sharp(exc_l_080)
    add_chem(raw_l_080, exc_l_080, 2.0)

    set_cell(raw_r_020, 250.0, -60.0, -40.0, 0.80, 0.0, 0.0)
    add_chem(aser, raw_r_020, 50.0)
    add_chem(ref_inh, raw_r_020, w_i_020)
    set_sharp(inh_r_020)
    add_chem(raw_r_020, inh_r_020, 2.0)

    set_cell(raw_r_080, 250.0, -60.0, -40.0, 0.80, 0.0, 0.0)
    add_chem(aser, raw_r_080, 40.0)
    add_chem(ref_inh, raw_r_080, w_i_080)
    set_sharp(inh_r_080)
    add_chem(raw_r_080, inh_r_080, 2.0)

    set_cell(raw_l_020, 250.0, -60.0, -40.0, 0.80, 0.0, 0.0)
    add_chem(asel, raw_l_020, 50.0)
    add_chem(ref_inh, raw_l_020, w_i_020)
    set_sharp(inh_l_020)
    add_chem(raw_l_020, inh_l_020, 2.0)

    # Common-mode-cancelling adaptive differential salt comparator for peak-seeking chemotaxis
    # Matched relays preserve symmetry so rectified sensory noise cancels identically in diff_fast
    set_cell(asel_lin, 20.0, -70.0, -40.0, 0.10, 0.0, 0.0)
    add_chem(asel, asel_lin, 1.5)
    set_cell(aser_lin, 20.0, -70.0, -40.0, 0.10, 0.0, 0.0)
    add_chem(aser, aser_lin, 1.5)

    # Balanced differential stage (theta = e_leak = -40 mV -> equal 40 mV exc/inh driving force)
    set_cell(diff_fast, 200.0, -40.0, -40.0, 0.30, 0.0, 0.0)
    add_chem(asel_lin, diff_fast, 1.5)
    add_chem(aser_lin, diff_fast, 1.5)

    # 3-stage unity-gain slow baseline tracker (~600 ms lag, zero startup transient at s = 0.5)
    set_cell(diff_slow1, 250.0, -57.14, -57.14, 0.175, -15.0, 0.0)
    set_cell(diff_slow2, 250.0, -57.14, -57.14, 0.175, -15.0, 0.0)
    set_cell(diff_slow3, 250.0, -57.14, -57.14, 0.175, -15.0, 0.0)
    add_chem(diff_fast, diff_slow1, 0.525)
    add_chem(diff_slow1, diff_slow2, 0.525)
    add_chem(diff_slow2, diff_slow3, 0.525)

    # Adaptive uphill detector: s_fast - 0.80 * s_slow > 0.135 (theta = -40 mV)
    set_cell(h_nav_good, 120.0, -75.0, -40.0, 0.80, -15.0, 0.0)
    add_chem(diff_fast, h_nav_good, 9.26)
    add_chem(diff_slow3, h_nav_good, 7.41)

    # G6 (F5): 3-tap anterior burst detector and 8-cell avoidance memory ring
    set_cell(ant_fast, 20.0, -70.0, -42.0, 0.50, 0.0, 0.0)
    set_cell(ant_inv_inh, 20.0, -70.0, -42.0, 0.50, 0.0, 0.0)
    for cid in idx_ant:
        add_chem(cid, ant_fast, 1.5)
        add_chem(cid, ant_inv_inh, 1.5)
    set_stretch(arm1)
    add_chem(ant_fast, arm1, 4.0)
    set_cell(gap1, 80.0, -70.0, -45.0, 0.60, 0.0, 0.0)
    add_chem(arm1, gap1, 3.0)
    add_chem(ant_inv_inh, gap1, 12.0)
    set_stretch(gap_hold)
    add_chem(gap1, gap_hold, 4.0)
    set_cell(coinc, 25.0, -75.0, -43.5, 0.80, -15.0, 0.0)
    add_chem(gap_hold, coinc, 0.70)
    add_chem(ant_fast, coinc, 0.70)

    for k in range(8):
        set_ring_cell(g6_burst[k])
        add_chem(g6_burst[k], g6_burst[(k + 1) % 8], 2.5)
    add_chem(coinc, g6_burst[0], 3.5)
    burst_out = g6_burst[7]
    set_relay(burst_inh)
    add_chem(burst_out, burst_inh, 2.5)
    for cid in idx_fwd:
        add_chem(burst_out, cid, 0.136)

    # G7 (F5): Posterior-touch reset pathway for burst ring (8-cell chain)
    for k in range(8):
        set_relay(g7_reset[k])
        if k > 0:
            add_chem(g7_reset[k - 1], g7_reset[k], 2.0)
    for cid in idx_post:
        add_chem(cid, g7_reset[0], 1.5)
    for k in range(8):
        add_chem(g7_reset[7], g6_burst[k], 8.0)

    # G2 (F2): HIGH set-point c=0.80 controller (suppresses peak-seeking and drives upper-bound turn)
    set_cell(g2_upper[0], 25.0, -75.0, -43.5, 0.80, -15.0, 0.0)
    add_chem(hm_out, g2_upper[0], 0.70)
    add_chem(exc_l_080, g2_upper[0], 0.70)
    add_chem(burst_inh, g2_upper[0], 4.0)
    for k in range(1, 8):
        set_relay(g2_upper[k])
        add_chem(g2_upper[k - 1], g2_upper[k], 2.0)
    set_relay(g2_inh)
    add_chem(g2_upper[7], g2_inh, 2.5)
    set_gate(upper_turn)
    add_chem(g2_upper[7], upper_turn, 3.0)
    add_chem(inh_r_020, upper_turn, 4.0)
    for cid in idx_dorsal:
        add_chem(upper_turn, cid, 4.0)

    # G1 (F1): Default peak-seeking navigation chain (inhibited above c=0.80 only via G2)
    set_cell(g1_nav[0], 30.0, -35.0, -50.0, 0.80, 15.0, 0.0)
    add_chem(h_nav_good, g1_nav[0], 2.0)
    add_chem(g2_inh, g1_nav[0], 4.0)
    add_chem(low_inh, g1_nav[0], 4.0)
    add_chem(burst_inh, g1_nav[0], 4.0)
    for k in range(1, 8):
        set_relay(g1_nav[k])
        add_chem(g1_nav[k - 1], g1_nav[k], 2.0)
    for cid in idx_dorsal:
        add_chem(g1_nav[7], cid, 4.0)

    # Auxiliary HIGH lower-bound gate (maintains F2 when G1 is silenced)
    set_gate(cond2_high)
    add_chem(hm_out, cond2_high, 3.0)
    add_chem(inh_l_080, cond2_high, 4.0)
    add_chem(burst_inh, cond2_high, 6.0)
    for cid in idx_dorsal:
        add_chem(cond2_high, cid, 1.0)

    # Auxiliary LOW/BURST downward drive (turns away from high c when c > 0.20)
    set_gate(cond1_low)
    add_chem(lm_out, cond1_low, 3.0)
    add_chem(burst_out, cond1_low, 3.0)
    add_chem(inh_r_080, cond1_low, 4.0)
    for cid in idx_dorsal:
        add_chem(cond1_low, cid, 4.0)

    # G8 (F6): LOW set-point lower-bound chain (stops outward drift at c = 0.20)
    set_gate(g8_low_lower[0])
    add_chem(lm_out, g8_low_lower[0], 3.0)
    add_chem(inh_l_020, g8_low_lower[0], 4.0)
    for k in range(1, 8):
        set_relay(g8_low_lower[k])
        add_chem(g8_low_lower[k - 1], g8_low_lower[k], 2.0)
    for cid in idx_dorsal:
        add_chem(g8_low_lower[7], cid, 4.0)

    # G4 (F4): Anterior touch reversal chain with zero-leak 2-stage pulse stretch
    for k in range(6):
        set_relay(g4_ant[k])
        if k > 0:
            add_chem(g4_ant[k - 1], g4_ant[k], 2.0)
    for k in range(6, 8):
        set_stretch(g4_ant[k])
        add_chem(g4_ant[k - 1], g4_ant[k], 4.0)
    for cid in idx_ant:
        add_chem(cid, g4_ant[0], 1.5)
    set_relay(ant_inh)
    add_chem(g4_ant[7], ant_inh, 3.0)
    for cid in idx_bwd:
        add_chem(g4_ant[7], cid, 6.0)
    for cid in idx_fwd:
        add_chem(ant_inh, cid, 10.0)

    # G5 (F4): Posterior touch acceleration chain with 8-stage long stretch (~4.0 s pulse)
    for k in range(8):
        set_long_stretch(g5_post[k])
        if k > 0:
            add_chem(g5_post[k - 1], g5_post[k], 6.0)
    for cid in idx_post:
        add_chem(cid, g5_post[0], 3.0)
    for cid in idx_fwd:
        add_chem(g5_post[7], cid, 8.0)

    chem_src = []
    chem_dst = []
    chem_w = []
    for key, val in sorted(chem_map.items()):
        chem_src.append(key[0])
        chem_dst.append(key[1])
        chem_w.append(min(50.0, max(1e-4, float(val))))

    gap_u = []
    gap_v = []
    gap_w = []
    for key, val in sorted(gap_map.items()):
        gap_u.append(key[0])
        gap_v.append(key[1])
        gap_w.append(min(50.0, max(1e-4, float(val))))

    groups = [
        {'family': 'F1', 'cells': [int(c) for c in g1_nav]},
        {'family': 'F2', 'cells': [int(c) for c in g2_upper]},
        {'family': 'F3', 'cells': [int(c) for c in g3_low_mem]},
        {'family': 'F4', 'cells': [int(c) for c in g4_ant]},
        {'family': 'F4', 'cells': [int(c) for c in g5_post]},
        {'family': 'F5', 'cells': [int(c) for c in g6_burst]},
        {'family': 'F5', 'cells': [int(c) for c in g7_reset]},
        {'family': 'F6', 'cells': [int(c) for c in g8_low_lower]},
    ]

    return {
        'parameters': {
            'tau_m': np.clip(tau_m, 20.0, 250.0),
            'e_leak': np.clip(e_leak, -75.0, -35.0),
            'theta': np.clip(theta, -65.0, -15.0),
            'beta': np.clip(beta, 0.05, 0.8),
            'input_gain': np.clip(input_gain, 0.0, 60.0),
            'bias': np.clip(bias, -15.0, 15.0),
        },
        'signs': signs.astype(np.int8),
        'chem_sources': np.array(chem_src, dtype=np.int32),
        'chem_destinations': np.array(chem_dst, dtype=np.int32),
        'chem_weights': np.array(chem_w, dtype=np.float64),
        'gap_u': np.array(gap_u, dtype=np.int32),
        'gap_v': np.array(gap_v, dtype=np.int32),
        'gap_weights': np.array(gap_w, dtype=np.float64),
        'groups': groups,
    }
