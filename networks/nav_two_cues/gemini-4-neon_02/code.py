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
    idx_dors = [int(x) for x in context['idx_motor_dorsal']]
    idx_vent = [int(x) for x in context['idx_motor_ventral']]
    idx_inter = sorted([int(x) for x in context['idx_interneurons']])

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -30.0, dtype=np.float64)
    beta = np.full(n, 0.5, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        if fixed_signs[i] != 0:
            signs[i] = fixed_signs[i]

    fixed_exc_inter = []
    fixed_inh_inter = []
    sel_inter = []
    for idx in idx_inter:
        fs = int(fixed_signs[idx])
        if fs > 0:
            fixed_exc_inter.append(idx)
        elif fs < 0:
            fixed_inh_inter.append(idx)
        else:
            sel_inter.append(idx)

    ptr = [0, 0, 0]

    def alloc_exc(count):
        out = []
        for k in range(count):
            if ptr[0] < len(fixed_exc_inter):
                c = fixed_exc_inter[ptr[0]]
                ptr[0] = ptr[0] + 1
            else:
                c = sel_inter[ptr[2]]
                ptr[2] = ptr[2] + 1
                signs[c] = 1
            out.append(c)
        return out

    def alloc_inh(count):
        out = []
        for k in range(count):
            if ptr[1] < len(fixed_inh_inter):
                c = fixed_inh_inter[ptr[1]]
                ptr[1] = ptr[1] + 1
            else:
                c = sel_inter[ptr[2]]
                ptr[2] = ptr[2] + 1
                signs[c] = -1
            out.append(c)
        return out

    def set_params(cells, tm, el, bs, th, bt, ig=0.0):
        for c in cells:
            tau_m[c] = tm
            e_leak[c] = el
            bias[c] = bs
            theta[c] = th
            beta[c] = bt
            input_gain[c] = ig

    chem_map = {}

    def connect(srcs, dsts, w):
        for u in srcs:
            for v in dsts:
                if u != v:
                    key = (u, v)
                    chem_map[key] = chem_map.get(key, 0.0) + w

    def make_clique(cells, w_rec):
        connect(cells, cells, w_rec)

    # Sensory input cells
    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]
    set_params(idx_salt, 20.0, -65.0, 0.0, -42.0, 0.12, 60.0)
    set_params(idx_ant, 20.0, -70.0, 0.0, -40.0, 0.50, 60.0)
    set_params(idx_post, 20.0, -70.0, 0.0, -40.0, 0.50, 60.0)
    set_params(idx_cue, 20.0, -70.0, 0.0, -40.0, 0.50, 60.0)

    # Motor readout cells
    set_params(idx_fwd, 30.0, -70.0, 0.0, -25.0, 0.30, 0.0)
    set_params(idx_bwd, 30.0, -70.0, -5.0, -40.0, 0.50, 0.0)
    set_params(idx_dors, 25.0, -70.0, 0.0, -23.33, 0.30, 0.0)
    set_params(idx_vent, 25.0, -70.0, 0.0, -23.33, 0.30, 0.0)

    # ============================================================
    # SUBSYSTEM A: CUE-WORD FINITE STATE MACHINE (B1, B2, B4)
    # ============================================================
    awcl_inh = alloc_inh(2)
    awcr_inh = alloc_inh(2)
    l_only = alloc_exc(2)
    r_only = alloc_exc(2)
    any_single_inh = alloc_inh(2)
    set_params(awcl_inh + awcr_inh + l_only + r_only + any_single_inh, 20.0, -70.0, -5.0, -40.0, 0.50)

    connect(awcl, awcl_inh, 5.0)
    connect(awcr, awcr_inh, 5.0)
    connect(awcl, l_only, 5.0)
    connect(awcr_inh, l_only, 10.0)
    connect(awcr, r_only, 5.0)
    connect(awcl_inh, r_only, 10.0)
    connect(l_only, any_single_inh, 3.0)
    connect(r_only, any_single_inh, 3.0)

    l_first_set = alloc_exc(2)
    r_first_set = alloc_exc(2)
    set_params(l_first_set + r_first_set, 40.0, -70.0, -5.0, -40.0, 0.50)

    # Group G8 (B4): First-letter working memory latches (8 cells)
    l_first = alloc_exc(4)
    r_first = alloc_exc(4)
    set_params(l_first + r_first, 50.0, -70.0, -5.0, -40.0, 0.50)
    make_clique(l_first, 2.0)
    make_clique(r_first, 2.0)

    l_first_inh = alloc_inh(2)
    r_first_inh = alloc_inh(2)
    not_l_first = alloc_inh(2)
    not_r_first = alloc_inh(2)
    set_params(l_first_inh + r_first_inh, 20.0, -70.0, -5.0, -40.0, 0.50)
    set_params(not_l_first + not_r_first, 20.0, -35.0, 15.0, -50.0, 0.50)

    connect(l_only, l_first_set, 2.5)
    connect(r_only, r_first_set, 2.5)
    connect(r_first_inh, l_first_set, 10.0)
    connect(l_first_inh, r_first_set, 10.0)
    connect(l_first_set, l_first, 2.5)
    connect(r_first_set, r_first, 2.5)
    connect(l_first, l_first_inh, 1.5)
    connect(r_first, r_first_inh, 1.5)
    connect(l_first_inh, not_l_first, 5.0)
    connect(r_first_inh, not_r_first, 5.0)

    # Inter-pulse gap detector -> ARMED latch
    armed_delay = alloc_exc(2)
    set_params(armed_delay, 250.0, -70.0, -5.0, -35.0, 0.50)
    armed = alloc_exc(4)
    set_params(armed, 50.0, -70.0, -5.0, -40.0, 0.50)
    make_clique(armed, 2.0)
    armed_inh = alloc_inh(2)
    not_armed = alloc_inh(2)
    set_params(armed_inh, 20.0, -70.0, -5.0, -40.0, 0.50)
    set_params(not_armed, 20.0, -35.0, 15.0, -50.0, 0.50)

    connect(l_first, armed_delay, 1.0)
    connect(r_first, armed_delay, 1.0)
    connect(any_single_inh, armed_delay, 10.0)
    connect(armed_delay, armed, 2.5)
    connect(armed, armed_inh, 1.5)
    connect(armed_inh, not_armed, 5.0)
    connect(armed_inh, l_first_set, 10.0)
    connect(armed_inh, r_first_set, 10.0)

    # Pulse-2 Match/Mismatch comparison gates
    gate_ll = alloc_exc(2)
    gate_rr = alloc_exc(2)
    gate_lr = alloc_exc(2)
    gate_rl = alloc_exc(2)
    set_params(gate_ll + gate_rr + gate_lr + gate_rl, 30.0, -70.0, -5.0, -40.0, 0.50)

    # Group G1 (B1): Match/Mismatch working memory latches (8 cells)
    match_latch = alloc_exc(4)
    mismatch_latch = alloc_exc(4)
    set_params(match_latch + mismatch_latch, 50.0, -70.0, -5.0, -40.0, 0.50)
    make_clique(match_latch, 2.0)
    make_clique(mismatch_latch, 2.0)

    match_inh = alloc_inh(2)
    mismatch_inh = alloc_inh(2)
    not_match = alloc_inh(2)
    not_mismatch = alloc_inh(2)
    set_params(match_inh + mismatch_inh, 20.0, -70.0, -5.0, -40.0, 0.50)
    set_params(not_match + not_mismatch, 20.0, -35.0, 15.0, -50.0, 0.50)

    connect(l_only, gate_ll, 2.5)
    connect(not_armed, gate_ll, 10.0)
    connect(not_l_first, gate_ll, 10.0)
    connect(mismatch_inh, gate_ll, 10.0)

    connect(r_only, gate_rr, 2.5)
    connect(not_armed, gate_rr, 10.0)
    connect(not_r_first, gate_rr, 10.0)
    connect(mismatch_inh, gate_rr, 10.0)

    connect(r_only, gate_lr, 2.5)
    connect(not_armed, gate_lr, 10.0)
    connect(not_l_first, gate_lr, 10.0)
    connect(match_inh, gate_lr, 10.0)

    connect(l_only, gate_rl, 2.5)
    connect(not_armed, gate_rl, 10.0)
    connect(not_r_first, gate_rl, 10.0)
    connect(match_inh, gate_rl, 10.0)

    connect(gate_ll, match_latch, 2.5)
    connect(gate_rr, match_latch, 2.5)
    connect(gate_lr, mismatch_latch, 2.5)
    connect(gate_rl, mismatch_latch, 2.5)

    connect(match_latch, match_inh, 1.5)
    connect(mismatch_latch, mismatch_inh, 1.5)
    connect(match_inh, not_match, 5.0)
    connect(mismatch_inh, not_mismatch, 5.0)

    # ============================================================
    # SUBSYSTEM B: DISTRIBUTED CRUISE DRIVE & SYMMETRIC HEAD CPG
    # ============================================================
    cruise_drive = alloc_exc(20)
    set_params(cruise_drive, 30.0, -35.0, 15.0, -50.0, 0.50)
    connect(cruise_drive, idx_fwd, 0.10)

    cpg_d = alloc_exc(1)
    cpg_v = alloc_exc(1)
    cpg_d_inh = alloc_inh(1)
    cpg_v_inh = alloc_inh(1)
    cpg_boot = alloc_inh(1)
    da_exc = alloc_exc(3)
    da_inh = alloc_inh(1)
    va_exc = alloc_exc(3)
    va_inh = alloc_inh(1)

    set_params(cpg_d + cpg_v, 25.0, -35.0, 15.0, -50.0, 0.50)
    set_params(cpg_d_inh + cpg_v_inh, 20.0, -70.0, -5.0, -40.0, 0.50)
    set_params(cpg_boot, 50.0, -35.0, -15.0, -42.0, 0.80)
    set_params(da_exc + da_inh + va_exc + va_inh, 250.0, -70.0, 0.0, -33.0, 0.50)

    connect(cpg_boot, cpg_v, 6.0)
    connect(cpg_d, cpg_d_inh, 5.0)
    connect(cpg_d_inh, cpg_v, 6.0)
    connect(cpg_v, cpg_v_inh, 5.0)
    connect(cpg_v_inh, cpg_d, 6.0)

    connect(cpg_d, [da_exc[0]], 1.8)
    connect([da_exc[0]], [da_exc[1]], 1.8)
    connect([da_exc[1]], [da_exc[2]], 1.8)
    connect([da_exc[2]], da_inh, 1.8)
    connect(da_inh, cpg_d, 8.0)

    connect(cpg_v, [va_exc[0]], 1.8)
    connect([va_exc[0]], [va_exc[1]], 1.8)
    connect([va_exc[1]], [va_exc[2]], 1.8)
    connect([va_exc[2]], va_inh, 1.8)
    connect(va_inh, cpg_v, 8.0)

    cpg_d_out = alloc_exc(10)
    cpg_v_out = alloc_exc(10)
    set_params(cpg_d_out + cpg_v_out, 20.0, -70.0, -5.0, -40.0, 0.50)
    connect(cpg_d, cpg_d_out, 4.0)
    connect(cpg_v, cpg_v_out, 4.0)
    connect(cpg_d_out, idx_dors, 0.20)
    connect(cpg_v_out, idx_vent, 0.20)

    # ============================================================
    # SUBSYSTEM C: SALT KLINOTAXIS & WRONG-WAY U-TURN (B1, B4)
    # ============================================================
    # Group G2 (B1): Salt sensory relays (8 cells)
    asel_rel = alloc_exc(4)
    aser_rel = alloc_exc(4)
    set_params(asel_rel + aser_rel, 20.0, -70.0, 0.0, -35.0, 0.15)
    connect(asel, asel_rel, 3.0)
    connect(aser, aser_rel, 3.0)

    k_ld = alloc_exc(2)
    k_lv = alloc_exc(2)
    k_rd = alloc_exc(2)
    k_rv = alloc_exc(2)
    set_params(k_ld + k_lv + k_rd + k_rv, 40.0, -70.0, 0.0, -38.0, 0.15)
    connect(asel_rel, k_ld, 0.75)
    connect(cpg_v_inh, k_ld, 25.0)
    connect(asel_rel, k_lv, 0.75)
    connect(cpg_d_inh, k_lv, 25.0)
    connect(aser_rel, k_rd, 0.75)
    connect(cpg_v_inh, k_rd, 25.0)
    connect(aser_rel, k_rv, 0.75)
    connect(cpg_d_inh, k_rv, 25.0)

    grad_d_exc = alloc_exc(2)
    grad_v_exc = alloc_exc(2)
    grad_d_inh = alloc_inh(2)
    grad_v_inh = alloc_inh(2)
    set_params(grad_d_exc + grad_v_exc + grad_d_inh + grad_v_inh, 250.0, -70.0, 0.0, -35.0, 0.12)
    connect(k_ld, grad_d_exc + grad_d_inh, 1.5)
    connect(k_rv, grad_d_exc + grad_d_inh, 1.5)
    connect(k_lv, grad_v_exc + grad_v_inh, 1.5)
    connect(k_rd, grad_v_exc + grad_v_inh, 1.5)

    diff_d = alloc_exc(2)
    diff_v = alloc_exc(2)
    set_params(diff_d + diff_v, 60.0, -70.0, 0.0, -40.0, 0.40)
    connect(grad_d_exc, diff_d, 2.5)
    connect(grad_v_inh, diff_d, 3.0)
    connect(grad_v_exc, diff_v, 2.5)
    connect(grad_d_inh, diff_v, 3.0)

    il_high_inh = alloc_inh(2)
    ir_high_inh = alloc_inh(2)
    set_params(il_high_inh + ir_high_inh, 30.0, -70.0, -5.0, -42.0, 0.60)
    connect(asel_rel, il_high_inh, 0.50)
    connect(aser_rel, ir_high_inh, 0.50)

    u_attr_d = alloc_exc(4)
    u_avoid_d = alloc_exc(4)
    set_params([u_attr_d[0], u_avoid_d[0]], 250.0, -70.0, -5.0, -38.0, 0.40)
    set_params(u_attr_d[1:] + u_avoid_d[1:], 250.0, -70.0, 0.0, -33.0, 0.50)

    connect(aser_rel, [u_attr_d[0]], 0.75)
    connect([u_attr_d[0]], [u_attr_d[1]], 1.8)
    connect([u_attr_d[1]], [u_attr_d[2]], 1.8)
    connect([u_attr_d[2]], [u_attr_d[3]], 1.8)
    connect(il_high_inh, u_attr_d, 10.0)
    connect(not_match, u_attr_d, 10.0)

    connect(asel_rel, [u_avoid_d[0]], 0.75)
    connect([u_avoid_d[0]], [u_avoid_d[1]], 1.8)
    connect([u_avoid_d[1]], [u_avoid_d[2]], 1.8)
    connect([u_avoid_d[2]], [u_avoid_d[3]], 1.8)
    connect(ir_high_inh, u_avoid_d, 10.0)
    connect(not_mismatch, u_avoid_d, 10.0)

    # Group G7 (B4): Match/Mismatch steering & U-turn output gates (12 cells)
    attr_d = alloc_exc(2)
    attr_v = alloc_exc(2)
    avoid_d = alloc_exc(2)
    avoid_v = alloc_exc(2)
    u_attr = alloc_exc(2)
    u_avoid = alloc_exc(2)
    u_turn_inh = alloc_inh(2)

    set_params(attr_d + attr_v + avoid_d + avoid_v, 40.0, -70.0, 0.0, -35.0, 0.15)
    set_params(u_attr + u_avoid, 250.0, -70.0, 0.0, -33.0, 0.50)
    set_params(u_turn_inh, 20.0, -70.0, -5.0, -40.0, 0.50)

    connect(diff_d, attr_d, 1.5)
    connect(not_match, attr_d, 10.0)
    connect(attr_d, idx_dors, 1.0)

    connect(diff_v, attr_v, 1.5)
    connect(not_match, attr_v, 10.0)
    connect(attr_v, idx_vent, 1.0)

    connect(diff_v, avoid_d, 1.5)
    connect(not_mismatch, avoid_d, 10.0)
    connect(avoid_d, idx_dors, 1.0)

    connect(diff_d, avoid_v, 1.5)
    connect(not_mismatch, avoid_v, 10.0)
    connect(avoid_v, idx_vent, 1.0)

    connect([u_attr_d[3]], u_attr, 2.0)
    connect(il_high_inh, u_attr, 10.0)
    connect(not_match, u_attr, 10.0)
    connect(u_attr, idx_dors, 5.0)
    connect(u_attr, u_turn_inh, 3.0)

    connect([u_avoid_d[3]], u_avoid, 2.0)
    connect(ir_high_inh, u_avoid, 10.0)
    connect(not_mismatch, u_avoid, 10.0)
    connect(u_avoid, idx_dors, 5.0)
    connect(u_avoid, u_turn_inh, 3.0)

    connect(u_turn_inh, idx_vent, 10.0)

    # ============================================================
    # SUBSYSTEM D: CONTEXT-GATED TOUCH REFLEXES (B2, B4)
    # ============================================================
    ant_inh = alloc_inh(2)
    post_inh = alloc_inh(2)
    ant_only = alloc_exc(2)
    post_only = alloc_exc(2)
    not_post = alloc_inh(2)
    set_params(ant_inh + post_inh + ant_only + post_only, 20.0, -70.0, -5.0, -40.0, 0.50)
    set_params(not_post, 20.0, -35.0, 15.0, -50.0, 0.50)

    connect(idx_ant, ant_inh, 2.0)
    connect(idx_post, post_inh, 3.0)
    connect(idx_ant, ant_only, 2.0)
    connect(post_inh, ant_only, 10.0)
    connect(idx_post, post_only, 3.0)
    connect(ant_inh, post_only, 10.0)
    connect(post_inh, not_post, 5.0)

    # Group G3 (B2): Context-touch Reversal pathway (8 cells)
    rev_l_ant = alloc_exc(2)
    rev_r_post = alloc_exc(2)
    rev_ext1 = alloc_exc(2)
    rev_ext2 = alloc_exc(2)
    rev_inh = alloc_inh(2)
    set_params(rev_l_ant + rev_r_post, 25.0, -70.0, -5.0, -40.0, 0.50)
    set_params(rev_ext1 + rev_ext2, 250.0, -70.0, -5.0, -60.0, 0.50)
    set_params(rev_inh, 20.0, -70.0, -5.0, -40.0, 0.50)

    connect(ant_only, rev_l_ant, 4.0)
    connect(not_l_first, rev_l_ant, 10.0)
    connect(post_only, rev_r_post, 4.0)
    connect(not_r_first, rev_r_post, 10.0)
    connect(rev_l_ant, rev_ext1, 4.0)
    connect(rev_r_post, rev_ext1, 4.0)
    connect(rev_ext1, rev_ext2, 4.0)
    connect(rev_ext2, idx_bwd, 4.0)
    connect(rev_ext2, rev_inh, 4.0)
    connect(rev_inh, cruise_drive, 10.0)
    connect(rev_inh, idx_fwd, 12.0)

    # Group G4 (B2): Context-touch Acceleration pathway (8 cells)
    acc_l_post = alloc_exc(2)
    acc_r_ant = alloc_exc(2)
    acc_ext1 = alloc_exc(2)
    acc_ext2 = alloc_exc(2)
    set_params(acc_l_post + acc_r_ant, 25.0, -70.0, -5.0, -40.0, 0.50)
    set_params(acc_ext1 + acc_ext2, 250.0, -70.0, -5.0, -60.0, 0.50)

    connect(post_only, acc_l_post, 4.0)
    connect(not_l_first, acc_l_post, 10.0)
    connect(ant_only, acc_r_ant, 4.0)
    connect(not_r_first, acc_r_ant, 10.0)
    connect(acc_l_post, acc_ext1, 4.0)
    connect(acc_r_ant, acc_ext1, 4.0)
    connect(acc_ext1, acc_ext2, 4.0)
    connect(rev_inh, acc_ext2, 10.0)
    connect(acc_ext2, idx_fwd, 8.0)

    # ============================================================
    # SUBSYSTEM E: PINCH ARREST & DUAL-CUE RELEASE (B3)
    # ============================================================
    # Group G5 (B3): Pinch coincidence detector (8 cells)
    pinch_and = alloc_exc(8)
    set_params(pinch_and, 25.0, -70.0, -5.0, -40.0, 0.50)
    connect(idx_ant, pinch_and, 2.0)
    connect(not_post, pinch_and, 10.0)

    # Group G6 (B3): Arrest SR bistable latch (8 cells)
    arrest_latch = alloc_exc(8)
    set_params(arrest_latch, 40.0, -70.0, -5.0, -40.0, 0.50)
    make_clique(arrest_latch, 0.85)

    not_awcr = alloc_inh(2)
    both_cue_inh = alloc_inh(2)
    arrest_inh = alloc_inh(2)
    set_params(not_awcr, 20.0, -35.0, 15.0, -50.0, 0.50)
    set_params(both_cue_inh + arrest_inh, 25.0, -70.0, -5.0, -40.0, 0.50)

    connect(awcr_inh, not_awcr, 5.0)
    connect(awcl, both_cue_inh, 5.0)
    connect(not_awcr, both_cue_inh, 10.0)

    connect(pinch_and, arrest_latch, 1.0)
    connect(both_cue_inh, arrest_latch, 10.0)
    connect(arrest_latch, arrest_inh, 1.0)
    connect(arrest_inh, cruise_drive, 10.0)
    connect(arrest_inh, idx_fwd, 12.0)
    connect(arrest_inh, idx_bwd, 12.0)
    connect(arrest_inh, rev_ext2, 10.0)
    connect(arrest_inh, acc_ext2, 10.0)

    # Enforce strict parameter bounds and input_mask
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.80)
    bias = np.clip(bias, -15.0, 15.0)
    input_gain = np.clip(input_gain, 0.0, 60.0) * input_mask.astype(np.float64)

    # Pack chemical edges deterministically
    sorted_keys = sorted(chem_map.keys())
    chem_src = []
    chem_dst = []
    chem_w = []
    for key in sorted_keys:
        w = float(chem_map[key])
        if w > 0.0 and key[0] != key[1]:
            chem_src.append(int(key[0]))
            chem_dst.append(int(key[1]))
            chem_w.append(min(50.0, w))

    groups = [
        {'family': 'B1', 'cells': [int(c) for c in (match_latch + mismatch_latch)]},
        {'family': 'B1', 'cells': [int(c) for c in (asel_rel + aser_rel)]},
        {'family': 'B2', 'cells': [int(c) for c in (rev_l_ant + rev_r_post + rev_ext1 + rev_ext2)]},
        {'family': 'B2', 'cells': [int(c) for c in (acc_l_post + acc_r_ant + acc_ext1 + acc_ext2)]},
        {'family': 'B3', 'cells': [int(c) for c in pinch_and]},
        {'family': 'B3', 'cells': [int(c) for c in arrest_latch]},
        {'family': 'B4', 'cells': [int(c) for c in (attr_d + attr_v + avoid_d + avoid_v + u_attr + u_avoid)]},
        {'family': 'B4', 'cells': [int(c) for c in (l_first + r_first)]},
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
        'chem_sources': np.array(chem_src, dtype=np.int32),
        'chem_destinations': np.array(chem_dst, dtype=np.int32),
        'chem_weights': np.array(chem_w, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups,
    }
