def lp1_v_det(u_val):
    v_ase = -65.0 + 60.0 * u_val
    s_ase = 1.0 / (1.0 + math.exp(-0.18 * (v_ase + 56.0)))
    v_lp1 = -90.0 / (1.0 + 2.0 * s_ase)
    s_lp1 = 1.0 / (1.0 + math.exp(-0.075 * (v_lp1 + 45.0)))
    return -90.0 / (1.0 + 2.0 * s_lp1)


def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int32)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant_touch = [int(x) for x in context['idx_ant_touch']]
    idx_post_touch = [int(x) for x in context['idx_post_touch']]
    idx_proprio_dorsal = [int(x) for x in context['idx_proprio_dorsal']]
    idx_proprio_ventral = [int(x) for x in context['idx_proprio_ventral']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_cue_b = [int(x) for x in context['idx_cue_b']]
    idx_motor_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_motor_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_motor_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    idx_motor_ventral = [int(x) for x in context['idx_motor_ventral']]

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -35.0, dtype=np.float64)
    beta = np.full(n, 0.2, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, 1).astype(np.int32)

    reserved = {}
    for group in [
        idx_salt,
        idx_ant_touch,
        idx_post_touch,
        idx_proprio_dorsal,
        idx_proprio_ventral,
        idx_cue,
        idx_cue_b,
        idx_motor_fwd,
        idx_motor_bwd,
        idx_motor_dorsal,
        idx_motor_ventral,
    ]:
        for idx in group:
            reserved[idx] = 1
    for idx in range(n):
        if bool(input_mask[idx]):
            reserved[idx] = 1

    pool_exc = []
    pool_inh = []
    pool_sel = []
    for idx in range(n):
        if idx not in reserved:
            fs = int(fixed_signs[idx])
            if fs == 1:
                pool_exc.append(idx)
            elif fs == -1:
                pool_inh.append(idx)
            else:
                pool_sel.append(idx)

    ptr = [0, 0, 0]
    chem_map = {}
    gap_map = {}

    def set_params(idx, tm, el, th, bt, bs, ig=0.0):
        tau_m[idx] = tm
        e_leak[idx] = el
        theta[idx] = th
        beta[idx] = bt
        bias[idx] = bs
        if bool(input_mask[idx]):
            input_gain[idx] = ig

    def alloc(sign_val):
        if sign_val == 1:
            if ptr[0] < len(pool_exc):
                idx = pool_exc[ptr[0]]
                ptr[0] = ptr[0] + 1
            else:
                idx = pool_sel[ptr[2]]
                ptr[2] = ptr[2] + 1
            signs[idx] = 1
            return idx
        if ptr[1] < len(pool_inh):
            idx = pool_inh[ptr[1]]
            ptr[1] = ptr[1] + 1
        else:
            idx = pool_sel[ptr[2]]
            ptr[2] = ptr[2] + 1
        signs[idx] = -1
        return idx

    def add_chem(src, dst, w):
        s_idx = int(src)
        d_idx = int(dst)
        if s_idx == d_idx or w <= 0.0:
            return
        key = (s_idx, d_idx)
        if key in chem_map:
            chem_map[key] = min(50.0, chem_map[key] + float(w))
        else:
            chem_map[key] = min(50.0, float(w))

    def add_gap(u, v, w):
        u_idx = int(u)
        v_idx = int(v)
        if u_idx == v_idx or w <= 0.0:
            return
        key = (u_idx, v_idx) if u_idx < v_idx else (v_idx, u_idx)
        if key in gap_map:
            gap_map[key] = min(50.0, gap_map[key] + float(w))
        else:
            gap_map[key] = min(50.0, float(w))

    tonic_e = alloc(1)
    set_params(tonic_e, 20.0, -35.0, -60.0, 0.8, 15.0)
    tonic_i = alloc(-1)
    set_params(tonic_i, 20.0, -35.0, -60.0, 0.8, 15.0)

    def make_not(in_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1):
        out = alloc(sign_val)
        if start_high:
            set_params(out, tau, -35.0, -40.0, bt, -5.0)
        else:
            set_params(out, tau, -55.0, -40.0, bt, 15.0)
        add_chem(tonic_e, out, 4.0)
        add_chem(in_i, out, 8.0)
        return out

    def make_follow(in_e, tau=20.0, sign_val=-1, w=2.0, bt=0.6):
        out = alloc(sign_val)
        set_params(out, tau, -70.0, -40.0, bt, -10.0)
        add_chem(in_e, out, w)
        return out

    def make_and(not_a_i, not_b_i, tau=20.0, sign_val=1):
        out = alloc(sign_val)
        set_params(out, tau, -65.0, -40.0, 0.5, 0.0)
        add_chem(tonic_e, out, 6.0)
        add_chem(not_a_i, out, 18.0)
        add_chem(not_b_i, out, 18.0)
        return out

    def make_or(exc_list, tau=20.0, sign_val=1, w=4.0):
        out = alloc(sign_val)
        set_params(out, tau, -70.0, -40.0, 0.5, -10.0)
        for src in exc_list:
            add_chem(src, out, w)
        return out

    def make_latch(set_exc_list, rst_inh_list):
        la = alloc(1)
        lb = alloc(1)
        set_params(la, 60.0, -70.0, -40.0, 0.5, -10.0)
        set_params(lb, 60.0, -70.0, -40.0, 0.5, -10.0)
        add_chem(la, lb, 8.0)
        add_chem(lb, la, 8.0)
        add_gap(la, lb, 0.5)
        for src in set_exc_list:
            add_chem(src, la, 4.0)
            add_chem(src, lb, 4.0)
        for src in rst_inh_list:
            add_chem(src, la, 30.0)
            add_chem(src, lb, 30.0)
        li = make_follow(la, tau=20.0, sign_val=-1, w=2.0)
        not_li = make_not(li, start_high=True, tau=20.0, bt=0.6, sign_val=-1)
        return la, li, not_li

    def ensure_exc(idx):
        if int(fixed_signs[idx]) == 0:
            signs[idx] = 1
        if int(signs[idx]) == 1:
            return idx
        inv_i = make_not(idx, start_high=True, tau=20.0, bt=0.6, sign_val=-1)
        return make_not(inv_i, start_high=False, tau=20.0, bt=0.6, sign_val=1)

    # 1. Sensory front-end
    asel = idx_salt[0]
    aser = idx_salt[1]
    set_params(asel, 40.0, -65.0, -56.0, 0.18, 0.0, 60.0)
    set_params(aser, 40.0, -65.0, -56.0, 0.18, 0.0, 60.0)
    asel_e = ensure_exc(asel)
    aser_e = ensure_exc(aser)

    ant_e_list = []
    for idx in idx_ant_touch:
        set_params(idx, 25.0, -65.0, -40.0, 0.5, 0.0, 60.0)
        ant_e_list.append(ensure_exc(idx))

    post_e_list = []
    for idx in idx_post_touch:
        set_params(idx, 25.0, -65.0, -40.0, 0.5, 0.0, 60.0)
        post_e_list.append(ensure_exc(idx))

    cue_high = idx_cue[0]
    cue_low = idx_cue[1]
    set_params(cue_high, 40.0, -65.0, -40.0, 0.5, 0.0, 60.0)
    set_params(cue_low, 40.0, -65.0, -40.0, 0.5, 0.0, 60.0)
    cue_high_e = ensure_exc(cue_high)
    cue_low_e = ensure_exc(cue_low)

    cue_keep = idx_cue_b[0]
    cue_swap = idx_cue_b[1]
    set_params(cue_keep, 40.0, -65.0, -40.0, 0.5, 0.0, 60.0)
    set_params(cue_swap, 40.0, -65.0, -40.0, 0.5, 0.0, 60.0)
    cue_keep_e = ensure_exc(cue_keep)
    cue_swap_e = ensure_exc(cue_swap)

    for idx in idx_proprio_dorsal:
        input_gain[idx] = 0.0
    for idx in idx_proprio_ventral:
        input_gain[idx] = 0.0

    # 2. Persistent Cue A and Cue B memory latches
    m_high, m_high_i, not_m_high = make_latch([cue_high_e], [])
    m_low, m_low_i, not_m_low = make_latch([cue_low_e], [])
    cue_keep_i = make_follow(cue_keep_e, tau=20.0, sign_val=-1, w=4.0)
    m_swap, m_swap_i, not_m_swap = make_latch([cue_swap_e], [cue_keep_i])

    # 3. Touch summarizers and F5 multi-tap anterior burst detector
    ant_sum = make_or(ant_e_list, tau=20.0, sign_val=1, w=4.0)
    ant_sum_i = make_follow(ant_sum, tau=20.0, sign_val=-1, w=4.0)
    not_ant_sum = make_not(ant_sum_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    post_sum = make_or(post_e_list, tau=20.0, sign_val=1, w=4.0)
    post_sum_i = make_follow(post_sum, tau=20.0, sign_val=-1, w=4.0)
    not_post_sum = make_not(post_sum_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    ant_del_i = alloc(-1)
    set_params(ant_del_i, 220.0, -70.0, -45.0, 0.6, -10.0)
    add_chem(ant_sum, ant_del_i, 2.0)

    ant_edge = alloc(1)
    set_params(ant_edge, 20.0, -70.0, -40.0, 0.5, -10.0)
    add_chem(ant_sum, ant_edge, 4.0)
    add_chem(ant_del_i, ant_edge, 12.0)
    ant_edge_i = make_follow(ant_edge, tau=20.0, sign_val=-1, w=4.0)
    not_ant_edge = make_not(ant_edge_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    w1_a = alloc(1)
    set_params(w1_a, 250.0, -70.0, -52.0, 0.5, -10.0)
    add_chem(ant_edge, w1_a, 4.0)

    w1_b = alloc(1)
    set_params(w1_b, 250.0, -70.0, -52.0, 0.5, -10.0)
    add_chem(w1_a, w1_b, 2.5)

    w1_c = alloc(1)
    set_params(w1_c, 250.0, -70.0, -58.0, 0.5, -10.0)
    add_chem(w1_b, w1_c, 2.5)
    w1_c_i = make_follow(w1_c, tau=20.0, sign_val=-1, w=4.0)
    not_w1_c = make_not(w1_c_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    burst_trig = make_and(not_ant_edge, not_w1_c, tau=20.0, sign_val=1)
    m_burst, m_burst_i, not_m_burst = make_latch([burst_trig], [post_sum_i])

    # 4. Cue-B KEEP/SWAP touch routing and escape pulse shapers
    rev_keep = make_and(not_ant_sum, m_swap_i, tau=20.0, sign_val=1)
    rev_swap = make_and(not_post_sum, not_m_swap, tau=20.0, sign_val=1)
    acc_keep = make_and(not_post_sum, m_swap_i, tau=20.0, sign_val=1)
    acc_swap = make_and(not_ant_sum, not_m_swap, tau=20.0, sign_val=1)

    trig_rev = make_or([rev_keep, rev_swap], tau=20.0, sign_val=1, w=4.0)
    trig_acc = make_or([acc_keep, acc_swap], tau=20.0, sign_val=1, w=4.0)

    rev_1 = alloc(1)
    set_params(rev_1, 250.0, -70.0, -55.0, 0.5, -10.0)
    add_chem(trig_rev, rev_1, 4.0)
    rev_2 = alloc(1)
    set_params(rev_2, 250.0, -70.0, -55.0, 0.5, -10.0)
    add_chem(rev_1, rev_2, 4.0)
    rev_out = make_or([rev_1, rev_2], tau=20.0, sign_val=1, w=4.0)
    rev_out_i = make_or([rev_1, rev_2], tau=20.0, sign_val=-1, w=4.0)

    acc_1 = alloc(1)
    set_params(acc_1, 250.0, -70.0, -55.0, 0.5, -10.0)
    add_chem(trig_acc, acc_1, 4.0)
    acc_2 = alloc(1)
    set_params(acc_2, 250.0, -70.0, -55.0, 0.5, -10.0)
    add_chem(acc_1, acc_2, 4.0)
    acc_out = make_or([acc_1, acc_2], tau=20.0, sign_val=1, w=4.0)

    for idx in idx_motor_fwd:
        set_params(idx, 40.0, -65.0, -40.0, 0.25, 0.0)
        add_chem(tonic_e, idx, 0.795)
        add_chem(acc_out, idx, 10.0)
        add_chem(rev_out_i, idx, 10.0)

    for idx in idx_motor_bwd:
        set_params(idx, 40.0, -70.0, -40.0, 0.5, -10.0)
        add_chem(rev_out, idx, 4.0)

    # 5. Three-state target mode (PEAK / HIGH / LOW)
    mode_peak = make_and(m_high_i, m_low_i, tau=20.0, sign_val=1)
    mode_high_i = make_and(not_m_high, m_burst_i, tau=20.0, sign_val=-1)
    not_mode_high = make_not(mode_high_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)
    high_burst = make_and(not_m_high, not_m_burst, tau=20.0, sign_val=1)
    mode_low_i = make_or([m_low, high_burst], tau=20.0, sign_val=-1, w=4.0)
    not_mode_low = make_not(mode_low_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    # 6. Salt temporal filters, zero-offset high-pass, and concentration detectors
    asel_lp1 = alloc(1)
    set_params(asel_lp1, 250.0, -75.0, -45.0, 0.075, -15.0)
    add_chem(asel_e, asel_lp1, 2.0)
    asel_lp2_i = alloc(-1)
    set_params(asel_lp2_i, 250.0, -75.0, -45.0, 0.075, -15.0)
    add_chem(asel_lp1, asel_lp2_i, 2.0)
    asel_hp = alloc(1)
    set_params(asel_hp, 25.0, -55.0, -40.0, 0.30, 15.0)
    add_chem(asel_e, asel_hp, 6.0)
    add_chem(asel_lp2_i, asel_hp, 6.0)

    aser_lp1 = alloc(1)
    set_params(aser_lp1, 250.0, -75.0, -45.0, 0.075, -15.0)
    add_chem(aser_e, aser_lp1, 2.0)
    aser_lp2_i = alloc(-1)
    set_params(aser_lp2_i, 250.0, -75.0, -45.0, 0.075, -15.0)
    add_chem(aser_lp1, aser_lp2_i, 2.0)
    aser_hp = alloc(1)
    set_params(aser_hp, 25.0, -55.0, -40.0, 0.30, 15.0)
    add_chem(aser_e, aser_hp, 6.0)
    add_chem(aser_lp2_i, aser_hp, 6.0)

    def make_below_det(lp1_src, u_thresh):
        d_gt = alloc(-1)
        set_params(d_gt, 150.0, -75.0, lp1_v_det(u_thresh), 0.8, -15.0)
        add_chem(lp1_src, d_gt, 2.0)
        det_i = make_not(d_gt, start_high=False, tau=20.0, bt=0.8, sign_val=-1)
        return make_not(det_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    not_above_81 = make_below_det(aser_lp1, 0.20 * (1.0 - 0.81))
    not_below_77 = make_below_det(asel_lp1, 0.20 * 0.77)
    not_below_17 = make_below_det(asel_lp1, 0.20 * 0.17)
    not_above_205 = make_below_det(aser_lp1, 0.20 * (1.0 - 0.205))

    dc_neg_i = alloc(-1)
    set_params(dc_neg_i, 200.0, -75.0, lp1_v_det(0.24), 0.8, -15.0)
    add_chem(aser_lp1, dc_neg_i, 2.0)
    not_dc_neg = make_not(dc_neg_i, start_high=True, tau=20.0, bt=0.8, sign_val=-1)

    dc_pos_i = alloc(-1)
    set_params(dc_pos_i, 200.0, -75.0, lp1_v_det(0.24), 0.8, -15.0)
    add_chem(asel_lp1, dc_pos_i, 2.0)
    not_dc_pos = make_not(dc_pos_i, start_high=True, tau=20.0, bt=0.8, sign_val=-1)

    # 7. Valence hysteresis latch (climb UP vs DOWN) and wrong-way U-turn
    set_h_up = make_and(not_mode_high, not_below_77, tau=20.0, sign_val=1)
    set_l_up = make_and(not_mode_low, not_below_17, tau=20.0, sign_val=1)
    set_up = make_or([mode_peak, set_h_up, set_l_up], tau=20.0, sign_val=1, w=4.0)

    rst_h_dn = make_and(not_mode_high, not_above_81, tau=20.0, sign_val=1)
    rst_l_dn = make_and(not_mode_low, not_above_205, tau=20.0, sign_val=1)
    rst_up_i = make_or([rst_h_dn, rst_l_dn, burst_trig], tau=20.0, sign_val=-1, w=4.0)

    val_up, val_up_i, not_val_up = make_latch([set_up], [rst_up_i])

    turn_up_neg = make_and(not_val_up, not_dc_neg, tau=20.0, sign_val=1)
    turn_dn_pos = make_and(val_up_i, not_dc_pos, tau=20.0, sign_val=1)
    turn_wrong = make_or([turn_up_neg, turn_dn_pos], tau=25.0, sign_val=1, w=4.0)
    turn_wrong_i = make_or([turn_up_neg, turn_dn_pos], tau=25.0, sign_val=-1, w=4.0)

    # 8. Five-stage inhibitory ring CPG and phase-locked klinotaxis steering
    osc = [alloc(-1) for idx in range(5)]
    for k in range(5):
        if k % 2 == 0:
            set_params(osc[k], 250.0, -35.0, -46.0, 0.6, 0.0)
        else:
            set_params(osc[k], 250.0, -50.0, -46.0, 0.6, 15.0)
    for k in range(5):
        add_chem(osc[k], osc[(k + 1) % 5], 1.5)

    not_o1 = make_not(osc[0], start_high=False, tau=20.0, bt=0.6, sign_val=-1)
    not_o2 = make_not(osc[1], start_high=True, tau=20.0, bt=0.6, sign_val=-1)
    o1_e = make_not(not_o1, start_high=True, tau=20.0, bt=0.6, sign_val=1)
    o2_e = make_not(not_o2, start_high=False, tau=20.0, bt=0.6, sign_val=1)

    o1_only_i = make_and(not_o1, osc[1], tau=20.0, sign_val=-1)
    not_o1_only = make_not(o1_only_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)
    o2_only_i = make_and(not_o2, osc[0], tau=20.0, sign_val=-1)
    not_o2_only = make_not(o2_only_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    sp_1 = make_and(not_val_up, not_o1_only, tau=20.0, sign_val=1)
    sp_2 = make_and(val_up_i, not_o2_only, tau=20.0, sign_val=1)
    steer_pos_i = make_or([sp_1, sp_2], tau=20.0, sign_val=-1, w=4.0)
    not_steer_pos = make_not(steer_pos_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    sn_1 = make_and(not_val_up, not_o2_only, tau=20.0, sign_val=1)
    sn_2 = make_and(val_up_i, not_o1_only, tau=20.0, sign_val=1)
    steer_neg_i = make_or([sn_1, sn_2], tau=20.0, sign_val=-1, w=4.0)
    not_steer_neg = make_not(steer_neg_i, start_high=True, tau=20.0, bt=0.6, sign_val=-1)

    def make_klino_relay(salt_hp, gate_not_i):
        rel = alloc(1)
        set_params(rel, 25.0, -75.0, -45.0, 0.15, -15.0)
        add_chem(salt_hp, rel, 2.0)
        add_chem(gate_not_i, rel, 20.0)
        return rel

    k_l_to_d = make_klino_relay(asel_hp, not_steer_pos)
    k_r_to_v = make_klino_relay(aser_hp, not_steer_pos)
    k_l_to_v = make_klino_relay(asel_hp, not_steer_neg)
    k_r_to_d = make_klino_relay(aser_hp, not_steer_neg)

    for idx in idx_motor_dorsal:
        set_params(idx, 30.0, -55.0, -40.0, 0.12, 15.0)
        add_chem(o1_e, idx, 0.65)
        add_chem(osc[1], idx, 0.65)
        add_chem(k_l_to_d, idx, 2.4)
        add_chem(k_r_to_d, idx, 2.4)
        add_chem(tonic_i, idx, 1.2)
        add_chem(turn_wrong, idx, 3.0)

    for idx in idx_motor_ventral:
        set_params(idx, 30.0, -55.0, -40.0, 0.12, 15.0)
        add_chem(o2_e, idx, 0.65)
        add_chem(osc[0], idx, 0.65)
        add_chem(k_l_to_v, idx, 2.4)
        add_chem(k_r_to_v, idx, 2.4)
        add_chem(tonic_i, idx, 1.2)
        add_chem(turn_wrong_i, idx, 3.0)

    # 9. Enforce bounds, input mask, and Dale signs
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.8)
    bias = np.clip(bias, -15.0, 15.0)
    input_gain = np.where(input_mask, np.clip(input_gain, 0.0, 60.0), 0.0)
    signs = np.where(fixed_signs != 0, fixed_signs, signs).astype(np.int8)

    chem_sources = []
    chem_destinations = []
    chem_weights = []
    for key in sorted(chem_map.keys()):
        chem_sources.append(key[0])
        chem_destinations.append(key[1])
        chem_weights.append(chem_map[key])

    gap_u = []
    gap_v = []
    gap_weights = []
    for key in sorted(gap_map.keys()):
        gap_u.append(key[0])
        gap_v.append(key[1])
        gap_weights.append(gap_map[key])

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
        'chem_sources': np.asarray(chem_sources, dtype=np.int32),
        'chem_destinations': np.asarray(chem_destinations, dtype=np.int32),
        'chem_weights': np.asarray(chem_weights, dtype=np.float64),
        'gap_u': np.asarray(gap_u, dtype=np.int32),
        'gap_v': np.asarray(gap_v, dtype=np.int32),
        'gap_weights': np.asarray(gap_weights, dtype=np.float64),
    }
