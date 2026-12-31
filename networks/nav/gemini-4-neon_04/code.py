def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant = [int(x) for x in context['idx_ant_touch']]
    idx_post = [int(x) for x in context['idx_post_touch']]
    idx_prop_d = [int(x) for x in context['idx_proprio_dorsal']]
    idx_prop_v = [int(x) for x in context['idx_proprio_ventral']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_cue_b = [int(x) for x in context['idx_cue_b']]
    idx_mfwd = [int(x) for x in context['idx_motor_fwd']]
    idx_mbwd = [int(x) for x in context['idx_motor_bwd']]
    idx_mdor = [int(x) for x in context['idx_motor_dorsal']]
    idx_mven = [int(x) for x in context['idx_motor_ventral']]

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -20.0, dtype=np.float64)
    beta = np.full(n, 0.4, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        if fixed_signs[i] != 0:
            signs[i] = fixed_signs[i]

    reserved_list = []
    for grp in (idx_salt, idx_ant, idx_post, idx_prop_d, idx_prop_v, idx_cue, idx_cue_b, idx_mfwd, idx_mbwd, idx_mdor, idx_mven):
        for x in grp:
            reserved_list.append(x)
    for i in range(n):
        if input_mask[i]:
            reserved_list.append(i)
    reserved = set(reserved_list)

    pool_pos = []
    pool_neg = []
    pool_sel = []
    for i in range(n):
        if i not in reserved:
            if fixed_signs[i] > 0:
                pool_pos.append(i)
            elif fixed_signs[i] < 0:
                pool_neg.append(i)
            else:
                pool_sel.append(i)

    ptr_pos = [0]
    ptr_neg = [0]
    ptr_sel = [0]

    def alloc_exc():
        if ptr_pos[0] < len(pool_pos):
            k = pool_pos[ptr_pos[0]]
            ptr_pos[0] = ptr_pos[0] + 1
            signs[k] = 1
            return k
        k = pool_sel[ptr_sel[0]]
        ptr_sel[0] = ptr_sel[0] + 1
        signs[k] = 1
        return k

    def alloc_inh():
        if ptr_neg[0] < len(pool_neg):
            k = pool_neg[ptr_neg[0]]
            ptr_neg[0] = ptr_neg[0] + 1
            signs[k] = -1
            return k
        k = pool_sel[ptr_sel[0]]
        ptr_sel[0] = ptr_sel[0] + 1
        signs[k] = -1
        return k

    def set_cell(idx, tm, el, th, bt, bs, ig=0.0):
        tau_m[idx] = tm
        e_leak[idx] = el
        theta[idx] = th
        beta[idx] = bt
        bias[idx] = bs
        if input_mask[idx]:
            input_gain[idx] = ig

    edges = {}

    def add_edge(src, dst, w):
        if src == dst:
            return
        key = (int(src), int(dst))
        edges[key] = edges.get(key, 0.0) + float(w)

    # Tonic references
    tonic_e = alloc_exc()
    set_cell(tonic_e, 20.0, -35.0, -60.0, 0.5, 15.0)
    tonic_i = alloc_inh()
    set_cell(tonic_i, 20.0, -35.0, -60.0, 0.5, 15.0)

    # Helper builders for digital logic
    def make_or(sign_val, sources, w=6.0, tm=25.0):
        node = alloc_exc() if sign_val > 0 else alloc_inh()
        set_cell(node, tm, -70.0, -40.0, 0.4, 0.0)
        for s in sources:
            add_edge(s, node, w)
        return node

    def make_not(sign_val, inh_src, w=10.0, tm=25.0):
        node = alloc_exc() if sign_val > 0 else alloc_inh()
        set_cell(node, tm, -35.0, -45.0, 0.4, 15.0)
        add_edge(inh_src, node, w)
        return node

    def make_and_not(sign_val, exc_src, inh_src, we=6.0, wi=25.0, tm=25.0):
        node = alloc_exc() if sign_val > 0 else alloc_inh()
        set_cell(node, tm, -70.0, -40.0, 0.4, 0.0)
        add_edge(exc_src, node, we)
        add_edge(inh_src, node, wi)
        return node

    def make_and2(sign_val, src_a, src_b, tm=30.0):
        node = alloc_exc() if sign_val > 0 else alloc_inh()
        set_cell(node, tm, -75.0, -35.5, 0.8, -15.0)
        add_edge(tonic_i, node, 10.0)
        add_edge(src_a, node, 10.0)
        add_edge(src_b, node, 10.0)
        return node

    def make_latch(tm=60.0):
        l1 = alloc_exc()
        l2 = alloc_exc()
        set_cell(l1, tm, -70.0, -40.0, 0.4, -5.0)
        set_cell(l2, tm, -70.0, -40.0, 0.4, -5.0)
        add_edge(l1, l2, 10.0)
        add_edge(l2, l1, 10.0)
        return (l1, l2)

    def ensure_exc_sensor(idx):
        if fixed_signs[idx] == 0:
            signs[idx] = 1
            return idx
        if signs[idx] > 0:
            return idx
        inv = make_not(1, idx, w=10.0, tm=20.0)
        inv_i = alloc_inh()
        set_cell(inv_i, 20.0, -70.0, -40.0, 0.4, 0.0)
        add_edge(inv, inv_i, 6.0)
        return make_not(1, inv_i, w=10.0, tm=20.0)

    # Motor neuron parameters
    for m in idx_mfwd:
        set_cell(m, 30.0, -35.0, -40.0, 0.4, 1.0, 0.0)
    for m in idx_mbwd:
        set_cell(m, 30.0, -70.0, -40.0, 0.4, 0.0, 0.0)
    for m in idx_mdor:
        set_cell(m, 25.0, -65.0, -40.0, 0.2, 0.0, 0.0)
    for m in idx_mven:
        set_cell(m, 25.0, -65.0, -40.0, 0.2, 0.0, 0.0)

    # Cue sensors (AWCL=HIGH, AWCR=LOW; AWAL=KEEP, AWAR=SWAP)
    awcl = idx_cue[0]
    awcr = idx_cue[1]
    awal = idx_cue_b[0]
    awar = idx_cue_b[1]
    for c_idx in (awcl, awcr, awal, awar):
        set_cell(c_idx, 40.0, -70.0, -45.0, 0.4, 0.0, 50.0)
    awcl_e = ensure_exc_sensor(awcl)
    awcr_e = ensure_exc_sensor(awcr)
    awar_e = ensure_exc_sensor(awar)

    # Touch sensors
    ant_exc = []
    for idx in idx_ant:
        set_cell(idx, 20.0, -70.0, -45.0, 0.4, 0.0, 50.0)
        ant_exc.append(ensure_exc_sensor(idx))
    post_exc = []
    for idx in idx_post:
        set_cell(idx, 20.0, -70.0, -45.0, 0.4, 0.0, 50.0)
        post_exc.append(ensure_exc_sensor(idx))

    t_ant = make_or(1, ant_exc, w=4.0, tm=20.0)
    t_ant_i = make_or(-1, ant_exc, w=4.0, tm=20.0)
    t_post = make_or(1, post_exc, w=5.0, tm=20.0)
    t_post_i = make_or(-1, post_exc, w=5.0, tm=20.0)

    # Burst detector for F5 (3 anterior taps of 0.25 s at 0.5 s spacing; rejects single 0.5 s touch)
    b_s1 = alloc_exc()
    set_cell(b_s1, 250.0, -70.0, -55.0, 0.5, 0.0)
    add_edge(t_ant, b_s1, 15.0)

    b_g1 = make_and_not(1, b_s1, t_ant_i, we=6.0, wi=25.0, tm=30.0)

    b_g1h = alloc_exc()
    set_cell(b_g1h, 250.0, -70.0, -50.0, 0.5, 0.0)
    add_edge(b_g1, b_g1h, 4.0)

    b_trig = make_and2(1, t_ant, b_g1h, tm=40.0)

    # Persistent memory latches (Cue A HIGH/LOW, Cue B SWAP, Burst aversion)
    m_high_1, m_high_2 = make_latch(60.0)
    add_edge(awcl_e, m_high_1, 4.0)
    add_edge(awcl_e, m_high_2, 4.0)

    m_low_1, m_low_2 = make_latch(60.0)
    add_edge(awcr_e, m_low_1, 4.0)
    add_edge(awcr_e, m_low_2, 4.0)

    m_swap_1, m_swap_2 = make_latch(60.0)
    add_edge(awar_e, m_swap_1, 4.0)
    add_edge(awar_e, m_swap_2, 4.0)

    m_burst_1, m_burst_2 = make_latch(60.0)
    add_edge(b_trig, m_burst_1, 4.0)
    add_edge(b_trig, m_burst_2, 4.0)
    add_edge(t_post_i, m_burst_1, 25.0)
    add_edge(t_post_i, m_burst_2, 25.0)

    # Mode & swap logic (m_burst triggers pure aversive descent; m_low holds c=0.20 set-point)
    m_swap_i = make_or(-1, [m_swap_1], w=6.0, tm=25.0)
    m_keep_i = make_not(-1, m_swap_i, w=10.0, tm=25.0)

    any_cue_i = make_or(-1, [m_high_1, m_low_1], w=6.0, tm=25.0)
    no_cue_boost = make_not(1, any_cue_i, w=10.0, tm=25.0)

    mode_low_i = make_or(-1, [m_low_1], w=6.0, tm=25.0)
    mode_low_ni = make_not(-1, mode_low_i, w=10.0, tm=25.0)

    burst_or_low_i = make_or(-1, [m_low_1, m_burst_1], w=6.0, tm=25.0)
    mode_high_i = make_and_not(-1, m_high_1, burst_or_low_i, we=6.0, wi=25.0, tm=25.0)
    mode_high_ni = make_not(-1, mode_high_i, w=10.0, tm=25.0)

    # Touch routing crossbar (KEEP vs SWAP) and escape command pulse shapers
    go_rev_1 = make_and_not(1, t_ant, m_swap_i, we=6.0, wi=25.0, tm=20.0)
    go_rev_2 = make_and_not(1, t_post, m_keep_i, we=6.0, wi=25.0, tm=20.0)
    go_acc_1 = make_and_not(1, t_post, m_swap_i, we=6.0, wi=25.0, tm=20.0)
    go_acc_2 = make_and_not(1, t_ant, m_keep_i, we=6.0, wi=25.0, tm=20.0)

    rev_cmd = alloc_exc()
    set_cell(rev_cmd, 250.0, -70.0, -50.0, 0.4, 0.0)
    add_edge(go_rev_1, rev_cmd, 15.0)
    add_edge(go_rev_2, rev_cmd, 15.0)

    rev_cmd_i = alloc_inh()
    set_cell(rev_cmd_i, 250.0, -70.0, -50.0, 0.4, 0.0)
    add_edge(go_rev_1, rev_cmd_i, 15.0)
    add_edge(go_rev_2, rev_cmd_i, 15.0)

    acc_cmd = alloc_exc()
    set_cell(acc_cmd, 250.0, -70.0, -55.0, 0.4, 0.0)
    add_edge(go_acc_1, acc_cmd, 15.0)
    add_edge(go_acc_2, acc_cmd, 15.0)

    # Salt sensors (ASEL, ASER) configured for dual set-point + gradient extraction
    asel = idx_salt[0]
    aser = idx_salt[1]
    salt_gain = 60.0
    salt_el = -65.0
    salt_th = -50.0
    salt_bt = 0.14
    set_cell(asel, 60.0, salt_el, salt_th, salt_bt, 0.0, salt_gain)
    set_cell(aser, 60.0, salt_el, salt_th, salt_bt, 0.0, salt_gain)

    def get_inh_salt(idx):
        if fixed_signs[idx] == 0:
            signs[idx] = -1
            return idx
        if signs[idx] < 0:
            return idx
        rep = alloc_inh()
        set_cell(rep, 20.0, -40.0, -40.0, 0.35, 0.0)
        add_edge(idx, rep, 0.6)
        add_edge(tonic_i, rep, 0.3)
        return rep

    asel_i = get_inh_salt(asel)
    aser_i = get_inh_salt(aser)

    # Closed-form threshold weights at I=0.040, I=0.160 (set-points), and I=0.210 (above static max 0.20 for dC sign)
    s_04 = 1.0 / (1.0 + math.exp(-salt_bt * ((salt_el + salt_gain * 0.040) - salt_th)))
    s_16 = 1.0 / (1.0 + math.exp(-salt_bt * ((salt_el + salt_gain * 0.160) - salt_th)))
    s_21 = 1.0 / (1.0 + math.exp(-salt_bt * ((salt_el + salt_gain * 0.210) - salt_th)))
    w_04 = 1.0 / s_04
    w_16 = 1.0 / s_16
    w_21 = 1.0 / s_21

    def make_det(inh_src, w_th, tm=250.0):
        det = alloc_exc()
        set_cell(det, tm, -35.0, -50.0, 0.8, 15.0)
        add_edge(inh_src, det, w_th)
        return det

    def make_cmp(sign_val, det_src):
        cmp_cell = alloc_exc() if sign_val > 0 else alloc_inh()
        set_cell(cmp_cell, 60.0, -40.0, -40.0, 0.8, 0.0)
        add_edge(det_src, cmp_cell, 6.0)
        add_edge(tonic_i, cmp_cell, 3.0)
        return cmp_cell

    det_r_04 = make_det(aser_i, w_04, 250.0)
    det_l_16 = make_det(asel_i, w_16, 250.0)
    det_l_04 = make_det(asel_i, w_04, 250.0)
    det_r_16 = make_det(aser_i, w_16, 250.0)

    cmp_r_04 = make_cmp(-1, det_r_04)
    cmp_l_16 = make_cmp(1, det_l_16)
    cmp_l_04 = make_cmp(1, det_l_04)
    cmp_r_16 = make_cmp(-1, det_r_16)

    # Set-point hysteresis latches (ON = climb UP gradient, OFF = descend DOWN gradient)
    v_high_1, v_high_2 = make_latch(60.0)
    add_edge(cmp_l_16, v_high_1, 4.0)
    add_edge(cmp_l_16, v_high_2, 4.0)
    add_edge(cmp_r_04, v_high_1, 25.0)
    add_edge(cmp_r_04, v_high_2, 25.0)

    v_low_1, v_low_2 = make_latch(60.0)
    add_edge(cmp_l_04, v_low_1, 4.0)
    add_edge(cmp_l_04, v_low_2, 4.0)
    add_edge(cmp_r_16, v_low_1, 25.0)
    add_edge(cmp_r_16, v_low_2, 25.0)

    # Valence multiplexer: PEAK -> +1, HIGH -> V_HIGH, LOW -> V_LOW, BURST -> -1 (pure descent)
    val_h_on = make_and_not(1, v_high_1, mode_high_ni, we=6.0, wi=25.0, tm=25.0)
    val_l_on = make_and_not(1, v_low_1, mode_low_ni, we=6.0, wi=25.0, tm=25.0)
    val_pos_i = make_or(-1, [no_cue_boost, val_h_on, val_l_on], w=6.0, tm=25.0)
    val_neg_i = make_not(-1, val_pos_i, w=10.0, tm=25.0)

    # Difference and high-pass AC lateral gradient
    l_inv_i = alloc_inh()
    set_cell(l_inv_i, 20.0, -35.0, -46.0, 0.15, 15.0)
    add_edge(asel_i, l_inv_i, 2.0)

    r_inv_e = alloc_exc()
    set_cell(r_inv_e, 20.0, -35.0, -46.0, 0.15, 15.0)
    add_edge(aser_i, r_inv_e, 2.0)

    diff_fast = alloc_exc()
    set_cell(diff_fast, 35.0, -40.0, -40.0, 0.25, 0.0)
    add_edge(r_inv_e, diff_fast, 3.0)
    add_edge(l_inv_i, diff_fast, 3.0)

    # Matched-gain fast vs slow branches for exact zero-DC-offset high-pass
    d_fast_e = alloc_exc()
    set_cell(d_fast_e, 20.0, -40.0, -40.0, 0.35, 0.0)
    add_edge(diff_fast, d_fast_e, 0.6)
    add_edge(tonic_i, d_fast_e, 0.3)

    d_fast_i = alloc_inh()
    set_cell(d_fast_i, 20.0, -40.0, -40.0, 0.35, 0.0)
    add_edge(diff_fast, d_fast_i, 0.6)
    add_edge(tonic_i, d_fast_i, 0.3)

    d_slow_e = alloc_exc()
    set_cell(d_slow_e, 250.0, -40.0, -40.0, 0.35, 0.0)
    add_edge(diff_fast, d_slow_e, 0.6)
    add_edge(tonic_i, d_slow_e, 0.3)

    d_slow_i = alloc_inh()
    set_cell(d_slow_i, 250.0, -40.0, -40.0, 0.35, 0.0)
    add_edge(diff_fast, d_slow_i, 0.6)
    add_edge(tonic_i, d_slow_i, 0.3)

    ac_up = alloc_exc()
    set_cell(ac_up, 25.0, -40.0, -36.5, 0.8, 0.0)
    add_edge(d_fast_e, ac_up, 15.0)
    add_edge(d_slow_i, ac_up, 15.0)

    ac_dn = alloc_exc()
    set_cell(ac_dn, 25.0, -40.0, -36.5, 0.8, 0.0)
    add_edge(d_slow_e, ac_dn, 15.0)
    add_edge(d_fast_i, ac_dn, 15.0)

    # Pure derivative-sign detectors (I > 0.210 strictly exceeds static 0.20*c at all c in [0, 1])
    det_l_21 = make_det(asel_i, w_21, 40.0)
    cmp_l_21_i = make_cmp(-1, det_l_21)
    dc_up = make_not(1, cmp_l_21_i, w=10.0, tm=25.0)

    det_r_21 = make_det(aser_i, w_21, 40.0)
    cmp_r_21_i = make_cmp(-1, det_r_21)
    dc_dn = make_not(1, cmp_r_21_i, w=10.0, tm=25.0)

    # Valence-switched good/bad AC and bad DC signals
    good_ac_1 = make_and_not(1, ac_up, val_neg_i, we=6.0, wi=25.0, tm=20.0)
    good_ac_2 = make_and_not(1, ac_dn, val_pos_i, we=6.0, wi=25.0, tm=20.0)
    good_ac = make_or(1, [good_ac_1, good_ac_2], w=6.0, tm=20.0)

    bad_ac_1 = make_and_not(1, ac_dn, val_neg_i, we=6.0, wi=25.0, tm=20.0)
    bad_ac_2 = make_and_not(1, ac_up, val_pos_i, we=6.0, wi=25.0, tm=20.0)
    bad_ac = make_or(1, [bad_ac_1, bad_ac_2], w=6.0, tm=20.0)

    bad_dc_1 = make_and_not(1, dc_dn, val_neg_i, we=6.0, wi=25.0, tm=25.0)
    bad_dc_2 = make_and_not(1, dc_up, val_pos_i, we=6.0, wi=25.0, tm=25.0)
    bad_dc = make_or(1, [bad_dc_1, bad_dc_2], w=6.0, tm=25.0)

    # Symmetric 2-phase half-center head CPG (T_half ~ 0.55 s, T ~ 1.10 s)
    cpg_d = alloc_exc()
    cpg_v = alloc_exc()
    set_cell(cpg_d, 30.0, -35.0, -42.0, 0.5, 5.0)
    set_cell(cpg_v, 30.0, -45.0, -42.0, 0.5, 15.0)

    cpg_d_i = make_or(-1, [cpg_d], w=6.0, tm=20.0)
    cpg_v_i = make_or(-1, [cpg_v], w=6.0, tm=20.0)
    add_edge(cpg_v_i, cpg_d, 10.0)
    add_edge(cpg_d_i, cpg_v, 10.0)

    adap_d1 = alloc_exc()
    adap_d2 = alloc_exc()
    adap_d_i = alloc_inh()
    for cell in (adap_d1, adap_d2, adap_d_i):
        set_cell(cell, 250.0, -70.0, -30.0, 0.6, 0.0)
    add_edge(cpg_d, adap_d1, 2.0)
    add_edge(adap_d1, adap_d2, 2.0)
    add_edge(adap_d2, adap_d_i, 2.0)
    add_edge(adap_d_i, cpg_d, 10.0)

    adap_v1 = alloc_exc()
    adap_v2 = alloc_exc()
    adap_v_i = alloc_inh()
    for cell in (adap_v1, adap_v2, adap_v_i):
        set_cell(cell, 250.0, -70.0, -30.0, 0.6, 0.0)
    add_edge(cpg_v, adap_v1, 2.0)
    add_edge(adap_v1, adap_v2, 2.0)
    add_edge(adap_v2, adap_v_i, 2.0)
    add_edge(adap_v_i, cpg_v, 10.0)

    # Phase-gated klinotaxis + sustained wrong-way klinokinesis U-turn
    boost_d = make_and2(1, cpg_d, good_ac, tm=25.0)
    supp_d = make_and2(-1, cpg_d, bad_ac, tm=25.0)
    boost_v = make_and2(1, cpg_v, good_ac, tm=25.0)
    supp_v = make_and2(-1, cpg_v, bad_ac, tm=25.0)

    bad_in_d = make_and2(1, bad_dc, adap_d1, tm=25.0)
    bad_in_v = make_and2(1, bad_dc, adap_v1, tm=25.0)

    bad_d_hold = alloc_exc()
    set_cell(bad_d_hold, 250.0, -70.0, -58.0, 0.4, 0.0)
    add_edge(bad_in_d, bad_d_hold, 15.0)

    bad_v_hold = alloc_exc()
    set_cell(bad_v_hold, 250.0, -70.0, -58.0, 0.4, 0.0)
    add_edge(bad_in_v, bad_v_hold, 15.0)

    ww_trig = make_and2(1, bad_d_hold, bad_v_hold, tm=25.0)

    ww_hold = alloc_exc()
    set_cell(ww_hold, 250.0, -70.0, -54.0, 0.4, 0.0)
    add_edge(ww_trig, ww_hold, 15.0)

    ww_hold_i = alloc_inh()
    set_cell(ww_hold_i, 250.0, -70.0, -54.0, 0.4, 0.0)
    add_edge(ww_trig, ww_hold_i, 15.0)

    # Connect motor outputs
    for m in idx_mfwd:
        add_edge(tonic_e, m, 2.0)
        add_edge(tonic_i, m, 2.0)
        add_edge(no_cue_boost, m, 0.7)
        add_edge(m_burst_1, m, 0.7)
        add_edge(acc_cmd, m, 6.0)
        add_edge(rev_cmd_i, m, 15.0)

    for m in idx_mbwd:
        add_edge(rev_cmd, m, 8.0)

    for m in idx_mdor:
        add_edge(cpg_d, m, 0.65)
        add_edge(boost_d, m, 1.20)
        add_edge(supp_d, m, 0.90)
        add_edge(ww_hold, m, 6.0)

    for m in idx_mven:
        add_edge(cpg_v, m, 0.65)
        add_edge(boost_v, m, 1.20)
        add_edge(supp_v, m, 0.90)
        add_edge(ww_hold_i, m, 10.0)

    # Enforce exact contract bounds and masks
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.8)
    input_gain = np.clip(input_gain, 0.0, 60.0)
    bias = np.clip(bias, -15.0, 15.0)
    for i in range(n):
        if not input_mask[i]:
            input_gain[i] = 0.0
        if fixed_signs[i] != 0:
            signs[i] = fixed_signs[i]

    edge_keys = sorted(edges.keys())
    chem_src = []
    chem_dst = []
    chem_w = []
    for key in edge_keys:
        w = float(edges[key])
        if w > 0.0 and key[0] != key[1]:
            chem_src.append(key[0])
            chem_dst.append(key[1])
            chem_w.append(min(50.0, w))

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
        'chem_sources': np.asarray(chem_src, dtype=np.int32),
        'chem_destinations': np.asarray(chem_dst, dtype=np.int32),
        'chem_weights': np.asarray(chem_w, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
    }
