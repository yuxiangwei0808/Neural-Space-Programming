def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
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

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -35.0, dtype=np.float64)
    beta = np.full(n, 0.20, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)

    signs = np.where(fixed_signs != 0, fixed_signs, np.int8(1)).astype(np.int8)

    reserved_list = (
        idx_salt + idx_ant_touch + idx_post_touch
        + idx_proprio_dorsal + idx_proprio_ventral
        + idx_cue + idx_cue_b
        + idx_motor_fwd + idx_motor_bwd
        + idx_motor_dorsal + idx_motor_ventral
    )
    reserved = set(reserved_list)

    pool_exc_fixed = []
    pool_inh_fixed = []
    pool_free = []
    for i in range(n):
        if i in reserved:
            continue
        fs = int(fixed_signs[i])
        if fs == 1:
            pool_exc_fixed.append(i)
        elif fs == -1:
            pool_inh_fixed.append(i)
        else:
            pool_free.append(i)

    ptrs = {'ef': 0, 'if': 0, 'fr': 0}

    def set_params(idx, tm, el, th, bt, bs, ig=0.0):
        tau_m[idx] = float(tm)
        e_leak[idx] = float(el)
        theta[idx] = float(th)
        beta[idx] = float(bt)
        bias[idx] = float(bs)
        input_gain[idx] = float(ig)

    def alloc_exc(tm, el, th, bt, bs):
        if ptrs['ef'] < len(pool_exc_fixed):
            idx = pool_exc_fixed[ptrs['ef']]
            ptrs['ef'] = ptrs['ef'] + 1
        else:
            idx = pool_free[ptrs['fr']]
            ptrs['fr'] = ptrs['fr'] + 1
        signs[idx] = np.int8(1)
        set_params(idx, tm, el, th, bt, bs, 0.0)
        return idx

    def alloc_inh(tm, el, th, bt, bs):
        if ptrs['if'] < len(pool_inh_fixed):
            idx = pool_inh_fixed[ptrs['if']]
            ptrs['if'] = ptrs['if'] + 1
        else:
            idx = pool_free[ptrs['fr']]
            ptrs['fr'] = ptrs['fr'] + 1
        signs[idx] = np.int8(-1)
        set_params(idx, tm, el, th, bt, bs, 0.0)
        return idx

    chem_map = {}

    def add_chem(src, dst, weight):
        s_i = int(src)
        d_i = int(dst)
        w_f = float(weight)
        if s_i == d_i or w_f <= 0.0:
            return
        key = (s_i, d_i)
        prev = chem_map.get(key, 0.0)
        chem_map[key] = min(50.0, prev + w_f)

    # 1. Sensory neurons
    asel = idx_salt[0]
    aser = idx_salt[1]
    set_params(asel, 100.0, -65.0, -57.0, 0.22, 0.0, 60.0)
    set_params(aser, 100.0, -65.0, -57.0, 0.22, 0.0, 60.0)
    if int(fixed_signs[asel]) == 0:
        signs[asel] = np.int8(1)
    if int(fixed_signs[aser]) == 0:
        signs[aser] = np.int8(1)

    for idx in idx_ant_touch:
        set_params(idx, 30.0, -65.0, -45.0, 0.50, 0.0, 50.0)
        if int(fixed_signs[idx]) == 0:
            signs[idx] = np.int8(1)
    for idx in idx_post_touch:
        set_params(idx, 30.0, -65.0, -45.0, 0.50, 0.0, 50.0)
        if int(fixed_signs[idx]) == 0:
            signs[idx] = np.int8(1)

    awcl = idx_cue[0]
    awcr = idx_cue[1]
    awal = idx_cue_b[0]
    awar = idx_cue_b[1]
    for idx in [awcl, awcr, awal, awar]:
        set_params(idx, 50.0, -65.0, -40.0, 0.50, 0.0, 50.0)
        if int(fixed_signs[idx]) == 0:
            signs[idx] = np.int8(1)

    # 2. Touch and cue relays
    ant_on = alloc_exc(30.0, -65.0, -35.0, 0.50, 0.0)
    ant_on_i = alloc_inh(30.0, -65.0, -35.0, 0.50, 0.0)
    w_ant = 12.0 / float(max(1, len(idx_ant_touch)))
    for idx in idx_ant_touch:
        add_chem(idx, ant_on, w_ant)
        add_chem(idx, ant_on_i, w_ant)

    post_on = alloc_exc(30.0, -65.0, -35.0, 0.50, 0.0)
    post_on_i = alloc_inh(30.0, -65.0, -35.0, 0.50, 0.0)
    w_post = 12.0 / float(max(1, len(idx_post_touch)))
    for idx in idx_post_touch:
        add_chem(idx, post_on, w_post)
        add_chem(idx, post_on_i, w_post)

    awcl_i = alloc_inh(30.0, -65.0, -35.0, 0.50, 0.0)
    awcr_i = alloc_inh(30.0, -65.0, -35.0, 0.50, 0.0)
    awal_i = alloc_inh(30.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(awcl, awcl_i, 8.0)
    add_chem(awcr, awcr_i, 8.0)
    add_chem(awal, awal_i, 8.0)

    # 3. Bistable memory latches (2-cell mutual excitation, >25 mV noise margin)
    def make_latch():
        l1 = alloc_exc(60.0, -65.0, -35.0, 0.40, 0.0)
        l2 = alloc_exc(60.0, -65.0, -35.0, 0.40, 0.0)
        add_chem(l1, l2, 8.0)
        add_chem(l2, l1, 8.0)
        return l1, l2

    m_high_1, m_high_2 = make_latch()
    add_chem(awcl, m_high_1, 8.0)
    add_chem(awcl, m_high_2, 8.0)
    add_chem(awcr_i, m_high_1, 25.0)
    add_chem(awcr_i, m_high_2, 25.0)

    m_low_1, m_low_2 = make_latch()
    add_chem(awcr, m_low_1, 8.0)
    add_chem(awcr, m_low_2, 8.0)
    add_chem(awcl_i, m_low_1, 25.0)
    add_chem(awcl_i, m_low_2, 25.0)

    m_swap_1, m_swap_2 = make_latch()
    add_chem(awar, m_swap_1, 8.0)
    add_chem(awar, m_swap_2, 8.0)
    add_chem(awal_i, m_swap_1, 25.0)
    add_chem(awal_i, m_swap_2, 25.0)
    m_swap_i = alloc_inh(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(m_swap_1, m_swap_i, 8.0)
    m_keep_i = alloc_inh(25.0, -35.0, -45.0, 0.50, 15.0)
    add_chem(m_swap_i, m_keep_i, 10.0)

    # 4. F5 burst detector (pulse -> off-gap -> second pulse coincidence)
    b_mem = alloc_exc(250.0, -65.0, -55.0, 0.60, 0.0)
    add_chem(ant_on, b_mem, 10.0)
    b_gap = alloc_exc(40.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(b_mem, b_gap, 8.0)
    add_chem(ant_on_i, b_gap, 25.0)
    b_arm = alloc_exc(250.0, -65.0, -55.0, 0.60, 0.0)
    add_chem(b_gap, b_arm, 10.0)
    b_arm_i = alloc_inh(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(b_arm, b_arm_i, 8.0)
    b_arm_not_i = alloc_inh(25.0, -35.0, -45.0, 0.50, 15.0)
    add_chem(b_arm_i, b_arm_not_i, 10.0)
    b_trig = alloc_exc(40.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(ant_on, b_trig, 6.0)
    add_chem(b_arm_not_i, b_trig, 20.0)

    m_burst_1, m_burst_2 = make_latch()
    add_chem(b_trig, m_burst_1, 8.0)
    add_chem(b_trig, m_burst_2, 8.0)
    add_chem(post_on_i, m_burst_1, 25.0)
    add_chem(post_on_i, m_burst_2, 25.0)
    m_burst_i = alloc_inh(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(m_burst_1, m_burst_i, 8.0)

    # 5. Cue-B 2x2 touch routing and escape pulse generators
    sw_ant_keep = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(ant_on, sw_ant_keep, 6.0)
    add_chem(m_swap_i, sw_ant_keep, 20.0)

    sw_post_swap = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(post_on, sw_post_swap, 6.0)
    add_chem(m_keep_i, sw_post_swap, 20.0)

    sw_post_keep = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(post_on, sw_post_keep, 6.0)
    add_chem(m_swap_i, sw_post_keep, 20.0)

    sw_ant_swap = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(ant_on, sw_ant_swap, 6.0)
    add_chem(m_keep_i, sw_ant_swap, 20.0)

    trig_rev = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(sw_ant_keep, trig_rev, 6.0)
    add_chem(sw_post_swap, trig_rev, 6.0)

    trig_acc = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(sw_post_keep, trig_acc, 6.0)
    add_chem(sw_ant_swap, trig_acc, 6.0)

    rev_hold = alloc_exc(250.0, -65.0, -55.0, 0.60, 0.0)
    rev_hold_i = alloc_inh(250.0, -65.0, -55.0, 0.60, 0.0)
    add_chem(trig_rev, rev_hold, 10.0)
    add_chem(trig_rev, rev_hold_i, 10.0)

    acc_hold = alloc_exc(250.0, -65.0, -55.0, 0.60, 0.0)
    add_chem(trig_acc, acc_hold, 10.0)

    # Forward and backward locomotion motors (cruise ~0.34 mm/s, acc ~0.50, rev ~-0.50)
    for idx in idx_motor_fwd:
        set_params(idx, 40.0, -50.0, -43.77, 0.20, 10.0, 0.0)
        add_chem(acc_hold, idx, 6.0)
        add_chem(rev_hold_i, idx, 15.0)
    for idx in idx_motor_bwd:
        set_params(idx, 40.0, -65.0, -35.0, 0.40, 0.0, 0.0)
        add_chem(rev_hold, idx, 8.0)

    # 6. Set-point concentration floor detectors (c > 0.806 via ASER; c < 0.194 via ASEL)
    d80_raw = alloc_inh(160.0, -75.0, -42.90, 0.80, -15.0)
    add_chem(aser, d80_raw, 5.0)
    c_above_80 = alloc_exc(120.0, -35.0, -48.50, 0.80, 15.0)
    add_chem(d80_raw, c_above_80, 2.0)
    hold80_a = alloc_exc(250.0, -65.0, -48.0, 0.60, 0.0)
    hold80_b = alloc_exc(250.0, -65.0, -48.0, 0.60, 0.0)
    hold80_c_i = alloc_inh(250.0, -65.0, -48.0, 0.60, 0.0)
    add_chem(c_above_80, hold80_a, 8.0)
    add_chem(hold80_a, hold80_b, 8.0)
    add_chem(hold80_b, hold80_c_i, 8.0)
    hold80_not_i = alloc_inh(25.0, -35.0, -45.0, 0.50, 15.0)
    add_chem(hold80_c_i, hold80_not_i, 10.0)

    d20_raw = alloc_inh(160.0, -75.0, -42.90, 0.80, -15.0)
    add_chem(asel, d20_raw, 5.0)
    c_below_20 = alloc_exc(120.0, -35.0, -48.50, 0.80, 15.0)
    add_chem(d20_raw, c_below_20, 2.0)
    hold20_a = alloc_exc(250.0, -65.0, -48.0, 0.60, 0.0)
    hold20_b = alloc_exc(250.0, -65.0, -48.0, 0.60, 0.0)
    hold20_c_i = alloc_inh(250.0, -65.0, -48.0, 0.60, 0.0)
    add_chem(c_below_20, hold20_a, 8.0)
    add_chem(hold20_a, hold20_b, 8.0)
    add_chem(hold20_b, hold20_c_i, 8.0)

    # 7. Valence mode logic (no-cue -> peak-seeking; high -> c=0.80; low/burst -> c=0.20)
    eff_low = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(m_low_1, eff_low, 6.0)
    add_chem(m_burst_1, eff_low, 6.0)

    eff_high_sp = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(m_high_1, eff_high_sp, 6.0)
    add_chem(m_burst_i, eff_high_sp, 20.0)

    g_down_low = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(eff_low, g_down_low, 6.0)
    add_chem(hold20_c_i, g_down_low, 20.0)

    g_down_high = alloc_exc(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(eff_high_sp, g_down_high, 6.0)
    add_chem(hold80_not_i, g_down_high, 20.0)

    val_down_i = alloc_inh(25.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(g_down_low, val_down_i, 6.0)
    add_chem(g_down_high, val_down_i, 6.0)

    val_up_i = alloc_inh(25.0, -35.0, -45.0, 0.50, 15.0)
    add_chem(val_down_i, val_up_i, 10.0)

    # 8. 5-neuron inhibitory ring CPG (~0.61 Hz, symmetric zero-DC limit cycle)
    osc0 = alloc_inh(250.0, -45.0, -45.0, 0.50, 10.0)
    osc1 = alloc_inh(250.0, -35.0, -45.0, 0.50, 0.0)
    osc2 = alloc_inh(250.0, -50.0, -45.0, 0.50, 15.0)
    osc3 = alloc_inh(250.0, -35.0, -45.0, 0.50, 0.0)
    osc4 = alloc_inh(250.0, -50.0, -45.0, 0.50, 15.0)
    ring = [osc0, osc1, osc2, osc3, osc4]
    for k in range(5):
        add_chem(ring[k], ring[(k + 1) % 5], 3.0)

    not_d_osc_i = alloc_inh(20.0, -35.0, -45.0, 0.50, 15.0)
    add_chem(osc0, not_d_osc_i, 10.0)
    not_v_osc_i = alloc_inh(20.0, -35.0, -45.0, 0.50, 15.0)
    add_chem(osc1, not_v_osc_i, 10.0)

    d_osc = alloc_exc(20.0, -35.0, -45.0, 0.50, 15.0)
    add_chem(not_d_osc_i, d_osc, 10.0)
    v_osc = alloc_exc(20.0, -35.0, -45.0, 0.50, 15.0)
    add_chem(not_v_osc_i, v_osc, 10.0)

    # 9. Klinotaxis and klinokinesis steering engine
    g_l_up = alloc_exc(25.0, -75.0, -35.0, 0.20, 0.0)
    add_chem(asel, g_l_up, 2.0)
    add_chem(val_down_i, g_l_up, 15.0)

    g_r_down = alloc_exc(25.0, -75.0, -35.0, 0.20, 0.0)
    add_chem(aser, g_r_down, 2.0)
    add_chem(val_up_i, g_r_down, 15.0)

    g_r_up = alloc_exc(25.0, -75.0, -35.0, 0.20, 0.0)
    add_chem(aser, g_r_up, 2.0)
    add_chem(val_down_i, g_r_up, 15.0)

    g_l_down = alloc_exc(25.0, -75.0, -35.0, 0.20, 0.0)
    add_chem(asel, g_l_down, 2.0)
    add_chem(val_up_i, g_l_down, 15.0)

    steer_d_good = alloc_exc(25.0, -75.0, -35.0, 0.18, 0.0)
    add_chem(g_l_up, steer_d_good, 2.0)
    add_chem(g_r_down, steer_d_good, 2.0)
    add_chem(not_d_osc_i, steer_d_good, 15.0)

    steer_v_good = alloc_exc(25.0, -75.0, -35.0, 0.18, 0.0)
    add_chem(g_l_up, steer_v_good, 2.0)
    add_chem(g_r_down, steer_v_good, 2.0)
    add_chem(not_v_osc_i, steer_v_good, 15.0)

    steer_d_bad = alloc_exc(25.0, -75.0, -35.0, 0.18, 0.0)
    add_chem(g_r_up, steer_d_bad, 2.0)
    add_chem(g_l_down, steer_d_bad, 2.0)
    add_chem(not_d_osc_i, steer_d_bad, 15.0)

    steer_v_bad = alloc_exc(25.0, -75.0, -35.0, 0.18, 0.0)
    add_chem(g_r_up, steer_v_bad, 2.0)
    add_chem(g_l_down, steer_v_bad, 2.0)
    add_chem(not_v_osc_i, steer_v_bad, 15.0)

    ev_d_i = alloc_inh(30.0, -65.0, -40.0, 0.15, 0.0)
    add_chem(steer_d_good, ev_d_i, 1.5)
    add_chem(steer_v_bad, ev_d_i, 1.5)

    ev_v_i = alloc_inh(30.0, -65.0, -40.0, 0.15, 0.0)
    add_chem(steer_v_good, ev_v_i, 1.5)
    add_chem(steer_d_bad, ev_v_i, 1.5)

    ww_det = alloc_exc(250.0, -65.0, -30.5, 0.50, 0.0)
    add_chem(g_r_up, ww_det, 1.5)
    add_chem(g_l_down, ww_det, 1.5)

    wrong_way = alloc_exc(250.0, -65.0, -35.0, 0.50, 0.0)
    wrong_way_i = alloc_inh(250.0, -65.0, -35.0, 0.50, 0.0)
    add_chem(ww_det, wrong_way, 2.0)
    add_chem(ww_det, wrong_way_i, 2.0)

    turn_d = alloc_exc(250.0, -65.0, -38.0, 0.20, 0.0)
    add_chem(steer_d_good, turn_d, 2.0)
    add_chem(steer_v_bad, turn_d, 2.0)
    add_chem(wrong_way, turn_d, 3.0)
    add_chem(ev_v_i, turn_d, 2.5)

    turn_v = alloc_exc(250.0, -65.0, -38.0, 0.20, 0.0)
    add_chem(steer_v_good, turn_v, 2.0)
    add_chem(steer_d_bad, turn_v, 2.0)
    add_chem(ev_d_i, turn_v, 2.5)
    add_chem(wrong_way_i, turn_v, 4.0)

    for idx in idx_motor_dorsal:
        set_params(idx, 30.0, -65.0, -30.0, 0.14, 0.0, 0.0)
        add_chem(d_osc, idx, 1.2)
        add_chem(turn_d, idx, 2.0)
    for idx in idx_motor_ventral:
        set_params(idx, 30.0, -65.0, -30.0, 0.14, 0.0, 0.0)
        add_chem(v_osc, idx, 1.2)
        add_chem(turn_v, idx, 2.0)

    # Enforce parameter bounds and input mask strictly
    input_gain = np.where(input_mask, input_gain, 0.0)
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.8)
    input_gain = np.clip(input_gain, 0.0, 60.0)
    bias = np.clip(bias, -15.0, 15.0)

    chem_sources = []
    chem_destinations = []
    chem_weights = []
    for (u, v), w in sorted(chem_map.items()):
        chem_sources.append(u)
        chem_destinations.append(v)
        chem_weights.append(w)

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
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
    }
