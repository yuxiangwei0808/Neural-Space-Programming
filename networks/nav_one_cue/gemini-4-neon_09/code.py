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
    idx_inter = [int(x) for x in context['idx_interneurons']]

    tau_m = np.full(n, 60.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -20.0, dtype=np.float64)
    beta = np.full(n, 0.10, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, 1).astype(np.int8)

    fixed_pos_inter = [i for i in idx_inter if int(fixed_signs[i]) == 1]
    fixed_neg_inter = [i for i in idx_inter if int(fixed_signs[i]) == -1]
    flex_inter = [i for i in idx_inter if int(fixed_signs[i]) == 0]

    exc_pool = fixed_pos_inter + flex_inter
    inh_pool = fixed_neg_inter + [flex_inter[len(flex_inter) - 1 - k] for k in range(len(flex_inter))]
    used_inter = []
    ptrs = [0, 0]

    def alloc_exc(count):
        out = []
        for k in range(len(exc_pool)):
            if len(out) >= count:
                break
            idx = exc_pool[ptrs[0]]
            ptrs[0] = ptrs[0] + 1
            if idx not in used_inter:
                used_inter.append(idx)
                signs[idx] = 1
                out.append(idx)
        return out

    def alloc_inh(count):
        out = []
        for k in range(len(inh_pool)):
            if len(out) >= count:
                break
            idx = inh_pool[ptrs[1]]
            ptrs[1] = ptrs[1] + 1
            if idx not in used_inter:
                used_inter.append(idx)
                signs[idx] = -1
                out.append(idx)
        return out

    def set_cell(idx, tm, el, th, bt, bs=0.0, ig=0.0):
        tau_m[idx] = tm
        e_leak[idx] = el
        theta[idx] = th
        beta[idx] = bt
        bias[idx] = bs
        input_gain[idx] = ig

    edge_map = {}

    def add_edge(src, dst, w):
        s = int(src)
        d = int(dst)
        if s != d and w > 0.0:
            key = (s, d)
            edge_map[key] = edge_map.get(key, 0.0) + float(w)

    # Sensory neurons: linear wide-range ASEL/ASER for exact noise-cancelling differential amplification
    asel = idx_salt[0]
    aser = idx_salt[1]
    set_cell(asel, 110.0, -65.0, -42.0, 0.060, 0.0, 60.0)
    set_cell(aser, 110.0, -65.0, -42.0, 0.060, 0.0, 60.0)

    for c in idx_ant:
        set_cell(c, 30.0, -65.0, -40.0, 0.40, 0.0, 60.0)
    for c in idx_post:
        set_cell(c, 30.0, -65.0, -40.0, 0.40, 0.0, 60.0)

    awcl = idx_cue[0]
    awcr = idx_cue[1]
    set_cell(awcl, 40.0, -65.0, -40.0, 0.40, 0.0, 50.0)
    set_cell(awcr, 40.0, -65.0, -40.0, 0.40, 0.0, 50.0)

    # Motor neurons: baseline vel=0.366 no-cue, 0.384 with cue (high posterior acceleration headroom)
    for c in idx_fwd:
        set_cell(c, 60.0, -46.0, -43.8, 0.25, 6.2, 0.0)
    for c in idx_bwd:
        set_cell(c, 60.0, -65.0, -40.0, 0.25, 0.0, 0.0)
    for c in idx_dorsal:
        set_cell(c, 40.0, -50.0, -48.5, 0.25, 0.0, 0.0)
    for c in idx_ventral:
        set_cell(c, 40.0, -50.0, -48.5, 0.25, 0.0, 0.0)

    # Backbone 1: 5-stage inhibitory CPG oscillator
    osc = alloc_inh(5)
    osc_el = [-35.0, -38.0, -40.0, -37.0, -36.0]
    osc_bs = [10.0, 13.0, 15.0, 12.0, 11.0]
    for k in range(5):
        set_cell(osc[k], 250.0, osc_el[k], -47.0, 0.25, osc_bs[k], 0.0)
        add_edge(osc[k], osc[(k + 1) % 5], 1.8)
    for c in idx_ventral:
        add_edge(osc[0], c, 4.5)
    for c in idx_dorsal:
        add_edge(osc[1], c, 4.5)

    # Backbone 2: Matched excitatory/inhibitory salt relays + exact midpoint differential amplifier + 2-stage tonic comparators
    salt_rel_e = alloc_exc(2)
    asel_e, aser_e = salt_rel_e[0], salt_rel_e[1]
    salt_rel_i = alloc_inh(2)
    asel_i, aser_i = salt_rel_i[0], salt_rel_i[1]
    for c in [asel_e, asel_i]:
        set_cell(c, 80.0, -70.0, -42.0, 0.08, 0.0, 0.0)
        add_edge(asel, c, 2.2)
    for c in [aser_e, aser_i]:
        set_cell(c, 80.0, -70.0, -42.0, 0.08, 0.0, 0.0)
        add_edge(aser, c, 2.2)

    salt_exc = alloc_exc(2)
    salt_inh = alloc_inh(2)
    l_exc, r_exc = salt_exc[0], salt_exc[1]
    l_inh, r_inh = salt_inh[0], salt_inh[1]
    for c in [l_exc, l_inh]:
        set_cell(c, 250.0, -40.0, -38.2, 0.60, 0.0, 0.0)
        add_edge(asel_e, c, 2.5)
        add_edge(aser_i, c, 2.5)
    for c in [r_exc, r_inh]:
        set_cell(c, 250.0, -40.0, -38.2, 0.60, 0.0, 0.0)
        add_edge(aser_e, c, 2.5)
        add_edge(asel_i, c, 2.5)

    # 2-stage sharp tonic comparators: high set=0.800 / rst=0.755; low set=0.175 / rst=0.215
    tonic_s1 = alloc_exc(4)
    r_low_1, l_low_1, l_high_1, r_high_1 = tonic_s1[0], tonic_s1[1], tonic_s1[2], tonic_s1[3]
    tonic_inh = alloc_inh(4)
    r_low_inh, l_low_inh, l_high_inh, r_high_inh = tonic_inh[0], tonic_inh[1], tonic_inh[2], tonic_inh[3]
    for c in tonic_s1:
        set_cell(c, 200.0, -75.0, -45.0, 0.80, -15.0, 0.0)
    for c in tonic_inh:
        set_cell(c, 100.0, -75.0, -45.0, 0.80, -15.0, 0.0)
    add_edge(aser, r_low_1, 4.442)
    add_edge(asel, l_low_1, 4.504)
    add_edge(asel, l_high_1, 3.308)
    add_edge(aser, r_high_1, 3.259)
    add_edge(r_low_1, r_low_inh, 2.0)
    add_edge(l_low_1, l_low_inh, 2.0)
    add_edge(l_high_1, l_high_inh, 2.0)
    add_edge(r_high_1, r_high_inh, 2.0)

    # Backbone 3: Anterior-touch fast inverter for burst gap detection
    alm_inh = alloc_inh(1)[0]
    set_cell(alm_inh, 20.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    for c in idx_ant:
        add_edge(c, alm_inh, 1.5)

    # Backbone 4: Mode logic, UNDER_LOW hysteresis (low cue only), and OVER_HIGH reset/slowdown helpers
    low_act_exc = alloc_exc(1)[0]
    low_act_inh = alloc_inh(1)[0]
    set_cell(low_act_exc, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(low_act_inh, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)

    ul_exc = alloc_exc(3)
    ul_set, ul1, ul2 = ul_exc[0], ul_exc[1], ul_exc[2]
    ul_inh_pair = alloc_inh(2)
    ul_inh, ul_rst = ul_inh_pair[0], ul_inh_pair[1]
    set_cell(ul_set, 100.0, -65.0, -32.0, 0.80, 0.0, 0.0)
    set_cell(ul1, 45.0, -65.0, -38.0, 0.60, 0.0, 0.0)
    set_cell(ul2, 45.0, -65.0, -38.0, 0.60, 0.0, 0.0)
    set_cell(ul_inh, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(ul_rst, 60.0, -65.0, -32.0, 0.80, 0.0, 0.0)
    add_edge(l_low_inh, ul_set, 4.0)
    add_edge(ul_set, ul1, 2.0)
    add_edge(ul1, ul2, 2.8)
    add_edge(ul2, ul1, 2.8)
    add_edge(ul2, ul_inh, 3.0)
    add_edge(r_high_inh, ul_rst, 2.0)
    add_edge(ul_rst, ul1, 6.0)
    add_edge(ul_rst, ul2, 6.0)
    for c in [l_exc, l_inh]:
        add_edge(ul2, c, 0.255)
    for c in [r_exc, r_inh]:
        add_edge(ul_inh, c, 0.255)

    oh_helpers = alloc_inh(2)
    oh_rst, oh_slow_inh = oh_helpers[0], oh_helpers[1]
    set_cell(oh_rst, 60.0, -65.0, -32.0, 0.80, 0.0, 0.0)
    set_cell(oh_slow_inh, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    add_edge(l_high_inh, oh_rst, 2.0)
    for c in idx_fwd:
        add_edge(oh_slow_inh, c, 0.10)
    for c in [l_exc, l_inh]:
        add_edge(oh_slow_inh, c, 0.255)

    mode_exc = alloc_exc(2)
    low_desc, high_desc = mode_exc[0], mode_exc[1]
    mode_inh = alloc_inh(2)
    desc_mode_inh, climb_mode_inh = mode_inh[0], mode_inh[1]
    set_cell(low_desc, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(high_desc, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(desc_mode_inh, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(climb_mode_inh, 30.0, -40.0, -42.0, 0.50, 15.0, 0.0)
    add_edge(low_act_exc, low_desc, 3.0)
    add_edge(ul_inh, low_desc, 6.0)
    add_edge(low_act_inh, high_desc, 6.0)
    add_edge(low_desc, desc_mode_inh, 3.0)
    add_edge(high_desc, desc_mode_inh, 3.0)
    add_edge(desc_mode_inh, climb_mode_inh, 4.0)

    # Backbone 5: Down-gradient steering gates (DD, DV weathervane + 2-stage DP pirouette with zero leakage)
    desc_steer = alloc_exc(4)
    dd, dv, dp0, dp1 = desc_steer[0], desc_steer[1], desc_steer[2], desc_steer[3]
    set_cell(dd, 35.0, -62.0, -36.0, 0.40, 0.0, 0.0)
    set_cell(dv, 35.0, -62.0, -36.0, 0.40, 0.0, 0.0)
    set_cell(dp0, 250.0, -65.0, -34.0, 0.60, 0.0, 0.0)
    set_cell(dp1, 25.0, -65.0, -38.0, 0.50, 0.0, 0.0)
    add_edge(r_exc, dd, 2.5)
    add_edge(l_inh, dd, 1.5)
    add_edge(osc[1], dd, 3.0)
    add_edge(climb_mode_inh, dd, 5.0)
    add_edge(r_exc, dv, 2.5)
    add_edge(l_inh, dv, 1.5)
    add_edge(osc[0], dv, 3.0)
    add_edge(climb_mode_inh, dv, 5.0)
    add_edge(l_exc, dp0, 2.5)
    add_edge(r_inh, dp0, 2.0)
    add_edge(climb_mode_inh, dp0, 5.0)
    add_edge(dp0, dp1, 2.5)
    for c in idx_dorsal:
        add_edge(dd, c, 2.5)
        add_edge(dp1, c, 5.5)
    for c in idx_ventral:
        add_edge(dv, c, 2.5)

    # Backbone 6: Sustained posterior-acceleration tail and anterior-reversal motor/recovery tail
    pa_tail = alloc_exc(10)
    for k in range(10):
        set_cell(pa_tail[k], 250.0, -75.0, -63.0, 0.80, 0.0, 0.0)
    for k in range(9):
        add_edge(pa_tail[k], pa_tail[k + 1], 20.0)
    for c in idx_fwd:
        add_edge(pa_tail[3], c, 8.0)
        add_edge(pa_tail[6], c, 8.0)
        add_edge(pa_tail[9], c, 8.0)

    ar_bwd_drv = alloc_exc(1)[0]
    ar_inh_pair = alloc_inh(2)
    ar_inh, ar_slow_inh = ar_inh_pair[0], ar_inh_pair[1]
    ar_slow_tail = alloc_exc(9)
    set_cell(ar_bwd_drv, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(ar_inh, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(ar_slow_inh, 30.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    for k in range(9):
        set_cell(ar_slow_tail[k], 250.0, -75.0, -63.0, 0.80, 0.0, 0.0)
    for k in range(8):
        add_edge(ar_slow_tail[k], ar_slow_tail[k + 1], 20.0)
    add_edge(ar_slow_tail[2], ar_slow_inh, 3.0)
    add_edge(ar_slow_tail[5], ar_slow_inh, 3.0)
    add_edge(ar_slow_tail[8], ar_slow_inh, 3.0)
    for c in idx_bwd:
        add_edge(ar_bwd_drv, c, 0.62)
    for c in idx_fwd:
        add_edge(ar_inh, c, 5.0)
        add_edge(ar_slow_inh, c, 0.10)

    # GROUP 8 (F2): HIGH-cue working memory ring (AWCL -> 9-cell ring + tonic cruise boost)
    g8_hm = alloc_exc(9)
    for k in range(9):
        set_cell(g8_hm[k], 50.0, -65.0, -40.0, 0.50, 0.0, 0.0)
        add_edge(g8_hm[k], g8_hm[(k + 1) % 9], 2.8)
    add_edge(awcl, g8_hm[0], 4.0)
    add_edge(g8_hm[8], oh_rst, 2.5)
    for c in idx_fwd:
        add_edge(g8_hm[8], c, 0.020)

    # GROUP 2 (F3): LOW-cue working memory ring (AWCR -> 9-cell ring + low set-point gating)
    g2_lm = alloc_exc(9)
    for k in range(9):
        set_cell(g2_lm[k], 50.0, -65.0, -40.0, 0.50, 0.0, 0.0)
        add_edge(g2_lm[k], g2_lm[(k + 1) % 9], 2.8)
    add_edge(awcr, g2_lm[0], 4.0)
    add_edge(g2_lm[8], low_act_exc, 3.0)
    add_edge(g2_lm[8], low_act_inh, 3.0)
    add_edge(g2_lm[8], ul_set, 4.0)
    add_edge(g2_lm[8], ul_rst, 2.5)
    for c in idx_fwd:
        add_edge(g2_lm[8], c, 0.020)

    # GROUP 1 (F2): High set-point hysteresis (oh_set + 8-cell oh_ring; drives descent + band slowdown + tonic offset comp)
    g1_cells = alloc_exc(9)
    oh_set = g1_cells[0]
    oh_ring = g1_cells[1:]
    set_cell(oh_set, 100.0, -65.0, -32.0, 0.80, 0.0, 0.0)
    add_edge(g8_hm[8], oh_set, 4.0)
    add_edge(r_low_inh, oh_set, 4.0)
    add_edge(low_act_inh, oh_set, 6.0)
    for k in range(8):
        set_cell(oh_ring[k], 45.0, -65.0, -38.0, 0.60, 0.0, 0.0)
        add_edge(oh_ring[k], oh_ring[(k + 1) % 8], 2.8)
        add_edge(oh_rst, oh_ring[k], 6.0)
        add_edge(low_act_inh, oh_ring[k], 6.0)
    add_edge(oh_set, oh_ring[0], 2.0)
    add_edge(oh_ring[7], high_desc, 3.0)
    add_edge(oh_ring[7], oh_slow_inh, 3.0)
    for c in [r_exc, r_inh]:
        add_edge(oh_ring[7], c, 0.255)

    # GROUP 3 (F4): Posterior-touch sustained acceleration chain (9 slow stages -> idx_fwd + pa_tail)
    g3_pa = alloc_exc(9)
    for k in range(9):
        set_cell(g3_pa[k], 250.0, -75.0, -63.0, 0.80, 0.0, 0.0)
    for c in idx_post:
        add_edge(c, g3_pa[0], 10.0)
    for k in range(8):
        add_edge(g3_pa[k], g3_pa[k + 1], 20.0)
    add_edge(g3_pa[8], pa_tail[0], 20.0)
    for c in idx_fwd:
        add_edge(g3_pa[8], c, 8.0)

    # GROUP 4 (F5): 3-tap burst gap-coincidence detector and aversion ring (+ escape forward arousal)
    g4_all = alloc_exc(9)
    b_mem, b_gap, b_hold, b_trig = g4_all[0], g4_all[1], g4_all[2], g4_all[3]
    ba_ring = g4_all[4:]
    set_cell(b_mem, 250.0, -65.0, -55.0, 0.40, 0.0, 0.0)
    set_cell(b_gap, 150.0, -65.0, -38.0, 0.50, 0.0, 0.0)
    set_cell(b_hold, 250.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(b_trig, 40.0, -75.0, -33.5, 0.70, -15.0, 0.0)
    for c in idx_ant:
        add_edge(c, b_mem, 1.5)
        add_edge(c, b_trig, 0.4)
    add_edge(b_mem, b_gap, 2.0)
    add_edge(alm_inh, b_gap, 5.0)
    add_edge(b_gap, b_hold, 2.5)
    add_edge(b_hold, b_trig, 1.2)
    for k in range(5):
        set_cell(ba_ring[k], 45.0, -65.0, -40.0, 0.50, 0.0, 0.0)
        add_edge(ba_ring[k], ba_ring[(k + 1) % 5], 2.8)
    add_edge(b_trig, ba_ring[0], 3.5)
    add_edge(ba_ring[4], low_act_exc, 3.0)
    add_edge(ba_ring[4], low_act_inh, 3.0)
    for c in idx_fwd:
        add_edge(ba_ring[4], c, 0.35)

    # GROUP 5 (F5): Posterior-touch burst-aversion reset chain
    g5_exc = alloc_exc(8)
    pr_inh = alloc_inh(1)[0]
    for k in range(8):
        set_cell(g5_exc[k], 25.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    set_cell(pr_inh, 60.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    for c in idx_post:
        add_edge(c, g5_exc[0], 2.0)
    for k in range(7):
        add_edge(g5_exc[k], g5_exc[k + 1], 3.0)
    add_edge(g5_exc[7], pr_inh, 3.0)
    for k in range(5):
        add_edge(pr_inh, ba_ring[k], 6.0)
    g5_cells = g5_exc + [pr_inh]

    # GROUP 6 (F6): Anterior-touch serial reversal chain (5 fast + 4 slow stages -> moderate reversal + clean recovery)
    g6_cells = alloc_exc(9)
    for k in range(5):
        set_cell(g6_cells[k], 25.0, -65.0, -40.0, 0.50, 0.0, 0.0)
    for k in range(5, 9):
        set_cell(g6_cells[k], 250.0, -75.0, -63.0, 0.80, 0.0, 0.0)
    for c in idx_ant:
        add_edge(c, g6_cells[0], 1.5)
    for k in range(4):
        add_edge(g6_cells[k], g6_cells[k + 1], 3.0)
    for k in range(4, 8):
        add_edge(g6_cells[k], g6_cells[k + 1], 20.0)
    add_edge(g6_cells[8], ar_bwd_drv, 3.0)
    add_edge(g6_cells[8], ar_inh, 3.0)
    add_edge(g6_cells[8], ar_slow_inh, 3.0)
    add_edge(g6_cells[8], ar_slow_tail[0], 20.0)

    # GROUP 7 (F1): Up-gradient steering chains (CD, CV weathervane + 3-stage CP pirouette)
    g7_all = alloc_exc(9)
    cd = g7_all[0:3]
    cv = g7_all[3:6]
    cp = g7_all[6:9]
    set_cell(cd[0], 35.0, -62.0, -36.0, 0.40, 0.0, 0.0)
    set_cell(cv[0], 35.0, -62.0, -36.0, 0.40, 0.0, 0.0)
    set_cell(cp[0], 250.0, -65.0, -34.0, 0.60, 0.0, 0.0)
    for c in [cd[1], cd[2], cv[1], cv[2], cp[1], cp[2]]:
        set_cell(c, 25.0, -65.0, -38.0, 0.50, 0.0, 0.0)
    add_edge(l_exc, cd[0], 2.5)
    add_edge(r_inh, cd[0], 1.5)
    add_edge(osc[1], cd[0], 3.0)
    add_edge(desc_mode_inh, cd[0], 5.0)
    add_edge(cd[0], cd[1], 2.5)
    add_edge(cd[1], cd[2], 2.5)
    add_edge(l_exc, cv[0], 2.5)
    add_edge(r_inh, cv[0], 1.5)
    add_edge(osc[0], cv[0], 3.0)
    add_edge(desc_mode_inh, cv[0], 5.0)
    add_edge(cv[0], cv[1], 2.5)
    add_edge(cv[1], cv[2], 2.5)
    add_edge(r_exc, cp[0], 2.5)
    add_edge(l_inh, cp[0], 2.0)
    add_edge(desc_mode_inh, cp[0], 5.0)
    add_edge(cp[0], cp[1], 2.5)
    add_edge(cp[1], cp[2], 2.5)
    for c in idx_dorsal:
        add_edge(cd[2], c, 2.5)
        add_edge(cp[2], c, 5.5)
    for c in idx_ventral:
        add_edge(cv[2], c, 2.5)

    input_gain = input_gain * input_mask
    edge_items = sorted(edge_map.items())
    chem_sources = np.array([item[0][0] for item in edge_items], dtype=np.int32)
    chem_destinations = np.array([item[0][1] for item in edge_items], dtype=np.int32)
    chem_weights = np.clip(np.array([item[1] for item in edge_items], dtype=np.float64), 0.01, 50.0)

    groups = [
        {'family': 'F2', 'cells': [int(x) for x in g1_cells]},
        {'family': 'F3', 'cells': [int(x) for x in g2_lm]},
        {'family': 'F4', 'cells': [int(x) for x in g3_pa]},
        {'family': 'F5', 'cells': [int(x) for x in g4_all]},
        {'family': 'F5', 'cells': [int(x) for x in g5_cells]},
        {'family': 'F6', 'cells': [int(x) for x in g6_cells]},
        {'family': 'F1', 'cells': [int(x) for x in g7_all]},
        {'family': 'F2', 'cells': [int(x) for x in g8_hm]},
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
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups,
    }
