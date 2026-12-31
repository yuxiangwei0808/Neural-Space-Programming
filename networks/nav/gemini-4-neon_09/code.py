def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = fixed_signs.copy()
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(u) for u in context['idx_salt']]
    idx_ant = [int(u) for u in context['idx_ant_touch']]
    idx_post = [int(u) for u in context['idx_post_touch']]
    idx_cue = [int(u) for u in context['idx_cue']]
    idx_cue_b = [int(u) for u in context['idx_cue_b']]
    idx_fwd = [int(u) for u in context['idx_motor_fwd']]
    idx_bwd = [int(u) for u in context['idx_motor_bwd']]
    idx_dor = [int(u) for u in context['idx_motor_dorsal']]
    idx_ven = [int(u) for u in context['idx_motor_ventral']]

    asel = idx_salt[0]
    aser = idx_salt[1]
    awcl = idx_cue[0]
    awcr = idx_cue[1]
    awar = idx_cue_b[1]

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -20.0, dtype=np.float64)
    beta = np.full(n, 0.50, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)

    def set_p(idxs, tm, el, bs, th, bt):
        for u in idxs:
            tau_m[u] = tm
            e_leak[u] = el
            bias[u] = bs
            theta[u] = th
            beta[u] = bt

    for u in idx_salt + idx_ant + idx_post + idx_cue + idx_cue_b:
        if fixed_signs[u] == 0:
            signs[u] = 1

    # Wide-dynamic-range salt sensors: unsaturated across both c in [0,1] and dC bursts
    set_p(idx_salt, 40.0, -70.0, 0.0, -52.0, 0.18)
    for u in idx_salt:
        input_gain[u] = 60.0

    set_p(idx_ant, 20.0, -68.0, 0.0, -38.0, 0.35)
    for u in idx_ant:
        input_gain[u] = 60.0

    set_p(idx_post, 20.0, -68.0, 0.0, -38.0, 0.35)
    for u in idx_post:
        input_gain[u] = 60.0

    set_p(idx_cue, 40.0, -68.0, 0.0, -40.0, 0.30)
    for u in idx_cue:
        input_gain[u] = 55.0

    set_p(idx_cue_b, 40.0, -68.0, 0.0, -40.0, 0.30)
    for u in idx_cue_b:
        input_gain[u] = 55.0

    reserved_list = []
    for u in range(n):
        if input_mask[u]:
            reserved_list.append(u)
    for group in (idx_fwd, idx_bwd, idx_dor, idx_ven):
        for u in group:
            reserved_list.append(u)
    reserved = set(reserved_list)

    free_pos = []
    free_neg = []
    free_sel = []
    for u in range(n):
        if u not in reserved:
            fs = int(fixed_signs[u])
            if fs == 1:
                free_pos.append(u)
            elif fs == -1:
                free_neg.append(u)
            else:
                free_sel.append(u)

    total_free = len(free_pos) + len(free_neg) + len(free_sel)
    can_k2 = (total_free >= 146) and (len(free_pos) + len(free_sel) >= 76) and (len(free_neg) + len(free_sel) >= 70)
    if can_k2:
        k_rep = 2
        k_lat = 4
    elif total_free >= 90:
        k_rep = 1
        k_lat = 4
    else:
        k_rep = 1
        k_lat = 2

    alloc_state = {'pos': free_pos, 'neg': free_neg, 'sel': free_sel, 'ip': 0, 'in_idx': 0, 'is': 0}

    def alloc(count, want_sign):
        out = []
        for j in range(count):
            if want_sign == 1:
                if alloc_state['ip'] < len(alloc_state['pos']):
                    u = alloc_state['pos'][alloc_state['ip']]
                    alloc_state['ip'] = alloc_state['ip'] + 1
                else:
                    u = alloc_state['sel'][alloc_state['is']]
                    alloc_state['is'] = alloc_state['is'] + 1
                    signs[u] = 1
            else:
                if alloc_state['in_idx'] < len(alloc_state['neg']):
                    u = alloc_state['neg'][alloc_state['in_idx']]
                    alloc_state['in_idx'] = alloc_state['in_idx'] + 1
                else:
                    u = alloc_state['sel'][alloc_state['is']]
                    alloc_state['is'] = alloc_state['is'] + 1
                    signs[u] = -1
            out.append(u)
        return out

    chem_map = {}
    gap_map = {}

    def conn(srcs, dsts, total_w):
        per_s = float(total_w) / float(len(srcs))
        for u in srcs:
            for v in dsts:
                if u != v:
                    key = (u, v)
                    if key in chem_map:
                        chem_map[key] = chem_map[key] + per_s
                    else:
                        chem_map[key] = per_s

    def conn_clique(pool, total_w, g_peer):
        m = len(pool)
        if m > 1:
            per_p = float(total_w) / float(m - 1)
            for i in range(m):
                for j in range(m):
                    if i != j:
                        key = (pool[i], pool[j])
                        if key in chem_map:
                            chem_map[key] = chem_map[key] + per_p
                        else:
                            chem_map[key] = per_p
            for i in range(m):
                for j in range(i + 1, m):
                    a = min(pool[i], pool[j])
                    b = max(pool[i], pool[j])
                    gap_map[(a, b)] = g_peer

    def conn_gap_peers(pool, g_peer):
        m = len(pool)
        for i in range(m):
            for j in range(i + 1, m):
                a = min(pool[i], pool[j])
                b = max(pool[i], pool[j])
                gap_map[(a, b)] = g_peer

    # Subsystem A: Cue-A and Cue-B bistable latches
    l_high = alloc(k_lat, 1)
    l_low = alloc(k_lat, 1)
    l_swap = alloc(k_lat, 1)
    set_p(l_high, 150.0, -68.0, 0.0, -32.0, 0.35)
    set_p(l_low, 150.0, -68.0, 0.0, -32.0, 0.35)
    set_p(l_swap, 150.0, -68.0, 0.0, -32.0, 0.35)
    conn_clique(l_high, 6.0, 0.5)
    conn_clique(l_low, 6.0, 0.5)
    conn_clique(l_swap, 6.0, 0.5)
    conn([awcl], l_high, 4.0)
    conn([awcr], l_low, 4.0)
    conn([awar], l_swap, 4.0)

    i_l_high = alloc(k_rep, -1)
    i_l_low = alloc(k_rep, -1)
    i_swap = alloc(k_rep, -1)
    tonic_keep = alloc(k_rep, -1)
    set_p(i_l_high, 40.0, -68.0, 0.0, -32.0, 0.35)
    set_p(i_l_low, 40.0, -68.0, 0.0, -35.0, 0.35)
    set_p(i_swap, 40.0, -68.0, 0.0, -35.0, 0.35)
    set_p(tonic_keep, 40.0, -35.0, 15.0, -45.0, 0.35)
    conn(l_high, i_l_high, 4.0)
    conn(l_low, i_l_low, 4.0)
    conn(l_swap, i_swap, 4.0)
    conn(i_swap, tonic_keep, 6.0)

    # Subsystem B: 3-tap anterior burst detector and burst latch
    ant_rel = alloc(k_rep, 1)
    ant_inh = alloc(k_rep, -1)
    post_inh = alloc(k_rep, -1)
    b_trace = alloc(k_rep, 1)
    b_arm = alloc(k_rep, 1)
    b_hold = alloc(k_rep, -1)
    tonic_inh_b = alloc(k_rep, -1)
    b_detect = alloc(k_rep, 1)
    mem_burst = alloc(k_lat, 1)
    i_burst = alloc(k_rep, -1)

    set_p(ant_rel, 40.0, -68.0, 0.0, -38.0, 0.35)
    set_p(ant_inh, 40.0, -68.0, 0.0, -38.0, 0.35)
    set_p(post_inh, 40.0, -68.0, 0.0, -38.0, 0.35)
    set_p(b_trace, 250.0, -68.0, 0.0, -55.0, 0.40)
    set_p(b_arm, 50.0, -68.0, 0.0, -32.0, 0.35)
    set_p(b_hold, 250.0, -68.0, 0.0, -55.0, 0.40)
    set_p(tonic_inh_b, 70.0, -35.0, 15.0, -45.0, 0.35)
    set_p(b_detect, 30.0, -68.0, 0.0, -32.0, 0.35)
    set_p(mem_burst, 150.0, -68.0, 0.0, -32.0, 0.35)
    set_p(i_burst, 40.0, -68.0, 0.0, -35.0, 0.35)

    conn(idx_ant, ant_rel, 3.0)
    conn(idx_ant, ant_inh, 3.0)
    conn(idx_post, post_inh, 3.0)
    conn(ant_rel, b_trace, 4.0)
    conn(b_trace, b_arm, 4.0)
    conn(ant_inh, b_arm, 12.0)
    conn(b_arm, b_hold, 4.0)
    conn(b_hold, tonic_inh_b, 6.0)
    conn(ant_rel, b_detect, 4.0)
    conn(tonic_inh_b, b_detect, 8.0)
    conn_clique(mem_burst, 6.0, 0.5)
    conn(b_detect, mem_burst, 4.0)
    conn(post_inh, mem_burst, 10.0)
    conn(mem_burst, i_burst, 4.0)
    conn(i_burst, i_l_high, 8.0)

    # Subsystem C: Cue-B touch routing and escape pulses
    g_ant_keep = alloc(k_rep, 1)
    g_post_keep = alloc(k_rep, 1)
    g_ant_swap = alloc(k_rep, 1)
    g_post_swap = alloc(k_rep, 1)
    rev_pulse = alloc(k_rep, 1)
    rev_inh = alloc(k_rep, -1)
    acc_pulse = alloc(k_rep, 1)

    set_p(g_ant_keep, 40.0, -68.0, 0.0, -32.0, 0.35)
    set_p(g_post_keep, 40.0, -68.0, 0.0, -32.0, 0.35)
    set_p(g_ant_swap, 40.0, -68.0, 0.0, -32.0, 0.35)
    set_p(g_post_swap, 40.0, -68.0, 0.0, -32.0, 0.35)
    set_p(rev_pulse, 250.0, -68.0, 0.0, -54.0, 0.60)
    set_p(rev_inh, 30.0, -68.0, 0.0, -35.0, 0.35)
    set_p(acc_pulse, 250.0, -68.0, 0.0, -54.0, 0.60)

    conn(idx_ant, g_ant_keep, 4.0)
    conn(i_swap, g_ant_keep, 8.0)
    conn(idx_post, g_post_keep, 4.0)
    conn(i_swap, g_post_keep, 8.0)
    conn(idx_ant, g_ant_swap, 4.0)
    conn(tonic_keep, g_ant_swap, 8.0)
    conn(idx_post, g_post_swap, 4.0)
    conn(tonic_keep, g_post_swap, 8.0)

    conn(g_ant_keep, rev_pulse, 5.0)
    conn(g_post_swap, rev_pulse, 5.0)
    conn(rev_pulse, rev_inh, 4.0)
    conn(g_post_keep, acc_pulse, 5.0)
    conn(g_ant_swap, acc_pulse, 5.0)

    # Subsystem D: Mode selection, 2-stage low-pass salt comparators, and DIR_UP flip-flop
    not_mode_high = alloc(k_rep, -1)
    not_mode_low = alloc(k_rep, -1)
    trig_up_peak = alloc(k_rep, 1)
    set_p(not_mode_high, 40.0, -35.0, 15.0, -45.0, 0.35)
    set_p(not_mode_low, 40.0, -35.0, 15.0, -45.0, 0.35)
    set_p(trig_up_peak, 40.0, -35.0, 15.0, -45.0, 0.35)
    conn(i_l_high, not_mode_high, 6.0)
    conn(i_l_low, not_mode_low, 6.0)
    conn(i_burst, not_mode_low, 6.0)
    conn(i_l_high, trig_up_peak, 6.0)
    conn(i_l_low, trig_up_peak, 6.0)
    conn(i_burst, trig_up_peak, 6.0)

    # Stage-1 gap-coupled slow filters suppress 50 ms sensory noise before comparators
    asel_lp = alloc(k_lat, 1)
    aser_lp = alloc(k_lat, 1)
    set_p(asel_lp, 250.0, -75.0, -15.0, -45.0, 0.12)
    set_p(aser_lp, 250.0, -75.0, -15.0, -45.0, 0.12)
    conn_gap_peers(asel_lp, 0.5)
    conn_gap_peers(aser_lp, 0.5)
    w_lp = 6.0
    conn([asel], asel_lp, w_lp)
    conn([aser], aser_lp, w_lp)

    # Exact closed-form comparator weights for HIGH band [0.78, 0.82] and LOW band [0.16, 0.20]
    gi_trig = (45.0 - 20.0) / (80.0 - 45.0)
    s_cmp_sw = gi_trig / 6.0
    v_cmp_sw = -45.0 + math.log(s_cmp_sw / (1.0 - s_cmp_sw)) / 0.80
    ge_cmp_sw = (90.0 / (-v_cmp_sw)) - 1.0

    def cmp_weight(c_level):
        u_ase = 0.20 * c_level
        v_ase = -70.0 + 60.0 * u_ase
        s_ase = 1.0 / (1.0 + math.exp(-0.18 * (v_ase - (-52.0))))
        v_lp = -90.0 / (1.0 + w_lp * s_ase)
        s_lp = 1.0 / (1.0 + math.exp(-0.12 * (v_lp - (-45.0))))
        return ge_cmp_sw / s_lp

    w_hi_lo = cmp_weight(0.78)
    w_hi_hi = cmp_weight(0.18)
    w_lo_lo = cmp_weight(0.16)
    w_lo_hi = cmp_weight(0.80)

    i_l_gt_hi = alloc(k_rep, -1)
    i_r_gt_lo = alloc(k_rep, -1)
    i_l_gt_lo = alloc(k_rep, -1)
    i_r_gt_hi = alloc(k_rep, -1)
    for pool in (i_l_gt_hi, i_r_gt_lo, i_l_gt_lo, i_r_gt_hi):
        set_p(pool, 250.0, -75.0, -15.0, -45.0, 0.80)
        conn_gap_peers(pool, 0.5)
    conn(asel_lp, i_l_gt_hi, w_hi_lo)
    conn(aser_lp, i_r_gt_lo, w_hi_hi)
    conn(asel_lp, i_l_gt_lo, w_lo_lo)
    conn(aser_lp, i_r_gt_hi, w_lo_hi)

    trig_up_hi = alloc(k_rep, 1)
    trig_dn_hi = alloc(k_rep, -1)
    trig_up_lo = alloc(k_rep, 1)
    trig_dn_lo = alloc(k_rep, -1)
    set_p(trig_up_hi, 40.0, -35.0, 15.0, -45.0, 0.40)
    set_p(trig_dn_hi, 40.0, -35.0, 15.0, -45.0, 0.40)
    set_p(trig_up_lo, 40.0, -35.0, 15.0, -45.0, 0.40)
    set_p(trig_dn_lo, 40.0, -35.0, 15.0, -45.0, 0.40)
    conn(i_l_gt_hi, trig_up_hi, 6.0)
    conn(not_mode_high, trig_up_hi, 8.0)
    conn(i_r_gt_lo, trig_dn_hi, 6.0)
    conn(not_mode_high, trig_dn_hi, 8.0)
    conn(i_l_gt_lo, trig_up_lo, 6.0)
    conn(not_mode_low, trig_up_lo, 8.0)
    conn(i_r_gt_hi, trig_dn_lo, 6.0)
    conn(not_mode_low, trig_dn_lo, 8.0)

    dir_up = alloc(k_lat, 1)
    i_dir_up = alloc(k_rep, -1)
    tonic_dir_dn = alloc(k_rep, -1)
    set_p(dir_up, 100.0, -68.0, 0.0, -32.0, 0.35)
    set_p(i_dir_up, 30.0, -68.0, 0.0, -35.0, 0.35)
    set_p(tonic_dir_dn, 30.0, -35.0, 15.0, -45.0, 0.35)
    conn_clique(dir_up, 6.0, 0.5)
    conn(trig_up_peak, dir_up, 4.0)
    conn(trig_up_hi, dir_up, 4.0)
    conn(trig_up_lo, dir_up, 4.0)
    conn(trig_dn_hi, dir_up, 10.0)
    conn(trig_dn_lo, dir_up, 10.0)
    conn(dir_up, i_dir_up, 4.0)
    conn(i_dir_up, tonic_dir_dn, 6.0)

    # Subsystem E: 5-stage inhibitory ring CPG, adaptive klinotaxis, and fast push-pull klinokinesis
    ring = []
    ring_el = [-35.0, -45.0, -35.0, -45.0, -40.0]
    ring_bs = [5.0, 15.0, 5.0, 15.0, 10.0]
    for m in range(5):
        stage = alloc(k_rep, -1)
        set_p(stage, 200.0, ring_el[m], ring_bs[m], -42.0, 0.40)
        conn_gap_peers(stage, 0.5)
        ring.append(stage)
    for m in range(5):
        conn(ring[m], ring[(m + 1) % 5], 6.0)

    not_r0 = alloc(k_rep, -1)
    not_r4 = alloc(k_rep, -1)
    cpg_d = alloc(k_rep, 1)
    cpg_v = alloc(k_rep, 1)
    set_p(not_r0, 40.0, -35.0, 15.0, -45.0, 0.35)
    set_p(not_r4, 40.0, -35.0, 15.0, -45.0, 0.35)
    set_p(cpg_d, 40.0, -35.0, 15.0, -45.0, 0.35)
    set_p(cpg_v, 40.0, -35.0, 15.0, -45.0, 0.35)
    conn(ring[0], not_r0, 6.0)
    conn(ring[4], not_r4, 6.0)
    conn(not_r0, cpg_d, 6.0)
    conn(not_r4, cpg_v, 6.0)

    asel_slow = alloc(k_rep, -1)
    aser_slow = alloc(k_rep, -1)
    set_p(asel_slow, 250.0, -70.0, 0.0, -48.0, 0.14)
    set_p(aser_slow, 250.0, -70.0, 0.0, -48.0, 0.14)
    conn([asel], asel_slow, 2.5)
    conn([aser], aser_slow, 2.5)

    eg_up = alloc(k_rep, 1)
    eg_dn = alloc(k_rep, 1)
    eb_up = alloc(k_rep, 1)
    eb_dn = alloc(k_rep, 1)
    set_p(eg_up, 30.0, -70.0, 0.0, -40.0, 0.22)
    set_p(eg_dn, 30.0, -70.0, 0.0, -40.0, 0.22)
    set_p(eb_up, 30.0, -70.0, 0.0, -40.0, 0.22)
    set_p(eb_dn, 30.0, -70.0, 0.0, -40.0, 0.22)
    conn([asel], eg_up, 6.0)
    conn(asel_slow, eg_up, 1.4)
    conn(tonic_dir_dn, eg_up, 15.0)
    conn([aser], eg_dn, 6.0)
    conn(aser_slow, eg_dn, 1.4)
    conn(i_dir_up, eg_dn, 15.0)
    conn([aser], eb_up, 6.0)
    conn(aser_slow, eb_up, 1.4)
    conn(tonic_dir_dn, eb_up, 15.0)
    conn([asel], eb_dn, 6.0)
    conn(asel_slow, eb_dn, 1.4)
    conn(i_dir_up, eb_dn, 15.0)

    kd_good_e = alloc(k_rep, 1)
    kd_good_i = alloc(k_rep, -1)
    kd_bad_e = alloc(k_rep, 1)
    kd_bad_i = alloc(k_rep, -1)
    kv_good_e = alloc(k_rep, 1)
    kv_good_i = alloc(k_rep, -1)
    kv_bad_e = alloc(k_rep, 1)
    kv_bad_i = alloc(k_rep, -1)
    for pool in (kd_good_e, kd_good_i, kd_bad_e, kd_bad_i, kv_good_e, kv_good_i, kv_bad_e, kv_bad_i):
        set_p(pool, 30.0, -68.0, 0.0, -30.0, 0.22)

    for pool in (kd_good_e, kd_good_i):
        conn(eg_up, pool, 3.0)
        conn(eg_dn, pool, 3.0)
        conn(not_r0, pool, 12.0)
    for pool in (kd_bad_e, kd_bad_i):
        conn(eb_up, pool, 3.0)
        conn(eb_dn, pool, 3.0)
        conn(not_r0, pool, 12.0)
    for pool in (kv_good_e, kv_good_i):
        conn(eg_up, pool, 3.0)
        conn(eg_dn, pool, 3.0)
        conn(not_r4, pool, 12.0)
    for pool in (kv_bad_e, kv_bad_i):
        conn(eb_up, pool, 3.0)
        conn(eb_dn, pool, 3.0)
        conn(not_r4, pool, 12.0)

    # Tonic + phasic klinokinesis U-turn detector with push-pull motor override
    kk_up = alloc(k_rep, 1)
    kk_dn = alloc(k_rep, 1)
    kk_inh = alloc(k_rep, -1)
    set_p(kk_up, 250.0, -75.0, -15.0, -30.5, 0.45)
    set_p(kk_dn, 250.0, -75.0, -15.0, -30.5, 0.45)
    set_p(kk_inh, 30.0, -68.0, 0.0, -35.0, 0.30)
    conn([aser], kk_up, 12.0)
    conn(aser_slow, kk_up, 2.5)
    conn(tonic_dir_dn, kk_up, 15.0)
    conn([asel], kk_dn, 12.0)
    conn(asel_slow, kk_dn, 2.5)
    conn(i_dir_up, kk_dn, 15.0)
    conn(kk_up, kk_inh, 4.0)
    conn(kk_dn, kk_inh, 4.0)

    # Motor outputs
    fwd_set = set(idx_fwd)
    bwd_set = set(idx_bwd)
    dor_target = [u for u in idx_dor if (u not in fwd_set) and (u not in bwd_set)]
    ven_target = [u for u in idx_ven if (u not in fwd_set) and (u not in bwd_set)]
    if len(dor_target) == 0:
        dor_target = idx_dor
    if len(ven_target) == 0:
        ven_target = idx_ven

    set_p(dor_target, 30.0, -65.0, 0.0, -40.0, 0.14)
    set_p(ven_target, 30.0, -65.0, 0.0, -40.0, 0.14)
    set_p(idx_fwd, 30.0, -47.5, 5.0, -50.0, 0.15)
    set_p(idx_bwd, 30.0, -68.0, 0.0, -35.0, 0.25)

    conn(acc_pulse, idx_fwd, 6.0)
    conn(rev_inh, idx_fwd, 12.0)
    conn(rev_pulse, idx_bwd, 6.0)

    conn(cpg_d, dor_target, 0.65)
    conn(kd_good_e, dor_target, 0.70)
    conn(kv_bad_e, dor_target, 1.10)
    conn(kk_up, dor_target, 3.50)
    conn(kk_dn, dor_target, 3.50)
    conn(kd_bad_i, dor_target, 1.40)
    conn(kv_good_i, dor_target, 1.00)

    conn(cpg_v, ven_target, 0.65)
    conn(kv_good_e, ven_target, 0.70)
    conn(kd_bad_e, ven_target, 1.10)
    conn(kk_inh, ven_target, 5.00)
    conn(kv_bad_i, ven_target, 1.40)
    conn(kd_good_i, ven_target, 1.00)

    for u in range(n):
        if signs[u] == 0:
            signs[u] = 1

    input_gain = np.where(input_mask, np.clip(input_gain, 0.0, 60.0), 0.0)
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.80)
    bias = np.clip(bias, -15.0, 15.0)

    chem_keys = sorted(chem_map.keys())
    chem_src = []
    chem_dst = []
    chem_w = []
    for pair in chem_keys:
        w = float(chem_map[pair])
        if w > 0.0:
            if w > 50.0:
                w = 50.0
            chem_src.append(pair[0])
            chem_dst.append(pair[1])
            chem_w.append(w)

    gap_keys = sorted(gap_map.keys())
    gap_u = []
    gap_v = []
    gap_w = []
    for pair in gap_keys:
        g = float(gap_map[pair])
        if g > 0.0:
            if g > 50.0:
                g = 50.0
            gap_u.append(pair[0])
            gap_v.append(pair[1])
            gap_w.append(g)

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
        'gap_u': np.array(gap_u, dtype=np.int32),
        'gap_v': np.array(gap_v, dtype=np.int32),
        'gap_weights': np.array(gap_w, dtype=np.float64),
    }
