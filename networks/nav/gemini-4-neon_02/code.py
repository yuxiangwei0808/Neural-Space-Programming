def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    inp_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -35.0, dtype=np.float64)
    beta = np.full(n, 0.25, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs < 0, -1, 1).astype(np.int8)

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant = [int(x) for x in context['idx_ant_touch']]
    idx_post = [int(x) for x in context['idx_post_touch']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_cue_b = [int(x) for x in context['idx_cue_b']]
    idx_pd = [int(x) for x in context['idx_proprio_dorsal']]
    idx_pv = [int(x) for x in context['idx_proprio_ventral']]
    idx_mfwd = [int(x) for x in context['idx_motor_fwd']]
    idx_mbwd = [int(x) for x in context['idx_motor_bwd']]
    idx_mdor = [int(x) for x in context['idx_motor_dorsal']]
    idx_mven = [int(x) for x in context['idx_motor_ventral']]

    reserved_list = []
    for group in (idx_salt, idx_ant, idx_post, idx_cue, idx_cue_b, idx_pd, idx_pv, idx_mfwd, idx_mbwd, idx_mdor, idx_mven):
        for idx in group:
            reserved_list.append(idx)
    for idx in np.flatnonzero(inp_mask):
        reserved_list.append(int(idx))
    reserved = set(reserved_list)

    pool_pos_fixed = []
    pool_neg_fixed = []
    pool_free = []
    for i in range(n):
        if i in reserved:
            continue
        if int(fixed_signs[i]) > 0:
            pool_pos_fixed.append(i)
        elif int(fixed_signs[i]) < 0:
            pool_neg_fixed.append(i)
        else:
            pool_free.append(i)

    ptr_pos = [0]
    ptr_neg = [0]
    ptr_free = [0]

    def set_cell(idx, tm, el, th, bt, bi, sg=None, ig=None):
        tau_m[idx] = float(tm)
        e_leak[idx] = float(el)
        theta[idx] = float(th)
        beta[idx] = float(bt)
        bias[idx] = float(bi)
        if sg is not None and int(fixed_signs[idx]) == 0:
            signs[idx] = int(sg)
        if ig is not None and bool(inp_mask[idx]):
            input_gain[idx] = float(ig)

    def alloc(req_sign, tm=40.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0):
        if req_sign > 0:
            if ptr_pos[0] < len(pool_pos_fixed):
                idx = pool_pos_fixed[ptr_pos[0]]
                ptr_pos[0] = ptr_pos[0] + 1
            else:
                idx = pool_free[ptr_free[0]]
                ptr_free[0] = ptr_free[0] + 1
            set_cell(idx, tm, el, th, bt, bi, 1)
            return idx
        else:
            if ptr_neg[0] < len(pool_neg_fixed):
                idx = pool_neg_fixed[ptr_neg[0]]
                ptr_neg[0] = ptr_neg[0] + 1
            else:
                idx = pool_free[ptr_free[0]]
                ptr_free[0] = ptr_free[0] + 1
            set_cell(idx, tm, el, th, bt, bi, -1)
            return idx

    edges = {}

    def conn(src, dst, w):
        s_i = int(src)
        d_i = int(dst)
        if s_i == d_i:
            return
        key = (s_i, d_i)
        prev = edges.get(key, 0.0)
        val = prev + float(w)
        if val > 50.0:
            val = 50.0
        edges[key] = val

    def make_latch(tm=80.0):
        l1 = alloc(1, tm=tm, el=-65.0, th=-35.0, bt=0.40, bi=0.0)
        l2 = alloc(1, tm=tm, el=-65.0, th=-35.0, bt=0.40, bi=0.0)
        conn(l1, l2, 5.0)
        conn(l2, l1, 5.0)
        return l1, l2

    # 1. Sensory neurons
    asel = idx_salt[0]
    aser = idx_salt[1]
    set_cell(asel, 60.0, -65.0, -55.0, 0.20, 0.0, 1, 60.0)
    set_cell(aser, 60.0, -65.0, -55.0, 0.20, 0.0, 1, 60.0)

    awcl = idx_cue[0]
    awcr = idx_cue[1]
    set_cell(awcl, 30.0, -65.0, -35.0, 0.50, 0.0, 1, 60.0)
    set_cell(awcr, 30.0, -65.0, -35.0, 0.50, 0.0, 1, 60.0)

    awal = idx_cue_b[0]
    awar = idx_cue_b[1]
    set_cell(awal, 30.0, -65.0, -35.0, 0.50, 0.0, 1, 60.0)
    set_cell(awar, 30.0, -65.0, -35.0, 0.50, 0.0, 1, 60.0)

    for c in idx_ant:
        set_cell(c, 20.0, -65.0, -35.0, 0.50, 0.0, 1, 60.0)
    for c in idx_post:
        set_cell(c, 20.0, -65.0, -35.0, 0.50, 0.0, 1, 60.0)

    # 2. Bistable memory latches for Cue A, Cue B, and Burst Aversion
    m_high1, m_high2 = make_latch(80.0)
    conn(awcl, m_high1, 4.0)
    conn(awcl, m_high2, 4.0)
    m_high_i = alloc(-1, tm=30.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(m_high1, m_high_i, 6.0)

    m_low1, m_low2 = make_latch(80.0)
    conn(awcr, m_low1, 4.0)
    conn(awcr, m_low2, 4.0)
    m_low_i = alloc(-1, tm=30.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(m_low1, m_low_i, 6.0)

    no_cue_e = alloc(1, tm=40.0, el=-35.0, th=-45.0, bt=0.40, bi=15.0)
    conn(m_high_i, no_cue_e, 15.0)
    conn(m_low_i, no_cue_e, 15.0)

    has_cue_i = alloc(-1, tm=30.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(m_high1, has_cue_i, 6.0)
    conn(m_low1, has_cue_i, 6.0)
    conn(awcl, has_cue_i, 6.0)
    conn(awcr, has_cue_i, 6.0)

    # Cue-free divisive common-mode AGC on ASEL/ASER (prevents saturation from rectified dC sensory noise)
    cm_agc_i = alloc(-1, tm=150.0, el=-65.0, th=-32.0, bt=0.25, bi=0.0)
    conn(asel, cm_agc_i, 1.2)
    conn(aser, cm_agc_i, 1.2)
    conn(has_cue_i, cm_agc_i, 20.0)
    conn(cm_agc_i, asel, 1.8)
    conn(cm_agc_i, aser, 1.8)

    m_swap1, m_swap2 = make_latch(80.0)
    conn(awar, m_swap1, 4.0)
    conn(awar, m_swap2, 4.0)
    awal_i = alloc(-1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(awal, awal_i, 6.0)
    conn(awal_i, m_swap1, 20.0)
    conn(awal_i, m_swap2, 20.0)
    m_swap_i = alloc(-1, tm=30.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(m_swap1, m_swap_i, 6.0)
    not_swap_i = alloc(-1, tm=30.0, el=-35.0, th=-45.0, bt=0.40, bi=15.0)
    conn(m_swap_i, not_swap_i, 15.0)

    b_avert1, b_avert2 = make_latch(60.0)
    b_avert_i = alloc(-1, tm=30.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(b_avert1, b_avert_i, 6.0)

    # 3. Touch relays, F5 burst detector, and Cue-B touch routing crossbar
    ant_sens = alloc(1, tm=20.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    ant_sens_i = alloc(-1, tm=20.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    for c in idx_ant:
        conn(c, ant_sens, 3.0)
        conn(c, ant_sens_i, 3.0)

    post_sens = alloc(1, tm=20.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    post_sens_i = alloc(-1, tm=20.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    for c in idx_post:
        conn(c, post_sens, 4.0)
        conn(c, post_sens_i, 4.0)

    # Posterior touch resets Burst Aversion latch only (never Cue-A memory)
    conn(post_sens_i, b_avert1, 20.0)
    conn(post_sens_i, b_avert2, 20.0)

    # Tap-gap-tap burst detector: fires on multi-tap bursts, silent on single 0.5 s touch
    s1 = alloc(1, tm=250.0, el=-65.0, th=-52.0, bt=0.50, bi=0.0)
    conn(ant_sens, s1, 10.0)
    s2 = alloc(1, tm=60.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(s1, s2, 6.0)
    conn(ant_sens_i, s2, 20.0)
    s2_mem = alloc(-1, tm=250.0, el=-65.0, th=-50.0, bt=0.50, bi=0.0)
    conn(s2, s2_mem, 6.0)
    not_s2_mem_i = alloc(-1, tm=30.0, el=-35.0, th=-45.0, bt=0.40, bi=15.0)
    conn(s2_mem, not_s2_mem_i, 15.0)
    burst_and = alloc(1, tm=40.0, el=-65.0, th=-32.0, bt=0.50, bi=0.0)
    conn(ant_sens, burst_and, 6.0)
    conn(not_s2_mem_i, burst_and, 15.0)
    conn(burst_and, b_avert1, 4.0)
    conn(burst_and, b_avert2, 4.0)

    # 2x2 Cue-B touch routing crossbar
    g_ant_keep = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(ant_sens, g_ant_keep, 6.0)
    conn(m_swap_i, g_ant_keep, 15.0)

    g_post_swap = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(post_sens, g_post_swap, 6.0)
    conn(not_swap_i, g_post_swap, 15.0)

    g_post_keep = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(post_sens, g_post_keep, 6.0)
    conn(m_swap_i, g_post_keep, 15.0)

    g_ant_swap = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(ant_sens, g_ant_swap, 6.0)
    conn(not_swap_i, g_ant_swap, 15.0)

    rev_hold = alloc(1, tm=250.0, el=-65.0, th=-52.0, bt=0.50, bi=0.0)
    rev_hold_i = alloc(-1, tm=250.0, el=-65.0, th=-52.0, bt=0.50, bi=0.0)
    conn(g_ant_keep, rev_hold, 10.0)
    conn(g_post_swap, rev_hold, 10.0)
    conn(g_ant_keep, rev_hold_i, 10.0)
    conn(g_post_swap, rev_hold_i, 10.0)

    acc_hold = alloc(1, tm=250.0, el=-65.0, th=-54.0, bt=0.50, bi=0.0)
    conn(g_post_keep, acc_hold, 10.0)
    conn(g_ant_swap, acc_hold, 10.0)

    # 4. Forward and backward locomotion motor pools
    for m in idx_mfwd:
        set_cell(m, 40.0, -50.0, -38.5, 0.14, 15.0, None, 0.0)
        conn(acc_hold, m, 6.0)
        conn(no_cue_e, m, 0.25)
        conn(rev_hold_i, m, 10.0)

    for m in idx_mbwd:
        set_cell(m, 30.0, -65.0, -22.0, 0.35, 0.0, None, 0.0)
        conn(rev_hold, m, 3.0)

    # 5. 7-stage symmetric inhibitory ring CPG (period ~2.0 s, zero DC bias)
    ring = []
    for k in range(7):
        el = -40.0 + 5.0 * ((-1.0) ** k) * math.cos(k * math.pi / 7.0)
        bi = -30.0 - el
        rk = alloc(-1, tm=250.0, el=el, th=-48.0, bt=0.30, bi=bi)
        ring.append(rk)
    for k in range(7):
        conn(ring[(k - 1) % 7], ring[k], 2.4)

    cpg_d = alloc(1, tm=40.0, el=-35.0, th=-48.0, bt=0.35, bi=15.0)
    cpg_d_i = alloc(-1, tm=40.0, el=-35.0, th=-48.0, bt=0.35, bi=15.0)
    conn(ring[1], cpg_d, 6.0)
    conn(ring[1], cpg_d_i, 6.0)

    cpg_v = alloc(1, tm=40.0, el=-35.0, th=-48.0, bt=0.35, bi=15.0)
    cpg_v_i = alloc(-1, tm=40.0, el=-35.0, th=-48.0, bt=0.35, bi=15.0)
    conn(ring[0], cpg_v, 6.0)
    conn(ring[0], cpg_v_i, 6.0)

    not_cpg_d_i = alloc(-1, tm=25.0, el=-35.0, th=-45.0, bt=0.40, bi=15.0)
    conn(cpg_d_i, not_cpg_d_i, 15.0)
    not_cpg_v_i = alloc(-1, tm=25.0, el=-35.0, th=-45.0, bt=0.40, bi=15.0)
    conn(cpg_v_i, not_cpg_v_i, 15.0)

    # 6. dC-immune set-point Schmitt latches for c* = 0.80 and c* = 0.20
    p_r_80_y = alloc(-1, tm=250.0, el=-75.0, th=-45.0, bt=0.80, bi=-15.0)
    conn(aser, p_r_80_y, 5.683)
    p_r_80_sharp = alloc(1, tm=40.0, el=-35.0, th=-50.0, bt=0.80, bi=15.0)
    conn(p_r_80_y, p_r_80_sharp, 2.0)

    not_p_l_80_y = alloc(-1, tm=250.0, el=-75.0, th=-45.0, bt=0.80, bi=-15.0)
    conn(asel, not_p_l_80_y, 2.110)
    not_p_l_80_sharp = alloc(-1, tm=40.0, el=-35.0, th=-50.0, bt=0.80, bi=15.0)
    conn(not_p_l_80_y, not_p_l_80_sharp, 2.0)

    above_80_1, above_80_2 = make_latch(60.0)
    conn(p_r_80_sharp, above_80_1, 2.0)
    conn(p_r_80_sharp, above_80_2, 2.0)
    conn(not_p_l_80_sharp, above_80_1, 10.0)
    conn(not_p_l_80_sharp, above_80_2, 10.0)

    p_r_20_y = alloc(-1, tm=250.0, el=-75.0, th=-45.0, bt=0.80, bi=-15.0)
    conn(aser, p_r_20_y, 2.110)
    p_r_20_sharp = alloc(1, tm=40.0, el=-35.0, th=-50.0, bt=0.80, bi=15.0)
    conn(p_r_20_y, p_r_20_sharp, 2.0)

    not_p_l_20_y = alloc(-1, tm=250.0, el=-75.0, th=-45.0, bt=0.80, bi=-15.0)
    conn(asel, not_p_l_20_y, 5.683)
    not_p_l_20_sharp = alloc(-1, tm=40.0, el=-35.0, th=-50.0, bt=0.80, bi=15.0)
    conn(not_p_l_20_y, not_p_l_20_sharp, 2.0)

    above_20_1, above_20_2 = make_latch(60.0)
    conn(p_r_20_sharp, above_20_1, 2.0)
    conn(p_r_20_sharp, above_20_2, 2.0)
    conn(not_p_l_20_sharp, above_20_1, 10.0)
    conn(not_p_l_20_sharp, above_20_2, 10.0)

    # Effective valence mode: PEAK (no cue), HIGH (0.80), LOW (0.20)
    low_mode_i = alloc(-1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(m_low1, low_mode_i, 6.0)
    conn(b_avert1, low_mode_i, 6.0)
    not_low_mode_i = alloc(-1, tm=25.0, el=-35.0, th=-45.0, bt=0.40, bi=15.0)
    conn(low_mode_i, not_low_mode_i, 15.0)

    high_mode_i = alloc(-1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(m_high1, high_mode_i, 6.0)
    conn(low_mode_i, high_mode_i, 15.0)
    not_high_mode_i = alloc(-1, tm=25.0, el=-35.0, th=-45.0, bt=0.40, bi=15.0)
    conn(high_mode_i, not_high_mode_i, 15.0)

    down_from_high = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(above_80_1, down_from_high, 6.0)
    conn(not_high_mode_i, down_from_high, 15.0)

    down_from_low = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(above_20_1, down_from_low, 6.0)
    conn(not_low_mode_i, down_from_low, 15.0)

    go_down_i = alloc(-1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(down_from_high, go_down_i, 6.0)
    conn(down_from_low, go_down_i, 6.0)
    go_up_i = alloc(-1, tm=25.0, el=-35.0, th=-45.0, bt=0.40, bi=15.0)
    conn(go_down_i, go_up_i, 15.0)

    # 7. Weathervane klinotaxis + sustained wrong-way U-turn steering
    rel_good_up = alloc(1, tm=25.0, el=-65.0, th=-30.0, bt=0.22, bi=0.0)
    conn(asel, rel_good_up, 2.5)
    conn(go_down_i, rel_good_up, 15.0)

    rel_good_dn = alloc(1, tm=25.0, el=-65.0, th=-30.0, bt=0.22, bi=0.0)
    conn(aser, rel_good_dn, 2.5)
    conn(go_up_i, rel_good_dn, 15.0)

    rel_bad_up = alloc(1, tm=25.0, el=-65.0, th=-30.0, bt=0.22, bi=0.0)
    conn(aser, rel_bad_up, 2.5)
    conn(go_down_i, rel_bad_up, 15.0)

    rel_bad_dn = alloc(1, tm=25.0, el=-65.0, th=-30.0, bt=0.22, bi=0.0)
    conn(asel, rel_bad_dn, 2.5)
    conn(go_up_i, rel_bad_dn, 15.0)

    k_good_d = alloc(1, tm=30.0, el=-65.0, th=-30.0, bt=0.20, bi=0.0)
    conn(rel_good_up, k_good_d, 2.0)
    conn(rel_good_dn, k_good_d, 2.0)
    conn(not_cpg_d_i, k_good_d, 15.0)

    k_bad_v = alloc(1, tm=30.0, el=-65.0, th=-30.0, bt=0.20, bi=0.0)
    conn(rel_bad_up, k_bad_v, 2.0)
    conn(rel_bad_dn, k_bad_v, 2.0)
    conn(not_cpg_v_i, k_bad_v, 15.0)

    k_good_v = alloc(1, tm=30.0, el=-65.0, th=-30.0, bt=0.20, bi=0.0)
    conn(rel_good_up, k_good_v, 2.0)
    conn(rel_good_dn, k_good_v, 2.0)
    conn(not_cpg_v_i, k_good_v, 15.0)

    k_bad_d = alloc(1, tm=30.0, el=-65.0, th=-30.0, bt=0.20, bi=0.0)
    conn(rel_bad_up, k_bad_d, 2.0)
    conn(rel_bad_dn, k_bad_d, 2.0)
    conn(not_cpg_d_i, k_bad_d, 15.0)

    steer_d = alloc(1, tm=250.0, el=-65.0, th=-36.0, bt=0.16, bi=0.0)
    steer_d_i = alloc(-1, tm=250.0, el=-65.0, th=-36.0, bt=0.16, bi=0.0)
    conn(k_good_d, steer_d, 1.8)
    conn(k_bad_v, steer_d, 1.8)
    conn(k_good_d, steer_d_i, 1.8)
    conn(k_bad_v, steer_d_i, 1.8)

    steer_v = alloc(1, tm=250.0, el=-65.0, th=-36.0, bt=0.16, bi=0.0)
    steer_v_i = alloc(-1, tm=250.0, el=-65.0, th=-36.0, bt=0.16, bi=0.0)
    conn(k_good_v, steer_v, 1.8)
    conn(k_bad_d, steer_v, 1.8)
    conn(k_good_v, steer_v_i, 1.8)
    conn(k_bad_d, steer_v_i, 1.8)

    # Sustained wrong-way detector for compound episodes
    dc_pos = alloc(1, tm=80.0, el=-75.0, th=-42.5, bt=0.60, bi=-15.0)
    conn(asel, dc_pos, 1.613)
    dc_neg = alloc(1, tm=80.0, el=-75.0, th=-42.5, bt=0.60, bi=-15.0)
    conn(aser, dc_neg, 1.613)

    bad_dc_up = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(dc_neg, bad_dc_up, 6.0)
    conn(go_down_i, bad_dc_up, 15.0)
    bad_dc_dn = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(dc_pos, bad_dc_dn, 6.0)
    conn(go_up_i, bad_dc_dn, 15.0)

    good_dc_up = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(dc_pos, good_dc_up, 6.0)
    conn(go_down_i, good_dc_up, 15.0)
    good_dc_dn = alloc(1, tm=25.0, el=-65.0, th=-35.0, bt=0.50, bi=0.0)
    conn(dc_neg, good_dc_dn, 6.0)
    conn(go_up_i, good_dc_dn, 15.0)

    good_hold_i = alloc(-1, tm=250.0, el=-65.0, th=-44.0, bt=0.40, bi=0.0)
    conn(good_dc_up, good_hold_i, 6.0)
    conn(good_dc_dn, good_hold_i, 6.0)

    uturn_d = alloc(1, tm=200.0, el=-65.0, th=-35.0, bt=0.40, bi=0.0)
    uturn_d_i = alloc(-1, tm=200.0, el=-65.0, th=-35.0, bt=0.40, bi=0.0)
    conn(bad_dc_up, uturn_d, 5.0)
    conn(bad_dc_dn, uturn_d, 5.0)
    conn(good_hold_i, uturn_d, 15.0)
    conn(bad_dc_up, uturn_d_i, 5.0)
    conn(bad_dc_dn, uturn_d_i, 5.0)
    conn(good_hold_i, uturn_d_i, 15.0)

    # Cue-free differential wrong-way U-turn detector (noise-robust ASEL vs ASER comparison)
    asel_inh = alloc(-1, tm=60.0, el=-65.0, th=-32.0, bt=0.12, bi=0.0)
    conn(asel, asel_inh, 3.0)
    aser_inh = alloc(-1, tm=60.0, el=-65.0, th=-32.0, bt=0.12, bi=0.0)
    conn(aser, aser_inh, 3.0)

    nc_bad_diff = alloc(1, tm=250.0, el=-65.0, th=-38.0, bt=0.40, bi=0.0)
    conn(aser, nc_bad_diff, 3.0)
    conn(asel_inh, nc_bad_diff, 2.0)
    conn(has_cue_i, nc_bad_diff, 20.0)

    nc_good_diff = alloc(1, tm=250.0, el=-65.0, th=-38.0, bt=0.40, bi=0.0)
    conn(asel, nc_good_diff, 3.0)
    conn(aser_inh, nc_good_diff, 2.0)
    conn(has_cue_i, nc_good_diff, 20.0)

    nc_good_hold_i = alloc(-1, tm=250.0, el=-65.0, th=-40.0, bt=0.40, bi=0.0)
    conn(nc_good_diff, nc_good_hold_i, 3.0)

    nc_uturn_d = alloc(1, tm=250.0, el=-65.0, th=-32.0, bt=0.40, bi=0.0)
    nc_uturn_d_i = alloc(-1, tm=250.0, el=-65.0, th=-32.0, bt=0.40, bi=0.0)
    conn(nc_bad_diff, nc_uturn_d, 2.5)
    conn(nc_good_hold_i, nc_uturn_d, 10.0)
    conn(nc_bad_diff, nc_uturn_d_i, 2.5)
    conn(nc_good_hold_i, nc_uturn_d_i, 10.0)

    # 8. Head motor pools (dorsal/ventral push-pull steering + CPG)
    for m in idx_mdor:
        set_cell(m, 30.0, -65.0, -38.0, 0.16, 0.0, None, 0.0)
        conn(cpg_d, m, 1.0)
        conn(steer_d, m, 1.6)
        conn(uturn_d, m, 2.0)
        conn(nc_uturn_d, m, 2.0)
        conn(steer_v_i, m, 1.2)

    for m in idx_mven:
        set_cell(m, 30.0, -65.0, -38.0, 0.16, 0.0, None, 0.0)
        conn(cpg_v, m, 1.0)
        conn(steer_v, m, 1.6)
        conn(steer_d_i, m, 1.2)
        conn(uturn_d_i, m, 2.0)
        conn(nc_uturn_d_i, m, 2.0)

    # Enforce exact bounds and masks
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.8)
    bias = np.clip(bias, -15.0, 15.0)
    input_gain = np.where(inp_mask, np.clip(input_gain, 0.0, 60.0), 0.0)
    signs = np.where(fixed_signs > 0, 1, np.where(fixed_signs < 0, -1, signs)).astype(np.int8)

    chem_src = []
    chem_dst = []
    chem_w = []
    for key, val in edges.items():
        chem_src.append(int(key[0]))
        chem_dst.append(int(key[1]))
        chem_w.append(float(val))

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
    }
