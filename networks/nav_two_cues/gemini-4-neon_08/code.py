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
    idx_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    idx_ventral = [int(x) for x in context['idx_motor_ventral']]
    idx_inter = sorted([int(x) for x in context['idx_interneurons']])

    tau_m = np.full(n, 40.0, dtype=np.float64)
    e_leak = np.full(n, -75.0, dtype=np.float64)
    theta = np.full(n, -15.0, dtype=np.float64)
    beta = np.full(n, 0.50, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.full(n, -15.0, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, 1).astype(np.int8)

    fixed_pos = []
    fixed_neg = []
    flex_cells = []
    for c in idx_inter:
        fs = int(fixed_signs[c])
        if fs > 0:
            fixed_pos.append(c)
        elif fs < 0:
            fixed_neg.append(c)
        else:
            flex_cells.append(c)

    cur_pos = [0]
    cur_neg = [0]
    cur_flex = [0]

    def alloc_pos(k):
        res = []
        for i in range(k):
            if cur_pos[0] < len(fixed_pos):
                c = fixed_pos[cur_pos[0]]
                cur_pos[0] = cur_pos[0] + 1
            else:
                c = flex_cells[cur_flex[0]]
                cur_flex[0] = cur_flex[0] + 1
                signs[c] = 1
            res.append(c)
        return res

    def alloc_neg(k):
        res = []
        for i in range(k):
            if cur_neg[0] < len(fixed_neg):
                c = fixed_neg[cur_neg[0]]
                cur_neg[0] = cur_neg[0] + 1
            else:
                c = flex_cells[cur_flex[0]]
                cur_flex[0] = cur_flex[0] + 1
                signs[c] = -1
            res.append(c)
        return res

    def set_params(pool, tm, el, th, bt, bs):
        for c in pool:
            tau_m[c] = float(tm)
            e_leak[c] = float(el)
            theta[c] = float(th)
            beta[c] = float(bt)
            bias[c] = float(bs)

    chem_map = {}
    gap_map = {}

    def connect_all(srcs, dsts, w_total):
        for dst in dsts:
            cnt = 0
            for src in srcs:
                if src != dst:
                    cnt = cnt + 1
            if cnt > 0:
                w = float(w_total) / float(cnt)
                for src in srcs:
                    if src != dst:
                        key = (src, dst)
                        chem_map[key] = chem_map.get(key, 0.0) + w

    def connect_gap_ring(pool, w_gap):
        m = len(pool)
        if m >= 2:
            for i in range(m):
                u = pool[i]
                v = pool[(i + 1) % m]
                if u != v:
                    a = u if u < v else v
                    b = v if u < v else u
                    gap_map[(a, b)] = float(w_gap)

    # 1. Sensory cells
    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]
    set_params(asel, 20.0, -65.0, -45.0, 0.15, 0.0)
    set_params(aser, 20.0, -65.0, -45.0, 0.15, 0.0)
    set_params(awcl, 20.0, -75.0, -50.0, 0.50, -5.0)
    set_params(awcr, 20.0, -75.0, -50.0, 0.50, -5.0)
    set_params(idx_ant, 20.0, -75.0, -52.0, 0.50, -5.0)
    set_params(idx_post, 20.0, -75.0, -52.0, 0.50, -5.0)
    for c in asel + aser + awcl + awcr + idx_ant + idx_post:
        input_gain[c] = 60.0
        if int(fixed_signs[c]) == 0:
            signs[c] = 1

    # 2. Motor read-out cells
    set_params(idx_fwd, 30.0, -45.0, -45.0, 0.25, 1.0)
    set_params(idx_bwd, 30.0, -65.0, -35.0, 0.25, -5.0)
    set_params(idx_dorsal, 25.0, -55.0, -38.0, 0.20, 0.0)
    set_params(idx_ventral, 25.0, -55.0, -38.0, 0.20, 0.0)

    # 3. Section A: Event-driven Cue Word Decoder, Working Memory, and Both-Cues Detector
    p_any_i = alloc_neg(4)
    awcl_i = alloc_neg(2)
    awcr_i = alloc_neg(2)
    not_awcl = alloc_neg(2)
    not_awcr = alloc_neg(2)
    both_cues_i = alloc_neg(8)

    set_params(p_any_i, 20.0, -75.0, -25.0, 0.60, -15.0)
    set_params(awcl_i, 20.0, -75.0, -25.0, 0.60, -15.0)
    set_params(awcr_i, 20.0, -75.0, -25.0, 0.60, -15.0)
    set_params(not_awcl, 20.0, -35.0, -45.0, 0.50, 15.0)
    set_params(not_awcr, 20.0, -35.0, -45.0, 0.50, 15.0)
    set_params(both_cues_i, 25.0, -75.0, -25.0, 0.60, -15.0)

    connect_all(awcl, p_any_i, 6.0)
    connect_all(awcr, p_any_i, 6.0)
    connect_all(awcl, awcl_i, 5.0)
    connect_all(awcr, awcr_i, 5.0)
    connect_all(awcl_i, not_awcl, 5.0)
    connect_all(awcr_i, not_awcr, 5.0)
    connect_all(awcl, both_cues_i, 4.5)
    connect_all(not_awcr, both_cues_i, 6.0)

    p1_l = alloc_pos(10)
    p1_r = alloc_pos(10)
    p1_l_i = alloc_neg(4)
    p1_r_i = alloc_neg(4)
    not_p1_l = alloc_neg(2)
    not_p1_r = alloc_neg(2)

    set_params(p1_l, 80.0, -75.0, -25.0, 0.60, -15.0)
    set_params(p1_r, 80.0, -75.0, -25.0, 0.60, -15.0)
    set_params(p1_l_i, 25.0, -75.0, -25.0, 0.60, -15.0)
    set_params(p1_r_i, 25.0, -75.0, -25.0, 0.60, -15.0)
    set_params(not_p1_l, 25.0, -35.0, -45.0, 0.50, 15.0)
    set_params(not_p1_r, 25.0, -35.0, -45.0, 0.50, 15.0)

    connect_all(p1_l, p1_l, 4.5)
    connect_gap_ring(p1_l, 0.10)
    connect_all(awcl, p1_l, 4.0)
    connect_all(p1_r_i, p1_l, 6.0)
    connect_all(both_cues_i, p1_l, 6.0)

    connect_all(p1_r, p1_r, 4.5)
    connect_gap_ring(p1_r, 0.10)
    connect_all(awcr, p1_r, 4.0)
    connect_all(p1_l_i, p1_r, 6.0)
    connect_all(both_cues_i, p1_r, 6.0)

    connect_all(p1_l, p1_l_i, 4.5)
    connect_all(p1_l_i, not_p1_l, 5.0)
    connect_all(p1_r, p1_r_i, 4.5)
    connect_all(p1_r_i, not_p1_r, 5.0)

    arm_set = alloc_pos(4)
    arm = alloc_pos(8)
    arm_i = alloc_neg(2)
    not_arm = alloc_neg(2)

    set_params(arm_set, 40.0, -75.0, -25.0, 0.60, -15.0)
    set_params(arm, 60.0, -75.0, -25.0, 0.60, -15.0)
    set_params(arm_i, 25.0, -75.0, -25.0, 0.60, -15.0)
    set_params(not_arm, 25.0, -35.0, -45.0, 0.50, 15.0)

    connect_all(p1_l, arm_set, 4.5)
    connect_all(p1_r, arm_set, 4.5)
    connect_all(p_any_i, arm_set, 8.0)
    connect_all(arm, arm, 4.5)
    connect_gap_ring(arm, 0.10)
    connect_all(arm_set, arm, 4.5)
    connect_all(arm, arm_i, 4.5)
    connect_all(arm_i, not_arm, 5.0)

    g_ll = alloc_pos(2)
    g_rr = alloc_pos(2)
    g_lr = alloc_pos(2)
    g_rl = alloc_pos(2)
    match_latch = alloc_pos(10)
    mismatch_latch = alloc_pos(10)
    match_i = alloc_neg(2)
    mismatch_i = alloc_neg(2)
    not_match = alloc_neg(2)
    not_mismatch = alloc_neg(2)

    for pool in [g_ll, g_rr, g_lr, g_rl]:
        set_params(pool, 30.0, -75.0, -25.0, 0.60, -15.0)
    set_params(match_latch, 60.0, -75.0, -25.0, 0.60, -15.0)
    set_params(mismatch_latch, 60.0, -75.0, -25.0, 0.60, -15.0)
    set_params(match_i, 25.0, -75.0, -25.0, 0.60, -15.0)
    set_params(mismatch_i, 25.0, -75.0, -25.0, 0.60, -15.0)
    set_params(not_match, 25.0, -35.0, -45.0, 0.50, 15.0)
    set_params(not_mismatch, 25.0, -35.0, -45.0, 0.50, 15.0)

    connect_all(awcl, g_ll, 4.5)
    connect_all(not_p1_l, g_ll, 6.0)
    connect_all(not_arm, g_ll, 6.0)

    connect_all(awcr, g_rr, 4.5)
    connect_all(not_p1_r, g_rr, 6.0)
    connect_all(not_arm, g_rr, 6.0)

    connect_all(awcr, g_lr, 4.5)
    connect_all(not_p1_l, g_lr, 6.0)
    connect_all(not_arm, g_lr, 6.0)

    connect_all(awcl, g_rl, 4.5)
    connect_all(not_p1_r, g_rl, 6.0)
    connect_all(not_arm, g_rl, 6.0)

    connect_all(match_latch, match_latch, 4.5)
    connect_gap_ring(match_latch, 0.10)
    connect_all(g_ll, match_latch, 4.5)
    connect_all(g_rr, match_latch, 4.5)
    connect_all(mismatch_i, match_latch, 6.0)

    connect_all(mismatch_latch, mismatch_latch, 4.5)
    connect_gap_ring(mismatch_latch, 0.10)
    connect_all(g_lr, mismatch_latch, 4.5)
    connect_all(g_rl, mismatch_latch, 4.5)
    connect_all(match_i, mismatch_latch, 6.0)

    connect_all(match_latch, match_i, 4.5)
    connect_all(match_i, not_match, 5.0)
    connect_all(mismatch_latch, mismatch_i, 4.5)
    connect_all(mismatch_i, not_mismatch, 5.0)

    # 4. Section B: Symmetric Half-Center Head CPG & Salt Chemotaxis Steering (G1, G2)
    h_d = alloc_neg(1)
    h_v = alloc_neg(1)
    m1_d = alloc_neg(1)
    a1_d = alloc_neg(1)
    m2_d = alloc_neg(1)
    a2_d = alloc_neg(1)
    m1_v = alloc_neg(1)
    a1_v = alloc_neg(1)
    m2_v = alloc_neg(1)
    a2_v = alloc_neg(1)
    cpg_d = alloc_pos(2)
    cpg_v = alloc_pos(2)

    set_params(h_d, 25.0, -35.0, -42.0, 0.50, 5.0)
    set_params(h_v, 25.0, -45.0, -42.0, 0.50, 15.0)
    for pool in [m1_d, m2_d, m1_v, m2_v]:
        set_params(pool, 80.0, -35.0, -45.0, 0.50, 15.0)
    for pool in [a1_d, a2_d, a1_v, a2_v]:
        set_params(pool, 250.0, -35.0, -28.0, 0.60, 15.0)
    set_params(cpg_d, 20.0, -35.0, -45.0, 0.50, 15.0)
    set_params(cpg_v, 20.0, -35.0, -45.0, 0.50, 15.0)

    connect_all(h_d, h_v, 4.0)
    connect_all(h_v, h_d, 4.0)
    connect_all(h_d, m1_d, 4.0)
    connect_all(m1_d, a1_d, 4.0)
    connect_all(a1_d, m2_d, 4.0)
    connect_all(m2_d, a2_d, 4.0)
    connect_all(a2_d, h_d, 5.0)
    connect_all(h_v, m1_v, 4.0)
    connect_all(m1_v, a1_v, 4.0)
    connect_all(a1_v, m2_v, 4.0)
    connect_all(m2_v, a2_v, 4.0)
    connect_all(a2_v, h_v, 5.0)
    connect_all(h_v, cpg_d, 4.0)
    connect_all(h_d, cpg_v, 4.0)
    connect_all(cpg_d, idx_dorsal, 0.65)
    connect_all(cpg_v, idx_ventral, 0.65)

    asel_i = alloc_neg(2)
    aser_i = alloc_neg(2)
    set_params(asel_i, 25.0, -65.0, -45.0, 0.20, 0.0)
    set_params(aser_i, 25.0, -65.0, -45.0, 0.20, 0.0)
    connect_all(asel, asel_i, 1.5)
    connect_all(aser, aser_i, 1.5)

    # Group G1 (B1): Match attraction steering (klinotaxis + klinokinesis)
    st_md_pos = alloc_pos(3)
    st_md_neg = alloc_pos(3)
    st_mv_pos = alloc_pos(3)
    st_mv_neg = alloc_pos(3)
    kino_match = alloc_pos(2)
    for pool in [st_md_pos, st_md_neg, st_mv_pos, st_mv_neg]:
        set_params(pool, 30.0, -65.0, -40.0, 0.22, 0.0)
    set_params(kino_match, 250.0, -65.0, -40.0, 0.40, 0.0)

    connect_all(asel, st_md_pos, 2.0)
    connect_all(not_match, st_md_pos, 6.0)
    connect_all(h_v, st_md_pos, 6.0)
    connect_all(st_md_pos, idx_dorsal, 2.4)

    connect_all(aser, st_md_neg, 2.0)
    connect_all(not_match, st_md_neg, 6.0)
    connect_all(h_d, st_md_neg, 6.0)
    connect_all(st_md_neg, idx_dorsal, 2.4)

    connect_all(asel, st_mv_pos, 2.0)
    connect_all(not_match, st_mv_pos, 6.0)
    connect_all(h_d, st_mv_pos, 6.0)
    connect_all(st_mv_pos, idx_ventral, 2.4)

    connect_all(aser, st_mv_neg, 2.0)
    connect_all(not_match, st_mv_neg, 6.0)
    connect_all(h_v, st_mv_neg, 6.0)
    connect_all(st_mv_neg, idx_ventral, 2.4)

    connect_all(aser, kino_match, 3.0)
    connect_all(asel_i, kino_match, 1.8)
    connect_all(not_match, kino_match, 6.0)
    connect_all(kino_match, idx_dorsal, 1.2)

    # Group G2 (B1): Mismatch repulsion steering (klinotaxis + klinokinesis)
    st_xd_pos = alloc_pos(3)
    st_xd_neg = alloc_pos(3)
    st_xv_pos = alloc_pos(3)
    st_xv_neg = alloc_pos(3)
    kino_mismatch = alloc_pos(2)
    for pool in [st_xd_pos, st_xd_neg, st_xv_pos, st_xv_neg]:
        set_params(pool, 30.0, -65.0, -40.0, 0.22, 0.0)
    set_params(kino_mismatch, 250.0, -65.0, -40.0, 0.40, 0.0)

    connect_all(asel, st_xd_pos, 2.0)
    connect_all(not_mismatch, st_xd_pos, 6.0)
    connect_all(h_d, st_xd_pos, 6.0)
    connect_all(st_xd_pos, idx_dorsal, 2.4)

    connect_all(aser, st_xd_neg, 2.0)
    connect_all(not_mismatch, st_xd_neg, 6.0)
    connect_all(h_v, st_xd_neg, 6.0)
    connect_all(st_xd_neg, idx_dorsal, 2.4)

    connect_all(asel, st_xv_pos, 2.0)
    connect_all(not_mismatch, st_xv_pos, 6.0)
    connect_all(h_v, st_xv_pos, 6.0)
    connect_all(st_xv_pos, idx_ventral, 2.4)

    connect_all(aser, st_xv_neg, 2.0)
    connect_all(not_mismatch, st_xv_neg, 6.0)
    connect_all(h_d, st_xv_neg, 6.0)
    connect_all(st_xv_neg, idx_ventral, 2.4)

    connect_all(asel, kino_mismatch, 3.0)
    connect_all(aser_i, kino_mismatch, 1.8)
    connect_all(not_mismatch, kino_mismatch, 6.0)
    connect_all(kino_mismatch, idx_dorsal, 1.2)

    # 5. Section C: Touch Relays, Context Routing (G3, G4), and Pulse Shapers (G7, G8)
    ant_i = alloc_neg(2)
    post_i = alloc_neg(2)
    not_ant = alloc_neg(2)
    not_post = alloc_neg(2)
    set_params(ant_i, 20.0, -75.0, -25.0, 0.60, -15.0)
    set_params(post_i, 20.0, -75.0, -25.0, 0.60, -15.0)
    set_params(not_ant, 20.0, -35.0, -45.0, 0.50, 15.0)
    set_params(not_post, 20.0, -35.0, -45.0, 0.50, 15.0)
    connect_all(idx_ant, ant_i, 6.0)
    connect_all(idx_post, post_i, 6.0)
    connect_all(ant_i, not_ant, 5.0)
    connect_all(post_i, not_post, 5.0)

    # Group G3 (B2): Reversal context routing
    rev_l_ant = alloc_pos(5)
    rev_r_post = alloc_pos(5)
    set_params(rev_l_ant, 30.0, -75.0, -25.0, 0.60, -15.0)
    set_params(rev_r_post, 30.0, -75.0, -25.0, 0.60, -15.0)
    connect_all(idx_ant, rev_l_ant, 4.8)
    connect_all(not_p1_l, rev_l_ant, 6.0)
    connect_all(post_i, rev_l_ant, 6.0)
    connect_all(idx_post, rev_r_post, 4.8)
    connect_all(not_p1_r, rev_r_post, 6.0)
    connect_all(ant_i, rev_r_post, 6.0)

    # Group G4 (B2): Acceleration context routing
    acc_l_post = alloc_pos(5)
    acc_r_ant = alloc_pos(5)
    set_params(acc_l_post, 30.0, -75.0, -25.0, 0.60, -15.0)
    set_params(acc_r_ant, 30.0, -75.0, -25.0, 0.60, -15.0)
    connect_all(idx_post, acc_l_post, 4.8)
    connect_all(not_p1_l, acc_l_post, 6.0)
    connect_all(ant_i, acc_l_post, 6.0)
    connect_all(idx_ant, acc_r_ant, 4.8)
    connect_all(not_p1_r, acc_r_ant, 6.0)
    connect_all(post_i, acc_r_ant, 6.0)

    # Group G7 (B4): Reversal pulse shaper & motor output
    rev_s1 = alloc_pos(4)
    rev_out_e = alloc_pos(4)
    rev_out_i = alloc_neg(4)
    for pool in [rev_s1, rev_out_e, rev_out_i]:
        set_params(pool, 250.0, -70.0, -46.0, 0.50, 0.0)
    connect_all(rev_l_ant, rev_s1, 5.0)
    connect_all(rev_r_post, rev_s1, 5.0)
    connect_all(rev_s1, rev_out_e, 5.0)
    connect_all(rev_s1, rev_out_i, 5.0)
    connect_all(rev_out_e, idx_bwd, 4.0)
    connect_all(rev_out_i, idx_fwd, 4.0)

    # Group G8 (B4): Acceleration pulse shaper & motor output
    acc_s1 = alloc_pos(5)
    acc_out = alloc_pos(5)
    set_params(acc_s1, 250.0, -70.0, -46.0, 0.50, 0.0)
    set_params(acc_out, 250.0, -70.0, -46.0, 0.50, 0.0)
    connect_all(acc_l_post, acc_s1, 5.0)
    connect_all(acc_r_ant, acc_s1, 5.0)
    connect_all(acc_s1, acc_out, 5.0)
    connect_all(acc_out, idx_fwd, 3.5)

    # 6. Section D: Pinch Coincidence Detector (G5) & Arrest Latch (G6)
    pinch_det = alloc_pos(10)
    arrest_latch = alloc_pos(10)
    arrest_i = alloc_neg(6)
    set_params(pinch_det, 30.0, -75.0, -25.0, 0.60, -15.0)
    set_params(arrest_latch, 50.0, -75.0, -25.0, 0.60, -15.0)
    set_params(arrest_i, 25.0, -75.0, -25.0, 0.60, -15.0)

    connect_all(idx_ant, pinch_det, 4.8)
    connect_all(not_post, pinch_det, 6.0)
    connect_all(arrest_latch, arrest_latch, 4.5)
    connect_gap_ring(arrest_latch, 0.10)
    connect_all(pinch_det, arrest_latch, 4.5)
    connect_all(both_cues_i, arrest_latch, 8.0)
    connect_all(arrest_latch, arrest_i, 4.5)
    connect_all(arrest_i, idx_fwd, 6.0)
    connect_all(arrest_i, idx_bwd, 8.0)

    input_gain = np.where(input_mask, input_gain, 0.0)

    chem_sources = []
    chem_destinations = []
    chem_weights = []
    for key in sorted(chem_map.keys()):
        w = float(chem_map[key])
        if w > 0.0:
            chem_sources.append(int(key[0]))
            chem_destinations.append(int(key[1]))
            chem_weights.append(min(50.0, w))

    gap_u = []
    gap_v = []
    gap_weights = []
    for key in sorted(gap_map.keys()):
        w = float(gap_map[key])
        if w > 0.0:
            gap_u.append(int(key[0]))
            gap_v.append(int(key[1]))
            gap_weights.append(min(50.0, w))

    groups = [
        {'family': 'B1', 'cells': st_md_pos + st_md_neg + st_mv_pos + st_mv_neg + kino_match},
        {'family': 'B1', 'cells': st_xd_pos + st_xd_neg + st_xv_pos + st_xv_neg + kino_mismatch},
        {'family': 'B2', 'cells': rev_l_ant + rev_r_post},
        {'family': 'B2', 'cells': acc_l_post + acc_r_ant},
        {'family': 'B3', 'cells': pinch_det},
        {'family': 'B3', 'cells': arrest_latch + arrest_i},
        {'family': 'B4', 'cells': rev_s1 + rev_out_e + rev_out_i},
        {'family': 'B4', 'cells': acc_s1 + acc_out},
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
