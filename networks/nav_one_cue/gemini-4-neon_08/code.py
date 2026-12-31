def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    idx_inter = [int(x) for x in context['idx_interneurons']]

    fixed_pos = [i for i in idx_inter if int(fixed_signs[i]) == 1]
    fixed_neg = [i for i in idx_inter if int(fixed_signs[i]) == -1]
    sel_inter = [i for i in idx_inter if int(fixed_signs[i]) == 0]
    cur = [0, 0, 0, len(sel_inter) - 1]

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -20.0, dtype=np.float64)
    beta = np.full(n, 0.5, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, np.int8(1)).astype(np.int8)

    edge_map = {}

    def alloc_pos():
        if cur[0] < len(fixed_pos):
            c = fixed_pos[cur[0]]
            cur[0] = cur[0] + 1
        else:
            c = sel_inter[cur[2]]
            cur[2] = cur[2] + 1
        signs[c] = 1
        return c

    def alloc_neg():
        if cur[1] < len(fixed_neg):
            c = fixed_neg[cur[1]]
            cur[1] = cur[1] + 1
        else:
            c = sel_inter[cur[3]]
            cur[3] = cur[3] - 1
        signs[c] = -1
        return c

    def set_cell(idx, tm, el, th, bt, bs, ig=0.0):
        tau_m[idx] = float(tm)
        e_leak[idx] = float(el)
        theta[idx] = float(th)
        beta[idx] = float(bt)
        bias[idx] = float(bs)
        input_gain[idx] = float(ig)

    def set_dig(idx, tm=20.0, th=-30.0):
        set_cell(idx, tm, -70.0, th, 0.45, 0.0, 0.0)

    def set_and(idx, tm=20.0):
        set_cell(idx, tm, -75.0, -25.5, 0.70, -15.0, 0.0)

    def add_edge(src, dst, w):
        s_i = int(src)
        d_i = int(dst)
        if s_i == d_i:
            return
        key = (s_i, d_i)
        val = edge_map.get(key, 0.0) + float(w)
        if val > 50.0:
            val = 50.0
        edge_map[key] = val

    def s_salt(x_in):
        v = -65.0 + 60.0 * float(x_in)
        return 1.0 / (1.0 + math.exp(-0.08 * (v + 45.0)))

    asel = int(context['idx_salt'][0])
    aser = int(context['idx_salt'][1])
    awcl = int(context['idx_cue'][0])
    awcr = int(context['idx_cue'][1])
    ant_cells = [int(x) for x in context['idx_ant_touch']]
    post_cells = [int(x) for x in context['idx_post_touch']]
    motor_fwd = [int(x) for x in context['idx_motor_fwd']]
    motor_bwd = [int(x) for x in context['idx_motor_bwd']]
    motor_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    motor_ventral = [int(x) for x in context['idx_motor_ventral']]

    # Salt sensors: ASEL inhibitory (-1), ASER excitatory (+1) for exact subtraction and direct low-thresholding
    signs[asel] = np.int8(-1)
    signs[aser] = np.int8(1)
    set_cell(asel, 120.0, -65.0, -45.0, 0.08, 0.0, 60.0)
    set_cell(aser, 120.0, -65.0, -45.0, 0.08, 0.0, 60.0)
    set_cell(awcl, 40.0, -70.0, -40.0, 0.50, 0.0, 60.0)
    set_cell(awcr, 40.0, -70.0, -40.0, 0.50, 0.0, 60.0)
    for c in ant_cells:
        set_cell(c, 25.0, -70.0, -42.0, 0.50, 0.0, 60.0)
    for c in post_cells:
        set_cell(c, 25.0, -70.0, -42.0, 0.50, 0.0, 60.0)

    # Motors: base forward speed ~0.295 mm/s, crisp dorsal/ventral turning without saturation
    for c in motor_fwd:
        set_cell(c, 40.0, -50.0, -42.0, 0.18, 10.0, 0.0)
    for c in motor_bwd:
        set_cell(c, 40.0, -70.0, -42.0, 0.30, 0.0, 0.0)
    for c in motor_dorsal:
        set_cell(c, 30.0, -70.0, -42.0, 0.15, 0.0, 0.0)
    for c in motor_ventral:
        set_cell(c, 30.0, -70.0, -42.0, 0.15, 0.0, 0.0)

    # Constant reference cells (exact s = 1.0)
    const_exc = alloc_pos()
    const_inh = alloc_neg()
    set_cell(const_exc, 20.0, -35.0, -65.0, 0.80, 15.0)
    set_cell(const_inh, 20.0, -35.0, -65.0, 0.80, 15.0)

    # Derivative-immune concentration boundary detectors (closed-form thresholds at 0.038 and 0.158)
    s04 = s_salt(0.038)
    s16 = s_salt(0.158)
    th_asel_lt04 = (-20.0 - 3200.0 * s04) / (8.0 + 40.0 * s04)
    th_asel_lt16 = (-20.0 - 3200.0 * s16) / (12.0 + 40.0 * s16)
    th_aser_gt04 = -730.0 / (9.0 + 45.0 * s04)
    th_aser_gt16 = -1130.0 / (14.0 + 45.0 * s16)

    asel_lt04 = alloc_pos()
    set_cell(asel_lt04, 250.0, -35.0, th_asel_lt04, 0.80, 15.0)
    add_edge(const_exc, asel_lt04, 7.0)
    add_edge(asel, asel_lt04, 40.0)
    asel_lt04_s = alloc_pos()
    set_cell(asel_lt04_s, 30.0, -75.0, -45.0, 0.80, -15.0)
    add_edge(asel_lt04, asel_lt04_s, 2.0)

    asel_lt16 = alloc_pos()
    set_cell(asel_lt16, 250.0, -35.0, th_asel_lt16, 0.80, 15.0)
    add_edge(const_exc, asel_lt16, 11.0)
    add_edge(asel, asel_lt16, 40.0)
    asel_lt16_s = alloc_pos()
    set_cell(asel_lt16_s, 30.0, -75.0, -45.0, 0.80, -15.0)
    add_edge(asel_lt16, asel_lt16_s, 2.0)

    aser_gt04 = alloc_neg()
    set_cell(aser_gt04, 250.0, -75.0, th_aser_gt04, 0.80, -15.0)
    add_edge(const_inh, aser_gt04, 8.0)
    add_edge(aser, aser_gt04, 45.0)
    aser_lt04 = alloc_pos()
    set_cell(aser_lt04, 30.0, -35.0, -53.3333333333, 0.80, 15.0)
    add_edge(aser_gt04, aser_lt04, 2.5)

    aser_gt16 = alloc_neg()
    set_cell(aser_gt16, 250.0, -75.0, th_aser_gt16, 0.80, -15.0)
    add_edge(const_inh, aser_gt16, 13.0)
    add_edge(aser, aser_gt16, 45.0)
    aser_lt16 = alloc_pos()
    set_cell(aser_lt16, 30.0, -35.0, -53.3333333333, 0.80, 15.0)
    add_edge(aser_gt16, aser_lt16, 2.5)

    # Noise-cancelling no-cue uphill turn detector: exact s[aser] - s[asel] subtractor
    nc_turn = alloc_pos()
    set_cell(nc_turn, 250.0, -40.0, -43.5, 0.80, 0.0)
    add_edge(aser, nc_turn, 4.0)
    add_edge(asel, nc_turn, 4.0)

    # HIGH-cue working memory latch (off in no-cue steady state)
    mh1 = alloc_pos()
    mh2 = alloc_pos()
    set_cell(mh1, 60.0, -72.0, -38.0, 0.45, -3.0)
    set_cell(mh2, 60.0, -72.0, -38.0, 0.45, -3.0)
    add_edge(mh1, mh2, 3.5)
    add_edge(mh2, mh1, 3.5)
    add_edge(awcl, mh1, 4.0)
    add_edge(awcl, mh2, 4.0)
    inh_mh = alloc_neg()
    set_dig(inh_mh, 20.0, -30.0)
    add_edge(mh1, inh_mh, 4.0)

    # Group 3 (F3): LOW-cue working memory latch + dual relay chain (9 cells)
    ml1 = alloc_pos()
    ml2 = alloc_pos()
    set_cell(ml1, 60.0, -72.0, -38.0, 0.45, -3.0)
    set_cell(ml2, 60.0, -72.0, -38.0, 0.45, -3.0)
    add_edge(ml1, ml2, 3.5)
    add_edge(ml2, ml1, 3.5)
    add_edge(awcr, ml1, 4.0)
    add_edge(awcr, ml2, 4.0)
    ml_a = [alloc_pos() for k in range(3)]
    ml_b = [alloc_pos() for k in range(3)]
    for c in ml_a:
        set_dig(c, 20.0, -30.0)
    for c in ml_b:
        set_dig(c, 20.0, -30.0)
    add_edge(ml1, ml_a[0], 4.0)
    add_edge(ml_a[0], ml_a[1], 4.0)
    add_edge(ml_a[1], ml_a[2], 4.0)
    add_edge(ml2, ml_b[0], 4.0)
    add_edge(ml_b[0], ml_b[1], 4.0)
    add_edge(ml_b[1], ml_b[2], 4.0)
    ml_out = alloc_pos()
    set_and(ml_out, 20.0)
    add_edge(ml_a[2], ml_out, 1.8)
    add_edge(ml_b[2], ml_out, 1.8)
    g3_cells = [ml1, ml2, ml_a[0], ml_a[1], ml_a[2], ml_b[0], ml_b[1], ml_b[2], ml_out]

    # Group 5 (F5): 3-tap anterior burst detector + aversive state latch (9 cells)
    i_ant = alloc_neg()
    set_dig(i_ant, 20.0, -42.0)
    for c in ant_cells:
        add_edge(c, i_ant, 2.0)
    bd1 = alloc_pos()
    set_cell(bd1, 250.0, -72.0, -55.0, 0.50, -3.0)
    for c in ant_cells:
        add_edge(c, bd1, 3.0)
    bgap = alloc_pos()
    set_cell(bgap, 20.0, -70.0, -42.0, 0.45, 0.0)
    add_edge(bd1, bgap, 4.0)
    add_edge(i_ant, bgap, 15.0)
    bd2 = alloc_pos()
    set_cell(bd2, 250.0, -72.0, -52.0, 0.50, -3.0)
    add_edge(bgap, bd2, 2.5)
    btrig = alloc_pos()
    set_and(btrig, 30.0)
    w_ant_trig = 1.8 / float(len(ant_cells))
    for c in ant_cells:
        add_edge(c, btrig, w_ant_trig)
    add_edge(bd2, btrig, 1.8)
    mb1 = alloc_pos()
    mb2 = alloc_pos()
    set_cell(mb1, 60.0, -72.0, -38.0, 0.45, -3.0)
    set_cell(mb2, 60.0, -72.0, -38.0, 0.45, -3.0)
    add_edge(mb1, mb2, 3.5)
    add_edge(mb2, mb1, 3.5)
    add_edge(btrig, mb1, 4.0)
    add_edge(btrig, mb2, 4.0)
    mb_r1 = alloc_pos()
    mb_r2 = alloc_pos()
    mb_out = alloc_pos()
    set_dig(mb_r1, 20.0, -30.0)
    set_dig(mb_r2, 20.0, -30.0)
    set_dig(mb_out, 20.0, -30.0)
    add_edge(mb1, mb_r1, 4.0)
    add_edge(mb_r1, mb_r2, 4.0)
    add_edge(mb_r2, mb_out, 4.0)
    for c in motor_fwd:
        add_edge(mb_out, c, 0.05)
    g5_cells = [bd1, bgap, bd2, btrig, mb1, mb2, mb_r1, mb_r2, mb_out]

    # Group 7 (F5): Posterior-touch reset pathway for burst latch (9 cells)
    br_a = [alloc_pos() for k in range(4)]
    br_b = [alloc_pos() for k in range(4)]
    for c in br_a:
        set_dig(c, 20.0, -30.0)
    for c in br_b:
        set_dig(c, 20.0, -30.0)
    for c in post_cells:
        add_edge(c, br_a[0], 2.0)
        add_edge(c, br_b[0], 2.0)
    for k in range(3):
        add_edge(br_a[k], br_a[k + 1], 4.0)
        add_edge(br_b[k], br_b[k + 1], 4.0)
    br_out = alloc_neg()
    set_and(br_out, 20.0)
    add_edge(br_a[3], br_out, 1.8)
    add_edge(br_b[3], br_out, 1.8)
    add_edge(br_out, mb1, 15.0)
    add_edge(br_out, mb2, 15.0)
    g7_cells = br_a + br_b + [br_out]

    # Group 8 (F3): Low-target / downhill navigation enable & mode arbitration (9 cells)
    want_low = alloc_pos()
    set_dig(want_low, 20.0, -30.0)
    add_edge(ml_out, want_low, 4.0)
    add_edge(mb_out, want_low, 4.0)

    dn_a = [alloc_pos() for k in range(4)]
    dn_b = [alloc_pos() for k in range(4)]
    for c in dn_a:
        set_dig(c, 20.0, -30.0)
    for c in dn_b:
        set_dig(c, 20.0, -30.0)
    add_edge(want_low, dn_a[0], 4.0)
    add_edge(want_low, dn_b[0], 4.0)
    for k in range(3):
        add_edge(dn_a[k], dn_a[k + 1], 4.0)
        add_edge(dn_b[k], dn_b[k + 1], 4.0)
    dn_en = alloc_pos()
    set_and(dn_en, 20.0)
    add_edge(dn_a[3], dn_en, 1.8)
    add_edge(dn_b[3], dn_en, 1.8)
    for c in motor_fwd:
        add_edge(dn_en, c, 0.08)
    g8_cells = dn_a + dn_b + [dn_en]

    inh_dn = alloc_neg()
    set_dig(inh_dn, 20.0, -30.0)
    add_edge(dn_en, inh_dn, 4.0)

    # Low-target set-point steering (c = 0.20 orbit)
    lo_over = alloc_pos()
    lo_under = alloc_pos()
    set_and(lo_over, 20.0)
    set_and(lo_under, 20.0)
    add_edge(dn_en, lo_over, 1.8)
    add_edge(aser_lt16, lo_over, 1.8)
    add_edge(dn_en, lo_under, 1.8)
    add_edge(asel_lt04_s, lo_under, 1.8)
    for c in motor_ventral:
        add_edge(lo_over, c, 2.0)
    for c in motor_dorsal:
        add_edge(lo_under, c, 2.0)

    # High-target and no-cue mode gates (inhibited by dn_en)
    mode_high = alloc_pos()
    set_cell(mode_high, 20.0, -70.0, -42.0, 0.45, 0.0)
    add_edge(mh1, mode_high, 4.0)
    add_edge(inh_dn, mode_high, 15.0)

    mode_nocue = alloc_pos()
    set_cell(mode_nocue, 20.0, -35.0, -45.0, 0.45, 15.0)
    add_edge(inh_mh, mode_nocue, 10.0)
    add_edge(inh_dn, mode_nocue, 10.0)

    hi_under = alloc_pos()
    set_and(hi_under, 20.0)
    add_edge(mode_high, hi_under, 1.8)
    add_edge(asel_lt16_s, hi_under, 1.8)

    nc_up = alloc_pos()
    set_and(nc_up, 20.0)
    add_edge(mode_nocue, nc_up, 1.8)
    add_edge(nc_turn, nc_up, 1.8)

    up_trig = alloc_pos()
    set_dig(up_trig, 20.0, -30.0)
    add_edge(hi_under, up_trig, 4.0)
    add_edge(nc_up, up_trig, 4.0)

    # Group 1 (F1): Uphill & no-cue chemotaxis steering pathway (9 cells)
    g1_a = [alloc_pos() for k in range(4)]
    g1_b = [alloc_pos() for k in range(4)]
    for c in g1_a:
        set_dig(c, 20.0, -30.0)
    for c in g1_b:
        set_dig(c, 20.0, -30.0)
    add_edge(up_trig, g1_a[0], 4.0)
    add_edge(up_trig, g1_b[0], 4.0)
    for k in range(3):
        add_edge(g1_a[k], g1_a[k + 1], 4.0)
        add_edge(g1_b[k], g1_b[k + 1], 4.0)
    g1_out = alloc_pos()
    set_and(g1_out, 20.0)
    add_edge(g1_a[3], g1_out, 1.8)
    add_edge(g1_b[3], g1_out, 1.8)
    for c in motor_dorsal:
        add_edge(g1_out, c, 2.0)
    g1_cells = g1_a + g1_b + [g1_out]

    # Group 2 (F2): High set-point upper boundary c >= 0.81 pathway (9 cells)
    hi_over = alloc_pos()
    set_and(hi_over, 20.0)
    add_edge(mode_high, hi_over, 1.8)
    add_edge(aser_lt04, hi_over, 1.8)
    g2_a = [alloc_pos() for k in range(4)]
    g2_b = [alloc_pos() for k in range(4)]
    for c in g2_a:
        set_dig(c, 20.0, -30.0)
    for c in g2_b:
        set_dig(c, 20.0, -30.0)
    add_edge(hi_over, g2_a[0], 4.0)
    add_edge(hi_over, g2_b[0], 4.0)
    for k in range(3):
        add_edge(g2_a[k], g2_a[k + 1], 4.0)
        add_edge(g2_b[k], g2_b[k + 1], 4.0)
    g2_out = alloc_pos()
    set_and(g2_out, 20.0)
    add_edge(g2_a[3], g2_out, 1.8)
    add_edge(g2_b[3], g2_out, 1.8)
    for c in motor_ventral:
        add_edge(g2_out, c, 2.2)
    g2_cells = g2_a + g2_b + [g2_out]

    # Group 4 (F4): Posterior touch forward acceleration pathway (9 cells)
    pa_h1 = alloc_pos()
    pa_h2 = alloc_pos()
    pa_h3 = alloc_pos()
    set_cell(pa_h1, 250.0, -73.0, -64.0, 0.70, 0.0)
    set_cell(pa_h2, 250.0, -73.0, -64.0, 0.70, 0.0)
    set_cell(pa_h3, 250.0, -73.0, -64.0, 0.70, 0.0)
    for c in post_cells:
        add_edge(c, pa_h1, 4.0)
    add_edge(pa_h1, pa_h2, 8.0)
    add_edge(pa_h2, pa_h3, 8.0)
    pa_a = [alloc_pos() for k in range(2)]
    pa_b = [alloc_pos() for k in range(2)]
    for c in pa_a:
        set_dig(c, 20.0, -30.0)
    for c in pa_b:
        set_dig(c, 20.0, -30.0)
    add_edge(pa_h3, pa_a[0], 4.0)
    add_edge(pa_a[0], pa_a[1], 4.0)
    add_edge(pa_h3, pa_b[0], 4.0)
    add_edge(pa_b[0], pa_b[1], 4.0)
    pa_and = alloc_pos()
    set_and(pa_and, 20.0)
    add_edge(pa_a[1], pa_and, 1.8)
    add_edge(pa_b[1], pa_and, 1.8)
    pa_out = alloc_pos()
    set_dig(pa_out, 20.0, -30.0)
    add_edge(pa_and, pa_out, 4.0)
    for c in motor_fwd:
        add_edge(pa_out, c, 5.0)
    g4_cells = [pa_h1, pa_h2, pa_h3] + pa_a + pa_b + [pa_and, pa_out]

    # Group 6 (F6): Anterior touch reversal pathway (9 cells)
    ar_h1 = alloc_pos()
    ar_h2 = alloc_pos()
    ar_h3 = alloc_pos()
    set_cell(ar_h1, 250.0, -73.0, -64.0, 0.70, 0.0)
    set_cell(ar_h2, 250.0, -73.0, -64.0, 0.70, 0.0)
    set_cell(ar_h3, 250.0, -73.0, -64.0, 0.70, 0.0)
    for c in ant_cells:
        add_edge(c, ar_h1, 3.0)
    add_edge(ar_h1, ar_h2, 8.0)
    add_edge(ar_h2, ar_h3, 8.0)
    ar_a = [alloc_pos() for k in range(2)]
    ar_b = [alloc_pos() for k in range(2)]
    for c in ar_a:
        set_dig(c, 20.0, -30.0)
    for c in ar_b:
        set_dig(c, 20.0, -30.0)
    add_edge(ar_h3, ar_a[0], 4.0)
    add_edge(ar_a[0], ar_a[1], 4.0)
    add_edge(ar_h3, ar_b[0], 4.0)
    add_edge(ar_b[0], ar_b[1], 4.0)
    ar_and = alloc_pos()
    set_and(ar_and, 20.0)
    add_edge(ar_a[1], ar_and, 1.8)
    add_edge(ar_b[1], ar_and, 1.8)
    ar_inh = alloc_neg()
    set_dig(ar_inh, 20.0, -30.0)
    add_edge(ar_and, ar_inh, 4.0)
    for c in motor_bwd:
        add_edge(ar_and, c, 2.0)
    for c in motor_fwd:
        add_edge(ar_inh, c, 8.0)
    g6_cells = [ar_h1, ar_h2, ar_h3] + ar_a + ar_b + [ar_and, ar_inh]

    chem_src = []
    chem_dst = []
    chem_w = []
    for pair, w in sorted(edge_map.items()):
        chem_src.append(pair[0])
        chem_dst.append(pair[1])
        chem_w.append(w)

    groups = [
        {'family': 'F1', 'cells': g1_cells},
        {'family': 'F2', 'cells': g2_cells},
        {'family': 'F3', 'cells': g3_cells},
        {'family': 'F4', 'cells': g4_cells},
        {'family': 'F5', 'cells': g5_cells},
        {'family': 'F6', 'cells': g6_cells},
        {'family': 'F5', 'cells': g7_cells},
        {'family': 'F3', 'cells': g8_cells},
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
