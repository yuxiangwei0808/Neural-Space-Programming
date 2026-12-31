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
    idx_inter = [int(x) for x in context['idx_interneurons']]

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -15.0, dtype=np.float64)
    beta = np.full(n, 0.10, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        if fixed_signs[i] < 0:
            signs[i] = -1
        else:
            signs[i] = 1

    fixed_inh = []
    fixed_exc = []
    free_inter = []
    for c in idx_inter:
        if fixed_signs[c] < 0:
            fixed_inh.append(c)
        elif fixed_signs[c] > 0:
            fixed_exc.append(c)
        else:
            free_inter.append(c)

    exc_pool = []
    for c in fixed_exc:
        exc_pool.append(c)
    free_count = len(free_inter)
    inh_needed_extra = max(0, 45 - len(fixed_inh))
    split_idx = free_count - inh_needed_extra
    for k in range(split_idx):
        exc_pool.append(free_inter[k])
    inh_pool = []
    for c in fixed_inh:
        inh_pool.append(c)
    for k in range(split_idx, free_count):
        inh_pool.append(free_inter[k])

    exc_ptr = [0]
    inh_ptr = [0]

    def alloc_exc(count):
        out = []
        for k in range(count):
            idx = exc_pool[exc_ptr[0]]
            exc_ptr[0] = exc_ptr[0] + 1
            signs[idx] = 1
            out.append(idx)
        return out

    def alloc_inh(count):
        out = []
        for k in range(count):
            idx = inh_pool[inh_ptr[0]]
            inh_ptr[0] = inh_ptr[0] + 1
            signs[idx] = -1
            out.append(idx)
        return out

    def set_cell(idx, tm, el, th, bt, bs, ig):
        tau_m[idx] = tm
        e_leak[idx] = el
        theta[idx] = th
        beta[idx] = bt
        bias[idx] = bs
        input_gain[idx] = ig

    chem_edges = {}
    gap_edges = {}

    def add_chem(src, dst, w):
        s = int(src)
        d = int(dst)
        if s == d:
            return
        val = chem_edges.get((s, d), 0.0) + float(w)
        if val > 50.0:
            val = 50.0
        if val > 0.0:
            chem_edges[(s, d)] = val

    def add_gap(u, v, w):
        a = int(u)
        b = int(v)
        if a == b:
            return
        if a > b:
            tmp = a
            a = b
            b = tmp
        val = gap_edges.get((a, b), 0.0) + float(w)
        if val > 50.0:
            val = 50.0
        if val > 0.0:
            gap_edges[(a, b)] = val

    # 1. Configure sensory and motor read-out neurons
    asel = idx_salt[0]
    aser = idx_salt[1]
    set_cell(asel, 25.0, -60.0, -52.0, 0.14, 0.0, 60.0)
    set_cell(aser, 25.0, -60.0, -52.0, 0.14, 0.0, 60.0)

    for c in idx_ant:
        set_cell(c, 20.0, -65.0, -45.0, 0.40, 0.0, 50.0)
    for c in idx_post:
        set_cell(c, 20.0, -65.0, -45.0, 0.40, 0.0, 50.0)

    awcl = idx_cue[0]
    awcr = idx_cue[1]
    set_cell(awcl, 25.0, -65.0, -45.0, 0.40, 0.0, 50.0)
    set_cell(awcr, 25.0, -65.0, -45.0, 0.40, 0.0, 50.0)

    # Forward baseline speed ~0.325 mm/s (s_fwd = 0.65)
    for c in idx_fwd:
        set_cell(c, 40.0, -45.0, -40.0, 0.14, 9.42, 0.0)
    for c in idx_bwd:
        set_cell(c, 40.0, -65.0, -40.0, 0.25, 0.0, 0.0)
    for c in idx_dorsal:
        set_cell(c, 30.0, -40.0, -40.0, 0.18, 0.0, 0.0)
    for c in idx_ventral:
        set_cell(c, 30.0, -40.0, -40.0, 0.18, 0.0, 0.0)

    # 2. Allocate the 8 disjoint audited groups (9 cells each = 72 cells)
    grp_grad_up = alloc_exc(9)
    grp_high_cap = alloc_exc(9)
    grp_mem_low = alloc_exc(9)
    grp_post_acc = alloc_exc(9)
    grp_mem_burst = alloc_exc(9)
    grp_ant_rev_e = alloc_exc(8)
    grp_ant_rev_i = alloc_inh(1)
    grp_ant_rev = []
    for c in grp_ant_rev_e:
        grp_ant_rev.append(c)
    grp_ant_rev.append(grp_ant_rev_i[0])
    grp_breset_e = alloc_exc(8)
    grp_breset_i = alloc_inh(1)
    grp_breset = []
    for c in grp_breset_e:
        grp_breset.append(c)
    grp_breset.append(grp_breset_i[0])
    grp_mem_high = alloc_exc(9)

    # 3. Persistent memory rings: MEM_HIGH (G8), MEM_LOW (G3), MEM_BURST (G5)
    for k in range(9):
        set_cell(grp_mem_high[k], 50.0, -65.0, -40.0, 0.35, 0.0, 0.0)
        add_chem(grp_mem_high[k], grp_mem_high[(k + 1) % 9], 3.5)
        add_chem(awcl, grp_mem_high[k], 4.0)

        set_cell(grp_mem_low[k], 50.0, -65.0, -40.0, 0.35, 0.0, 0.0)
        add_chem(grp_mem_low[k], grp_mem_low[(k + 1) % 9], 3.5)
        add_chem(awcr, grp_mem_low[k], 4.0)

        set_cell(grp_mem_burst[k], 50.0, -65.0, -40.0, 0.35, 0.0, 0.0)
        add_chem(grp_mem_burst[k], grp_mem_burst[(k + 1) % 9], 3.5)

    mh_out = grp_mem_high[8]
    ml_out = grp_mem_low[8]
    mb_out = grp_mem_burst[8]

    # Burst fleeing arousal: boosts forward speed 0.325 -> 0.445 mm/s while burst latch is active
    for c in idx_fwd:
        add_chem(mb_out, c, 0.42)

    # 4. Touch relays, anterior reversal (G6), posterior acceleration (G4), burst detector & reset (G7)
    ant_or = alloc_exc(1)[0]
    post_or = alloc_exc(1)[0]
    set_cell(ant_or, 20.0, -65.0, -42.0, 0.35, 0.0, 0.0)
    set_cell(post_or, 20.0, -65.0, -42.0, 0.35, 0.0, 0.0)
    for c in idx_ant:
        add_chem(c, ant_or, 3.0)
    for c in idx_post:
        add_chem(c, post_or, 3.0)

    # G4: Posterior acceleration chain (~103 ms rise, ~4.16 s forward surge to 0.496 mm/s)
    set_cell(grp_post_acc[0], 35.0, -65.0, -42.0, 0.40, 0.0, 0.0)
    for k in range(1, 9):
        set_cell(grp_post_acc[k], 250.0, -70.0, -55.0, 0.50, 0.0, 0.0)
    add_chem(post_or, grp_post_acc[0], 4.0)
    for k in range(8):
        add_chem(grp_post_acc[k], grp_post_acc[k + 1], 5.0)
    for c in idx_fwd:
        add_chem(grp_post_acc[8], c, 5.0)

    # G6: Anterior reversal chain (0.5 s touch -> ~1.26 s reversal + clean recovery)
    for k in range(8):
        if k < 4:
            set_cell(grp_ant_rev_e[k], 30.0, -65.0, -42.0, 0.35, 0.0, 0.0)
        else:
            set_cell(grp_ant_rev_e[k], 200.0, -65.0, -45.0, 0.35, 0.0, 0.0)
    set_cell(grp_ant_rev_i[0], 40.0, -65.0, -42.0, 0.35, 0.0, 0.0)
    add_chem(ant_or, grp_ant_rev_e[0], 3.5)
    for k in range(7):
        w_step = 3.5 if k < 3 else 4.0
        add_chem(grp_ant_rev_e[k], grp_ant_rev_e[k + 1], w_step)
    add_chem(grp_ant_rev_e[7], grp_ant_rev_i[0], 4.0)
    for c in idx_bwd:
        add_chem(grp_ant_rev_e[7], c, 4.0)
    for c in idx_fwd:
        add_chem(grp_ant_rev_i[0], c, 6.0)

    # 3-tap burst detector: 12-stage ~0.76 s delay line + AND gate
    bdelay = alloc_exc(12)
    for k in range(12):
        set_cell(bdelay[k], 250.0, -65.0, -42.0, 0.35, 0.0, 0.0)
    add_chem(ant_or, bdelay[0], 2.0)
    for k in range(11):
        add_chem(bdelay[k], bdelay[k + 1], 2.0)

    burst_and = alloc_exc(1)[0]
    set_cell(burst_and, 25.0, -70.0, -30.0, 0.50, -10.0, 0.0)
    add_chem(ant_or, burst_and, 1.0)
    add_chem(bdelay[11], burst_and, 1.0)
    for k in range(9):
        add_chem(burst_and, grp_mem_burst[k], 4.0)

    # G7: Posterior-touch burst-reset chain
    for k in range(8):
        set_cell(grp_breset_e[k], 30.0, -65.0, -42.0, 0.35, 0.0, 0.0)
    set_cell(grp_breset_i[0], 30.0, -65.0, -42.0, 0.35, 0.0, 0.0)
    add_chem(post_or, grp_breset_e[0], 3.5)
    for k in range(7):
        add_chem(grp_breset_e[k], grp_breset_e[k + 1], 3.5)
    add_chem(grp_breset_e[7], grp_breset_i[0], 3.5)
    for k in range(9):
        add_chem(grp_breset_i[0], grp_mem_burst[k], 10.0)

    # 5. Head sweep CPG: instant-start symmetric 9-neuron inhibitory ring (e_leak + bias = -40)
    cpg = alloc_inh(9)
    for k in range(9):
        el_val = -35.0 if k < 5 else -55.0
        b_val = -5.0 if k < 5 else 15.0
        set_cell(cpg[k], 250.0, el_val, -55.0, 0.35, b_val, 0.0)
        add_chem(cpg[k], cpg[(k + 1) % 9], 2.2)

    cpg_d_exc = alloc_exc(1)[0]
    cpg_v_exc = alloc_exc(1)[0]
    set_cell(cpg_d_exc, 30.0, -35.0, -55.0, 0.35, -5.0, 0.0)
    set_cell(cpg_v_exc, 30.0, -35.0, -55.0, 0.35, -5.0, 0.0)
    add_chem(cpg[4], cpg_d_exc, 2.2)
    add_chem(cpg[0], cpg_v_exc, 2.2)

    for c in idx_dorsal:
        add_chem(cpg_d_exc, c, 0.22)
        add_chem(cpg[4], c, 0.22)
    for c in idx_ventral:
        add_chem(cpg_v_exc, c, 0.22)
        add_chem(cpg[0], c, 0.22)

    # 6. Salt differential, unity-gain slow baseline, high-pass klinotaxis
    asel_lin = alloc_exc(1)[0]
    aser_lin_inh = alloc_inh(1)[0]
    set_cell(asel_lin, 25.0, -70.0, -46.7, 0.17, 0.0, 0.0)
    set_cell(aser_lin_inh, 25.0, -70.0, -46.7, 0.17, 0.0, 0.0)
    add_chem(asel, asel_lin, 1.0)
    add_chem(aser, aser_lin_inh, 1.0)

    d_diff = alloc_exc(1)[0]
    d_diff_inh = alloc_inh(1)[0]
    set_cell(d_diff, 35.0, -40.0, -40.0, 0.16, 0.0, 0.0)
    set_cell(d_diff_inh, 35.0, -40.0, -40.0, 0.16, 0.0, 0.0)
    add_chem(asel_lin, d_diff, 2.5)
    add_chem(aser_lin_inh, d_diff, 2.5)
    add_chem(asel_lin, d_diff_inh, 2.5)
    add_chem(aser_lin_inh, d_diff_inh, 2.5)
    add_gap(d_diff, d_diff_inh, 0.8)

    # Unity-gain 2-stage low-pass follower (tracks s_diff across [0.15, 0.85])
    d_slow1 = alloc_exc(1)[0]
    d_slow2_exc = alloc_exc(1)[0]
    d_slow2_inh = alloc_inh(1)[0]
    set_cell(d_slow1, 250.0, -65.0, -62.22, 0.32, -5.0, 0.0)
    set_cell(d_slow2_exc, 250.0, -65.0, -62.22, 0.32, -5.0, 0.0)
    set_cell(d_slow2_inh, 250.0, -65.0, -62.22, 0.32, -5.0, 0.0)
    add_chem(d_diff, d_slow1, 0.25)
    add_chem(d_slow1, d_slow2_exc, 0.25)
    add_chem(d_slow1, d_slow2_inh, 0.25)
    add_gap(d_slow2_exc, d_slow2_inh, 0.8)

    d_hp_pos = alloc_exc(1)[0]
    d_hp_neg = alloc_exc(1)[0]
    set_cell(d_hp_pos, 40.0, -40.0, -37.2, 0.50, 0.0, 0.0)
    set_cell(d_hp_neg, 40.0, -40.0, -37.2, 0.50, 0.0, 0.0)
    add_chem(d_diff, d_hp_pos, 6.0)
    add_chem(d_slow2_inh, d_hp_pos, 6.0)
    add_chem(d_slow2_exc, d_hp_neg, 6.0)
    add_chem(d_diff_inh, d_hp_neg, 6.0)

    # 7. Two-sensor hysteretic set-point latches: OVER_80 (G2) and UNDER_20
    # State inverters respecting Dale signs
    mh_inh = alloc_inh(1)[0]
    not_mh_inh = alloc_inh(1)[0]
    set_cell(mh_inh, 25.0, -65.0, -42.0, 0.40, 0.0, 0.0)
    add_chem(mh_out, mh_inh, 4.0)
    set_cell(not_mh_inh, 25.0, -35.0, -45.0, 0.40, 10.0, 0.0)
    add_chem(mh_inh, not_mh_inh, 6.0)

    want_low = alloc_exc(1)[0]
    want_low_inh = alloc_inh(1)[0]
    not_want_low_inh = alloc_inh(1)[0]
    set_cell(want_low, 25.0, -65.0, -42.0, 0.40, 0.0, 0.0)
    add_chem(ml_out, want_low, 4.0)
    add_chem(mb_out, want_low, 4.0)
    set_cell(want_low_inh, 25.0, -65.0, -42.0, 0.40, 0.0, 0.0)
    add_chem(ml_out, want_low_inh, 4.0)
    add_chem(mb_out, want_low_inh, 4.0)
    set_cell(not_want_low_inh, 25.0, -35.0, -45.0, 0.40, 10.0, 0.0)
    add_chem(want_low_inh, not_want_low_inh, 6.0)

    # SET_OVER80: fires when ASER < 0.20*(1 - 0.788) (impossible unless c > 0.788)
    aser_hi_clip = alloc_exc(1)[0]
    aser_hi_filt_inh = alloc_inh(1)[0]
    set_over80 = alloc_exc(1)[0]
    set_cell(aser_hi_clip, 30.0, -75.0, -45.86, 0.60, -15.0, 0.0)
    add_chem(aser, aser_hi_clip, 3.0)
    set_cell(aser_hi_filt_inh, 160.0, -75.0, -45.0, 0.80, -15.0, 0.0)
    add_chem(aser_hi_clip, aser_hi_filt_inh, 2.0)
    set_cell(set_over80, 30.0, -65.0, -25.0, 0.60, 0.0, 0.0)
    add_chem(mh_out, set_over80, 3.0)
    add_chem(aser_hi_filt_inh, set_over80, 2.0)
    add_chem(want_low_inh, set_over80, 6.0)

    # RESET_OVER80: fires when ASEL < 0.20*0.803 (clean when moving outward, dC <= 0)
    asel_hi_clip = alloc_exc(1)[0]
    asel_hi_filt_inh = alloc_inh(1)[0]
    reset_over80_inh = alloc_inh(1)[0]
    set_cell(asel_hi_clip, 30.0, -75.0, -44.82, 0.80, -15.0, 0.0)
    add_chem(asel, asel_hi_clip, 1.8)
    set_cell(asel_hi_filt_inh, 160.0, -75.0, -45.0, 0.80, -15.0, 0.0)
    add_chem(asel_hi_clip, asel_hi_filt_inh, 2.0)
    set_cell(reset_over80_inh, 30.0, -35.0, -33.0, 0.60, 15.0, 0.0)
    add_chem(asel_hi_filt_inh, reset_over80_inh, 1.0)

    # G2: HIGH_CAP 9-cell bistable SR-latch ring (SET at [0], output at [8], RESET on all 9)
    for k in range(9):
        set_cell(grp_high_cap[k], 40.0, -65.0, -42.0, 0.40, 0.0, 0.0)
        add_chem(grp_high_cap[k], grp_high_cap[(k + 1) % 9], 3.5)
        add_chem(reset_over80_inh, grp_high_cap[k], 8.0)
        add_chem(not_mh_inh, grp_high_cap[k], 8.0)
        add_chem(want_low_inh, grp_high_cap[k], 8.0)
    add_chem(set_over80, grp_high_cap[0], 4.0)
    over80 = grp_high_cap[8]

    # SET_UNDER20: fires when ASEL < 0.20*0.207 (impossible unless c < 0.207)
    asel_lo_clip = alloc_exc(1)[0]
    asel_lo_filt_inh = alloc_inh(1)[0]
    set_under20 = alloc_exc(1)[0]
    set_cell(asel_lo_clip, 30.0, -75.0, -45.99, 0.60, -15.0, 0.0)
    add_chem(asel, asel_lo_clip, 3.0)
    set_cell(asel_lo_filt_inh, 160.0, -75.0, -45.0, 0.80, -15.0, 0.0)
    add_chem(asel_lo_clip, asel_lo_filt_inh, 2.0)
    set_cell(set_under20, 30.0, -65.0, -25.0, 0.60, 0.0, 0.0)
    add_chem(want_low, set_under20, 3.0)
    add_chem(asel_lo_filt_inh, set_under20, 2.0)

    # RESET_UNDER20: fires when ASER < 0.20*(1 - 0.197) (clean when moving inward, dC >= 0)
    aser_lo_clip = alloc_exc(1)[0]
    aser_lo_filt_inh = alloc_inh(1)[0]
    reset_under20_inh = alloc_inh(1)[0]
    set_cell(aser_lo_clip, 30.0, -75.0, -44.82, 0.80, -15.0, 0.0)
    add_chem(aser, aser_lo_clip, 1.8)
    set_cell(aser_lo_filt_inh, 160.0, -75.0, -45.0, 0.80, -15.0, 0.0)
    add_chem(aser_lo_clip, aser_lo_filt_inh, 2.0)
    set_cell(reset_under20_inh, 30.0, -35.0, -33.0, 0.60, 15.0, 0.0)
    add_chem(aser_lo_filt_inh, reset_under20_inh, 1.0)

    # UNDER_20 3-cell bistable SR-latch ring
    u20 = alloc_exc(3)
    for k in range(3):
        set_cell(u20[k], 40.0, -65.0, -42.0, 0.40, 0.0, 0.0)
        add_chem(u20[k], u20[(k + 1) % 3], 3.5)
        add_chem(reset_under20_inh, u20[k], 8.0)
        add_chem(not_want_low_inh, u20[k], 8.0)
    add_chem(set_under20, u20[0], 4.0)
    under20_inh = alloc_inh(1)[0]
    set_cell(under20_inh, 25.0, -65.0, -42.0, 0.40, 0.0, 0.0)
    add_chem(u20[2], under20_inh, 4.0)

    # GO_DOWN = (WANT_LOW AND NOT UNDER_20) OR OVER_80
    down_low = alloc_exc(1)[0]
    set_cell(down_low, 25.0, -65.0, -42.0, 0.40, 0.0, 0.0)
    add_chem(want_low, down_low, 4.0)
    add_chem(under20_inh, down_low, 12.0)

    go_down = alloc_exc(1)[0]
    go_down_inh = alloc_inh(1)[0]
    set_cell(go_down, 25.0, -65.0, -42.0, 0.40, 0.0, 0.0)
    set_cell(go_down_inh, 25.0, -65.0, -42.0, 0.40, 0.0, 0.0)
    add_chem(down_low, go_down, 4.0)
    add_chem(over80, go_down, 4.0)
    add_chem(down_low, go_down_inh, 4.0)
    add_chem(over80, go_down_inh, 4.0)

    # G1: GRAD_UP (GO_UP = NOT GO_DOWN serial enable chain)
    set_cell(grp_grad_up[0], 25.0, -35.0, -45.0, 0.40, 10.0, 0.0)
    add_chem(go_down_inh, grp_grad_up[0], 6.0)
    for k in range(1, 9):
        set_cell(grp_grad_up[k], 25.0, -65.0, -42.0, 0.40, 0.0, 0.0)
        add_chem(grp_grad_up[k - 1], grp_grad_up[k], 3.5)
    go_up = grp_grad_up[8]

    # 8. Klinotaxis coincidence gates + tonic-offset-free wrong-way pirouette + routing
    coinc = alloc_exc(4)
    for k in range(4):
        set_cell(coinc[k], 25.0, -70.0, -32.0, 0.45, -10.0, 0.0)
    add_chem(d_hp_pos, coinc[0], 1.0)
    add_chem(cpg_d_exc, coinc[0], 1.0)
    add_chem(d_hp_neg, coinc[1], 1.0)
    add_chem(cpg_v_exc, coinc[1], 1.0)
    add_chem(d_hp_pos, coinc[2], 1.0)
    add_chem(cpg_v_exc, coinc[2], 1.0)
    add_chem(d_hp_neg, coinc[3], 1.0)
    add_chem(cpg_d_exc, coinc[3], 1.0)

    kl_plus = alloc_exc(1)[0]
    kl_minus = alloc_exc(1)[0]
    set_cell(kl_plus, 180.0, -65.0, -42.0, 0.20, 0.0, 0.0)
    set_cell(kl_minus, 180.0, -65.0, -42.0, 0.20, 0.0, 0.0)
    add_chem(coinc[0], kl_plus, 2.0)
    add_chem(coinc[1], kl_plus, 2.0)
    add_chem(coinc[2], kl_minus, 2.0)
    add_chem(coinc[3], kl_minus, 2.0)

    # Tonic-offset-free sustained wrong-way detectors (threshold > 0.20 max tonic)
    asel_hi_d = alloc_exc(1)[0]
    aser_hi_d = alloc_exc(1)[0]
    set_cell(asel_hi_d, 60.0, -75.0, -36.8, 0.80, -15.0, 0.0)
    set_cell(aser_hi_d, 60.0, -75.0, -36.8, 0.80, -15.0, 0.0)
    add_chem(asel, asel_hi_d, 2.0)
    add_chem(aser, aser_hi_d, 2.0)

    # Fast-rise (~70 ms), slow-fall (~1.18 s) peak holds to suppress pirouettes during 90-deg sweeps
    asel_hold1 = alloc_exc(1)[0]
    asel_hold2 = alloc_exc(1)[0]
    asel_hold3 = alloc_exc(1)[0]
    asel_hold4_inh = alloc_inh(1)[0]
    set_cell(asel_hold1, 250.0, -70.0, -45.0, 0.50, -5.0, 0.0)
    set_cell(asel_hold2, 250.0, -70.0, -55.0, 0.50, 0.0, 0.0)
    set_cell(asel_hold3, 250.0, -70.0, -55.0, 0.50, 0.0, 0.0)
    set_cell(asel_hold4_inh, 250.0, -70.0, -55.0, 0.50, 0.0, 0.0)
    add_chem(asel_hi_d, asel_hold1, 4.0)
    add_chem(asel_hold1, asel_hold2, 5.0)
    add_chem(asel_hold2, asel_hold3, 5.0)
    add_chem(asel_hold3, asel_hold4_inh, 5.0)

    aser_hold1 = alloc_exc(1)[0]
    aser_hold2 = alloc_exc(1)[0]
    aser_hold3 = alloc_exc(1)[0]
    aser_hold4_inh = alloc_inh(1)[0]
    set_cell(aser_hold1, 250.0, -70.0, -45.0, 0.50, -5.0, 0.0)
    set_cell(aser_hold2, 250.0, -70.0, -55.0, 0.50, 0.0, 0.0)
    set_cell(aser_hold3, 250.0, -70.0, -55.0, 0.50, 0.0, 0.0)
    set_cell(aser_hold4_inh, 250.0, -70.0, -55.0, 0.50, 0.0, 0.0)
    add_chem(aser_hi_d, aser_hold1, 4.0)
    add_chem(aser_hold1, aser_hold2, 5.0)
    add_chem(aser_hold2, aser_hold3, 5.0)
    add_chem(aser_hold3, aser_hold4_inh, 5.0)

    lp_neg = alloc_exc(1)[0]
    lp_pos = alloc_exc(1)[0]
    set_cell(lp_neg, 80.0, -65.0, -38.0, 0.45, 0.0, 0.0)
    set_cell(lp_pos, 80.0, -65.0, -38.0, 0.45, 0.0, 0.0)
    add_chem(aser_hi_d, lp_neg, 3.5)
    add_chem(asel_hold4_inh, lp_neg, 8.0)
    add_chem(asel_hi_d, lp_pos, 3.5)
    add_chem(aser_hold4_inh, lp_pos, 8.0)

    route = alloc_exc(6)
    for k in range(6):
        set_cell(route[k], 30.0, -70.0, -32.0, 0.40, -10.0, 0.0)
    add_chem(go_up, route[0], 1.0)
    add_chem(kl_plus, route[0], 1.0)
    add_chem(go_up, route[1], 1.0)
    add_chem(kl_minus, route[1], 1.0)
    add_chem(go_down, route[2], 1.0)
    add_chem(kl_minus, route[2], 1.0)
    add_chem(go_down, route[3], 1.0)
    add_chem(kl_plus, route[3], 1.0)
    add_chem(go_up, route[4], 1.0)
    add_chem(lp_neg, route[4], 1.0)
    add_chem(go_down, route[5], 1.0)
    add_chem(lp_pos, route[5], 1.0)

    steer_d_exc = alloc_exc(1)[0]
    steer_d_inh = alloc_inh(1)[0]
    steer_v_exc = alloc_exc(1)[0]
    steer_v_inh = alloc_inh(1)[0]
    for c in [steer_d_exc, steer_d_inh, steer_v_exc, steer_v_inh]:
        set_cell(c, 40.0, -65.0, -40.0, 0.25, 0.0, 0.0)
    for target_d in [steer_d_exc, steer_d_inh]:
        add_chem(route[0], target_d, 2.5)
        add_chem(route[2], target_d, 2.5)
        add_chem(route[4], target_d, 3.5)
        add_chem(route[5], target_d, 3.5)
    for target_v in [steer_v_exc, steer_v_inh]:
        add_chem(route[1], target_v, 2.5)
        add_chem(route[3], target_v, 2.5)
    add_gap(steer_d_exc, steer_d_inh, 0.8)
    add_gap(steer_v_exc, steer_v_inh, 0.8)

    for c in idx_dorsal:
        add_chem(steer_d_exc, c, 0.55)
        add_chem(steer_v_inh, c, 0.55)
    for c in idx_ventral:
        add_chem(steer_v_exc, c, 0.55)
        add_chem(steer_d_inh, c, 0.55)

    # 9. Final bounds enforcement & edge packing
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.8)
    bias = np.clip(bias, -15.0, 15.0)
    input_gain = np.where(input_mask, np.clip(input_gain, 0.0, 60.0), 0.0)

    chem_src = []
    chem_dst = []
    chem_w = []
    for key, val in sorted(chem_edges.items()):
        chem_src.append(key[0])
        chem_dst.append(key[1])
        chem_w.append(val)

    gap_u = []
    gap_v = []
    gap_w = []
    for key, val in sorted(gap_edges.items()):
        gap_u.append(key[0])
        gap_v.append(key[1])
        gap_w.append(val)

    groups = [
        {'family': 'F1', 'cells': grp_grad_up},
        {'family': 'F2', 'cells': grp_high_cap},
        {'family': 'F3', 'cells': grp_mem_low},
        {'family': 'F4', 'cells': grp_post_acc},
        {'family': 'F5', 'cells': grp_mem_burst},
        {'family': 'F6', 'cells': grp_ant_rev},
        {'family': 'F5', 'cells': grp_breset},
        {'family': 'F2', 'cells': grp_mem_high},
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
        'gap_u': np.array(gap_u, dtype=np.int32),
        'gap_v': np.array(gap_v, dtype=np.int32),
        'gap_weights': np.array(gap_w, dtype=np.float64),
        'groups': groups,
    }
