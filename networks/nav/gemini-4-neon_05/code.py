def build(context):
    n = int(context["n"])
    fixed_signs = np.asarray(context["fixed_signs"], dtype=np.int8)
    input_mask = np.asarray(context["input_mask"], dtype=np.bool_)
    idx_salt = [int(x) for x in context["idx_salt"]]
    idx_ant = [int(x) for x in context["idx_ant_touch"]]
    idx_post = [int(x) for x in context["idx_post_touch"]]
    idx_cue = [int(x) for x in context["idx_cue"]]
    idx_cue_b = [int(x) for x in context["idx_cue_b"]]
    idx_mfwd = [int(x) for x in context["idx_motor_fwd"]]
    idx_mbwd = [int(x) for x in context["idx_motor_bwd"]]
    idx_mdor = [int(x) for x in context["idx_motor_dorsal"]]
    idx_mven = [int(x) for x in context["idx_motor_ventral"]]

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -15.0, dtype=np.float64)
    beta = np.full(n, 0.5, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.full(n, -15.0, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, np.int8(1)).astype(np.int8)

    reserved = {}
    for idx in np.flatnonzero(input_mask):
        reserved[int(idx)] = True
    for grp in (idx_mfwd, idx_mbwd, idx_mdor, idx_mven):
        for idx in grp:
            reserved[int(idx)] = True

    exc_fixed = []
    inh_fixed = []
    sel_free = []
    for i in range(n):
        if i in reserved:
            continue
        fs = int(fixed_signs[i])
        if fs == 1:
            exc_fixed.append(i)
        elif fs == -1:
            inh_fixed.append(i)
        else:
            sel_free.append(i)

    half_sel = len(sel_free) // 2
    exc_pool = exc_fixed + sel_free[:half_sel]
    inh_pool = inh_fixed + sel_free[half_sel:]
    cur_e = [0]
    cur_i = [0]

    def alloc_e():
        idx = exc_pool[cur_e[0]]
        cur_e[0] = cur_e[0] + 1
        signs[idx] = np.int8(1)
        return idx

    def alloc_i():
        idx = inh_pool[cur_i[0]]
        cur_i[0] = cur_i[0] + 1
        signs[idx] = np.int8(-1)
        return idx

    chem_map = {}
    gap_map = {}

    def set_params(idx, tm, el, th, bt, bs, ig=0.0):
        tau_m[idx] = float(tm)
        e_leak[idx] = float(el)
        theta[idx] = float(th)
        beta[idx] = float(bt)
        bias[idx] = float(bs)
        if ig > 0.0 and bool(input_mask[idx]):
            input_gain[idx] = float(ig)

    def add_chem(src, dst, w):
        s_idx = int(src)
        d_idx = int(dst)
        if s_idx == d_idx or w <= 0.0:
            return
        key = (s_idx, d_idx)
        val = chem_map.get(key, 0.0) + float(w)
        if val > 50.0:
            val = 50.0
        chem_map[key] = val

    def add_gap(u, v, w):
        a = int(u)
        b = int(v)
        if a == b or w <= 0.0:
            return
        if a > b:
            tmp = a
            a = b
            b = tmp
        key = (a, b)
        val = gap_map.get(key, 0.0) + float(w)
        if val > 50.0:
            val = 50.0
        gap_map[key] = val

    def make_latch():
        qa = alloc_e()
        qb = alloc_e()
        qi = alloc_i()
        set_params(qa, 100.0, -65.0, -40.0, 0.6, -10.0)
        set_params(qb, 100.0, -65.0, -40.0, 0.6, -10.0)
        set_params(qi, 40.0, -65.0, -40.0, 0.6, -10.0)
        add_chem(qa, qb, 4.0)
        add_chem(qb, qa, 4.0)
        add_gap(qa, qb, 1.0)
        add_chem(qa, qi, 4.0)
        return qa, qb, qi

    def make_and_e(a, b, tm=40.0):
        cell = alloc_e()
        set_params(cell, tm, -75.0, -36.0, 0.8, -15.0)
        add_chem(a, cell, 1.0)
        add_chem(b, cell, 1.0)
        return cell

    def make_and_i(a, b, tm=40.0):
        cell = alloc_i()
        set_params(cell, tm, -75.0, -36.0, 0.8, -15.0)
        add_chem(a, cell, 1.0)
        add_chem(b, cell, 1.0)
        return cell

    # 1. Constant tonic references
    ref_e = alloc_e()
    ref_i = alloc_i()
    set_params(ref_e, 20.0, -35.0, -65.0, 0.8, 15.0)
    set_params(ref_i, 20.0, -35.0, -65.0, 0.8, 15.0)

    # 2. Sensory front-ends
    awcl = idx_cue[0]
    awcr = idx_cue[1]
    awal = idx_cue_b[0]
    awar = idx_cue_b[1]
    asel = idx_salt[0]
    aser = idx_salt[1]
    for c in (awcl, awcr, awal, awar):
        set_params(c, 30.0, -65.0, -45.0, 0.5, -15.0, 60.0)
    for c in idx_ant:
        set_params(c, 25.0, -65.0, -45.0, 0.5, -15.0, 60.0)
    for c in idx_post:
        set_params(c, 25.0, -65.0, -45.0, 0.5, -15.0, 60.0)
    set_params(asel, 60.0, -65.0, -48.0, 0.10, 0.0, 60.0)
    set_params(aser, 60.0, -65.0, -48.0, 0.10, 0.0, 60.0)

    # Touch collectors
    ant_on = alloc_e()
    ant_on_i = alloc_i()
    set_params(ant_on, 45.0, -65.0, -40.0, 0.6, -10.0)
    set_params(ant_on_i, 45.0, -65.0, -40.0, 0.6, -10.0)
    for c in idx_ant:
        add_chem(c, ant_on, 1.5)
        add_chem(c, ant_on_i, 1.5)

    post_on = alloc_e()
    post_on_i = alloc_i()
    set_params(post_on, 45.0, -65.0, -40.0, 0.6, -10.0)
    set_params(post_on_i, 45.0, -65.0, -40.0, 0.6, -10.0)
    for c in idx_post:
        add_chem(c, post_on, 2.2)
        add_chem(c, post_on_i, 2.2)

    # 3. Persistent memory latches (Cue A, Cue B, F5 burst aversion)
    mem_h_a, mem_h_b, mem_h_i = make_latch()
    add_chem(awcl, mem_h_a, 4.0)
    add_chem(awcl, mem_h_b, 4.0)

    mem_l_a, mem_l_b, mem_l_i = make_latch()
    add_chem(awcr, mem_l_a, 4.0)
    add_chem(awcr, mem_l_b, 4.0)

    mem_s_a, mem_s_b, mem_s_i = make_latch()
    add_chem(awar, mem_s_a, 4.0)
    add_chem(awar, mem_s_b, 4.0)

    mem_b_a, mem_b_b, mem_b_i = make_latch()
    add_chem(post_on_i, mem_b_a, 12.0)
    add_chem(post_on_i, mem_b_b, 12.0)

    # Derived mode flags
    no_cue = alloc_e()
    set_params(no_cue, 40.0, -35.0, -45.0, 0.6, 15.0)
    add_chem(mem_h_i, no_cue, 6.0)
    add_chem(mem_l_i, no_cue, 6.0)

    mode_high = alloc_e()
    set_params(mode_high, 40.0, -65.0, -40.0, 0.6, -10.0)
    add_chem(mem_h_a, mode_high, 4.0)
    add_chem(mem_b_i, mode_high, 12.0)

    mode_low = alloc_e()
    set_params(mode_low, 40.0, -65.0, -40.0, 0.6, -10.0)
    add_chem(mem_l_a, mode_low, 4.0)
    add_chem(mem_b_a, mode_low, 4.0)

    mem_keep = alloc_e()
    set_params(mem_keep, 40.0, -35.0, -45.0, 0.6, 15.0)
    add_chem(mem_s_i, mem_keep, 6.0)

    # 4. F5 multi-tap burst detector (touch -> gap -> re-tap within ~0.5 s)
    w_ant = alloc_e()
    set_params(w_ant, 250.0, -65.0, -55.0, 0.6, -5.0)
    add_chem(ant_on, w_ant, 8.0)

    gap_det = alloc_e()
    set_params(gap_det, 250.0, -65.0, -40.0, 0.6, -5.0)
    add_chem(w_ant, gap_det, 4.0)
    add_chem(ant_on_i, gap_det, 15.0)

    w_gap = alloc_e()
    set_params(w_gap, 250.0, -65.0, -45.0, 0.6, -5.0)
    add_chem(gap_det, w_gap, 8.0)

    burst_trig = make_and_e(w_gap, ant_on, 50.0)
    add_chem(burst_trig, mem_b_a, 4.0)
    add_chem(burst_trig, mem_b_b, 4.0)

    # 5. Cue-B touch router and escape timers (reversal & acceleration)
    ant_keep = make_and_e(ant_on, mem_keep, 40.0)
    post_swap = make_and_e(post_on, mem_s_a, 40.0)
    post_keep = make_and_e(post_on, mem_keep, 40.0)
    ant_swap = make_and_e(ant_on, mem_s_a, 40.0)

    rev_hold = alloc_e()
    rev_hold_i = alloc_i()
    set_params(rev_hold, 250.0, -65.0, -58.0, 0.6, -5.0)
    set_params(rev_hold_i, 250.0, -65.0, -58.0, 0.6, -5.0)
    for src in (ant_keep, post_swap):
        add_chem(src, rev_hold, 10.0)
        add_chem(src, rev_hold_i, 10.0)

    acc_hold = alloc_e()
    set_params(acc_hold, 250.0, -65.0, -61.0, 0.6, -5.0)
    add_chem(post_keep, acc_hold, 10.0)
    add_chem(ant_swap, acc_hold, 10.0)

    # Forward & backward locomotion motors
    for m in idx_mfwd:
        set_params(m, 60.0, -40.0, -43.7, 0.20, 0.0)
        add_chem(ref_e, m, 1.0)
        add_chem(ref_i, m, 1.0)
        add_chem(no_cue, m, 0.8)
        add_chem(acc_hold, m, 4.0)
        add_chem(rev_hold_i, m, 15.0)

    for m in idx_mbwd:
        set_params(m, 60.0, -65.0, -40.0, 0.5, -10.0)
        add_chem(rev_hold, m, 5.0)

    # 6. Symmetric 8-stage CPG ring oscillator (period ~1.67 s, 50/50 duty)
    ring = [alloc_e() for k in range(7)] + [alloc_i()]
    set_params(ring[0], 250.0, -35.0, -45.0, 0.6, 15.0)
    add_chem(ring[7], ring[0], 1.7)
    for k in range(1, 8):
        set_params(ring[k], 250.0, -70.0, -45.0, 0.6, -5.0)
        add_chem(ring[k - 1], ring[k], 1.55)

    osc_d = ring[1]
    osc_v = ring[5]
    osc_d_i = alloc_i()
    osc_v_i = alloc_i()
    set_params(osc_d_i, 40.0, -65.0, -40.0, 0.6, -10.0)
    set_params(osc_v_i, 40.0, -65.0, -40.0, 0.6, -10.0)
    add_chem(osc_d, osc_d_i, 4.0)
    add_chem(osc_v, osc_v_i, 4.0)

    # 7. Exact set-point comparators & direction SR-latch (DIR_UP)
    def ase_s_at(u_val):
        v_val = -65.0 + 60.0 * u_val
        return 1.0 / (1.0 + math.exp(-0.10 * (v_val + 48.0)))

    def gt_v_at(s_val):
        return (-65.0 - 80.0 * 15.0) / (1.0 + 15.0 + 50.0 * s_val)

    def make_lt_comp(ase_idx, u_thresh):
        gt = alloc_i()
        lt = alloc_e()
        th_gt = gt_v_at(ase_s_at(u_thresh))
        set_params(gt, 250.0, -65.0, th_gt, 0.8, 0.0)
        add_chem(ase_idx, gt, 50.0)
        add_chem(ref_i, gt, 15.0)
        th_lt = (-25.0 - 80.0 * 1.5 * 0.5) / (1.0 + 1.5 * 0.5)
        set_params(lt, 250.0, -35.0, th_lt, 0.8, 10.0)
        add_chem(gt, lt, 1.5)
        return lt

    lt_l04 = make_lt_comp(asel, 0.040)
    lt_l16 = make_lt_comp(asel, 0.160)
    lt_r04 = make_lt_comp(aser, 0.040)
    lt_r16 = make_lt_comp(aser, 0.160)

    set_high = make_and_e(mode_high, lt_l16, 40.0)
    set_low = make_and_e(mode_low, lt_l04, 40.0)
    rst_high = make_and_i(mode_high, lt_r04, 40.0)
    rst_low = make_and_i(mode_low, lt_r16, 40.0)

    dir_up_a, dir_up_b, dir_up_i = make_latch()
    for src in (no_cue, set_high, set_low):
        add_chem(src, dir_up_a, 4.0)
        add_chem(src, dir_up_b, 4.0)
    for src in (rst_high, rst_low):
        add_chem(src, dir_up_a, 12.0)
        add_chem(src, dir_up_b, 12.0)

    dir_down = alloc_e()
    set_params(dir_down, 40.0, -35.0, -45.0, 0.6, 15.0)
    add_chem(dir_up_i, dir_down, 6.0)

    # Symmetry-breaking nudge on set-point crossing (DIR_UP flip)
    del_rise = alloc_i()
    del_fall = alloc_e()
    set_params(del_rise, 250.0, -70.0, -43.0, 0.6, -5.0)
    set_params(del_fall, 250.0, -70.0, -55.0, 0.6, -5.0)
    add_chem(dir_up_a, del_rise, 1.0)
    add_chem(dir_up_a, del_fall, 4.0)

    flip_rise = alloc_e()
    flip_fall = alloc_e()
    set_params(flip_rise, 40.0, -65.0, -40.0, 0.6, -10.0)
    set_params(flip_fall, 40.0, -65.0, -40.0, 0.6, -10.0)
    add_chem(dir_up_a, flip_rise, 4.0)
    add_chem(del_rise, flip_rise, 12.0)
    add_chem(del_fall, flip_fall, 4.0)
    add_chem(dir_up_i, flip_fall, 12.0)

    # 8. Matched fast/slow salt filters (exact DC cancellation + phase lead)
    def make_hp_pair(ase_idx):
        f1 = alloc_e()
        f2_e = alloc_e()
        f2_i = alloc_i()
        s1 = alloc_e()
        s2_e = alloc_e()
        s2_i = alloc_i()
        set_params(f1, 30.0, -70.0, -52.0, 0.12, 0.0)
        set_params(f2_e, 30.0, -70.0, -52.0, 0.12, 0.0)
        set_params(f2_i, 30.0, -70.0, -52.0, 0.12, 0.0)
        set_params(s1, 250.0, -70.0, -52.0, 0.12, 0.0)
        set_params(s2_e, 250.0, -70.0, -52.0, 0.12, 0.0)
        set_params(s2_i, 250.0, -70.0, -52.0, 0.12, 0.0)
        add_chem(ase_idx, f1, 0.8)
        add_chem(f1, f2_e, 0.8)
        add_chem(f1, f2_i, 0.8)
        add_chem(ase_idx, s1, 0.8)
        add_chem(s1, s2_e, 0.8)
        add_chem(s1, s2_i, 0.8)
        return f2_e, f2_i, s2_e, s2_i

    lf_e, lf_i, ls_e, ls_i = make_hp_pair(asel)
    rf_e, rf_i, rs_e, rs_i = make_hp_pair(aser)

    # 9. Lock-in klinotaxis demodulator & head-motor steering
    ac_pos = alloc_e()
    ac_neg = alloc_e()
    set_params(ac_pos, 120.0, -40.0, -40.0, 0.25, 0.0)
    set_params(ac_neg, 120.0, -40.0, -40.0, 0.25, 0.0)
    add_chem(lf_e, ac_pos, 4.0)
    add_chem(rs_e, ac_pos, 4.0)
    add_chem(ls_i, ac_pos, 4.0)
    add_chem(rf_i, ac_pos, 4.0)
    add_chem(rf_e, ac_neg, 4.0)
    add_chem(ls_e, ac_neg, 4.0)
    add_chem(rs_i, ac_neg, 4.0)
    add_chem(lf_i, ac_neg, 4.0)

    gp1 = make_and_e(osc_d, dir_up_a, 40.0)
    gp2 = make_and_e(osc_v, dir_down, 40.0)
    gn1 = make_and_e(osc_v, dir_up_a, 40.0)
    gn2 = make_and_e(osc_d, dir_down, 40.0)

    gate_pos_i = alloc_i()
    gate_neg_i = alloc_i()
    set_params(gate_pos_i, 50.0, -65.0, -40.0, 0.6, -10.0)
    set_params(gate_neg_i, 50.0, -65.0, -40.0, 0.6, -10.0)
    add_chem(gp1, gate_pos_i, 4.0)
    add_chem(gp2, gate_pos_i, 4.0)
    add_chem(gn1, gate_neg_i, 4.0)
    add_chem(gn2, gate_neg_i, 4.0)

    m_dp = alloc_e()
    m_dn = alloc_e()
    m_vp = alloc_e()
    m_vn = alloc_e()
    for mcell in (m_dp, m_dn, m_vp, m_vn):
        set_params(mcell, 50.0, -65.0, -35.0, 0.15, -5.0)
    add_chem(ac_pos, m_dp, 2.0)
    add_chem(gate_neg_i, m_dp, 20.0)
    add_chem(ac_neg, m_dn, 2.0)
    add_chem(gate_pos_i, m_dn, 20.0)
    add_chem(ac_neg, m_vp, 2.0)
    add_chem(gate_neg_i, m_vp, 20.0)
    add_chem(ac_pos, m_vn, 2.0)
    add_chem(gate_pos_i, m_vn, 20.0)

    steer_d = alloc_e()
    steer_d_i = alloc_i()
    steer_v = alloc_e()
    steer_v_i = alloc_i()
    for scell in (steer_d, steer_d_i, steer_v, steer_v_i):
        set_params(scell, 250.0, -70.0, -35.0, 0.15, 0.0)
    for scell in (steer_d, steer_d_i):
        add_chem(m_dp, scell, 2.0)
        add_chem(m_dn, scell, 2.0)
        add_chem(flip_rise, scell, 1.5)
        add_chem(flip_fall, scell, 1.5)
    for scell in (steer_v, steer_v_i):
        add_chem(m_vp, scell, 2.0)
        add_chem(m_vn, scell, 2.0)

    for m in idx_mdor:
        set_params(m, 80.0, -40.0, -40.0, 0.14, 0.0)
        add_chem(osc_d, m, 1.2)
        add_chem(osc_v_i, m, 1.2)
        add_chem(steer_d, m, 3.0)
        add_chem(steer_v_i, m, 3.0)

    for m in idx_mven:
        set_params(m, 80.0, -40.0, -40.0, 0.14, 0.0)
        add_chem(osc_v, m, 1.2)
        add_chem(osc_d_i, m, 1.2)
        add_chem(steer_v, m, 3.0)
        add_chem(steer_d_i, m, 3.0)

    chem_keys = sorted(chem_map.keys())
    chem_src = np.array([k[0] for k in chem_keys], dtype=np.int32)
    chem_dst = np.array([k[1] for k in chem_keys], dtype=np.int32)
    chem_w = np.array([chem_map[k] for k in chem_keys], dtype=np.float64)

    gap_keys = sorted(gap_map.keys())
    gap_u = np.array([k[0] for k in gap_keys], dtype=np.int32)
    gap_v = np.array([k[1] for k in gap_keys], dtype=np.int32)
    gap_w = np.array([gap_map[k] for k in gap_keys], dtype=np.float64)

    return {
        "parameters": {
            "tau_m": tau_m,
            "e_leak": e_leak,
            "theta": theta,
            "beta": beta,
            "input_gain": input_gain,
            "bias": bias,
        },
        "signs": signs,
        "chem_sources": chem_src,
        "chem_destinations": chem_dst,
        "chem_weights": chem_w,
        "gap_u": gap_u,
        "gap_v": gap_v,
        "gap_weights": gap_w,
    }
