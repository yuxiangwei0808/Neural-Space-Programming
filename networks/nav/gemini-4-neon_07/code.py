def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant = [int(x) for x in context['idx_ant_touch']]
    idx_post = [int(x) for x in context['idx_post_touch']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_cue_b = [int(x) for x in context['idx_cue_b']]
    idx_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_dors = [int(x) for x in context['idx_motor_dorsal']]
    idx_vent = [int(x) for x in context['idx_motor_ventral']]

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -40.0, dtype=np.float64)
    beta = np.full(n, 0.2, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, np.int8(1)).astype(np.int8)

    reserved_list = []
    for i in range(n):
        if bool(input_mask[i]):
            reserved_list.append(i)
    for grp in [idx_fwd, idx_bwd, idx_dors, idx_vent]:
        for i in grp:
            reserved_list.append(i)
    reserved = set(reserved_list)

    pool_exc = []
    pool_inh = []
    pool_sel = []
    for i in range(n):
        if i not in reserved:
            fs = int(fixed_signs[i])
            if fs == 1:
                pool_exc.append(i)
            elif fs == -1:
                pool_inh.append(i)
            else:
                pool_sel.append(i)

    ptrs = {'exc': 0, 'inh': 0, 'sel': 0}
    edges = {}

    def set_cell(idx, tm, el, th, bt, bs, ig=0.0):
        tau_m[idx] = float(tm)
        e_leak[idx] = float(el)
        theta[idx] = float(th)
        beta[idx] = float(bt)
        bias[idx] = float(bs)
        input_gain[idx] = float(ig)

    def alloc_exc(tm, el, th, bt, bs):
        if ptrs['exc'] < len(pool_exc):
            idx = pool_exc[ptrs['exc']]
            ptrs['exc'] = ptrs['exc'] + 1
        else:
            idx = pool_sel[ptrs['sel']]
            ptrs['sel'] = ptrs['sel'] + 1
        signs[idx] = np.int8(1)
        set_cell(idx, tm, el, th, bt, bs, 0.0)
        return idx

    def alloc_inh(tm, el, th, bt, bs):
        if ptrs['inh'] < len(pool_inh):
            idx = pool_inh[ptrs['inh']]
            ptrs['inh'] = ptrs['inh'] + 1
        else:
            idx = pool_sel[ptrs['sel']]
            ptrs['sel'] = ptrs['sel'] + 1
        signs[idx] = np.int8(-1)
        set_cell(idx, tm, el, th, bt, bs, 0.0)
        return idx

    def add_chem(src, dst, w):
        s_idx = int(src)
        d_idx = int(dst)
        if s_idx != d_idx and w > 0.0:
            key = (s_idx, d_idx)
            prev = edges[key] if key in edges else 0.0
            edges[key] = min(50.0, prev + float(w))

    # 1. Sensory neurons
    asel = idx_salt[0]
    aser = idx_salt[1]
    salt_el = -65.0
    salt_th = -46.0
    salt_bt = 0.12
    salt_ig = 60.0
    set_cell(asel, 120.0, salt_el, salt_th, salt_bt, 0.0, salt_ig)
    set_cell(aser, 120.0, salt_el, salt_th, salt_bt, 0.0, salt_ig)

    awcl = idx_cue[0]
    awcr = idx_cue[1]
    awal = idx_cue_b[0]
    awar = idx_cue_b[1]
    for c_idx in [awcl, awcr, awal, awar]:
        set_cell(c_idx, 40.0, -70.0, -40.0, 0.4, 0.0, 60.0)

    for t_idx in idx_ant:
        set_cell(t_idx, 20.0, -70.0, -45.0, 0.4, 0.0, 60.0)
    for t_idx in idx_post:
        set_cell(t_idx, 20.0, -70.0, -45.0, 0.4, 0.0, 60.0)

    # 2. Tonic inhibitory reference (constant s ~ 1.0)
    tonic_inh = alloc_inh(20.0, -35.0, -60.0, 0.4, 15.0)

    # 3. Touch front-ends
    ant_sens = alloc_exc(25.0, -70.0, -42.0, 0.5, -5.0)
    ant_sens_i = alloc_inh(20.0, -70.0, -42.0, 0.5, -5.0)
    post_sens = alloc_exc(25.0, -70.0, -42.0, 0.5, -5.0)
    post_rst_i = alloc_inh(25.0, -70.0, -42.0, 0.5, -5.0)

    w_ant = 4.5 / float(max(1, len(idx_ant)))
    for t_idx in idx_ant:
        add_chem(t_idx, ant_sens, w_ant)
    add_chem(ant_sens, ant_sens_i, 5.0)

    w_post = 4.5 / float(max(1, len(idx_post)))
    for t_idx in idx_post:
        add_chem(t_idx, post_sens, w_post)
    add_chem(post_sens, post_rst_i, 4.0)

    # 4. Bistable latches: Cue A (HIGH, LOW), Cue B (SWAP), and F5 Burst
    def make_latch():
        la = alloc_exc(100.0, -70.0, -42.0, 0.4, -5.0)
        lb = alloc_exc(100.0, -70.0, -42.0, 0.4, -5.0)
        add_chem(la, lb, 4.0)
        add_chem(lb, la, 4.0)
        return (la, lb)

    l_high_a, l_high_b = make_latch()
    add_chem(awcl, l_high_a, 4.0)
    add_chem(awcl, l_high_b, 4.0)

    l_low_a, l_low_b = make_latch()
    add_chem(awcr, l_low_a, 4.0)
    add_chem(awcr, l_low_b, 4.0)

    l_swap_a, l_swap_b = make_latch()
    add_chem(awar, l_swap_a, 4.0)
    add_chem(awar, l_swap_b, 4.0)
    keep_rst_i = alloc_inh(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(awal, keep_rst_i, 4.0)
    add_chem(keep_rst_i, l_swap_a, 15.0)
    add_chem(keep_rst_i, l_swap_b, 15.0)

    l_burst_a, l_burst_b = make_latch()
    add_chem(post_rst_i, l_burst_a, 15.0)
    add_chem(post_rst_i, l_burst_b, 15.0)

    # 5. F5 multi-tap anterior burst detector (gap-and-retrigger coincidence)
    prev_ant = alloc_exc(250.0, -70.0, -58.0, 0.5, -5.0)
    add_chem(ant_sens, prev_ant, 5.0)

    gap1 = alloc_exc(25.0, -70.0, -42.0, 0.5, -5.0)
    add_chem(prev_ant, gap1, 4.0)
    add_chem(ant_sens_i, gap1, 20.0)

    gap1_hold = alloc_exc(250.0, -70.0, -50.0, 0.5, -5.0)
    add_chem(gap1, gap1_hold, 5.0)

    gap1_hold_i = alloc_inh(25.0, -70.0, -42.0, 0.5, -5.0)
    add_chem(gap1_hold, gap1_hold_i, 4.0)

    not_gap1_hold_i = alloc_inh(25.0, -35.0, -42.0, 0.4, 15.0)
    add_chem(gap1_hold_i, not_gap1_hold_i, 10.0)

    burst_set = alloc_exc(30.0, -70.0, -42.0, 0.5, -5.0)
    add_chem(ant_sens, burst_set, 4.0)
    add_chem(not_gap1_hold_i, burst_set, 15.0)
    add_chem(burst_set, l_burst_a, 4.0)
    add_chem(burst_set, l_burst_b, 4.0)

    # 6. Cue-B 2x2 touch router (KEEP vs SWAP) and escape pulse stretchers
    swap_i = alloc_inh(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(l_swap_a, swap_i, 4.0)

    not_swap_i = alloc_inh(25.0, -35.0, -42.0, 0.4, 15.0)
    add_chem(swap_i, not_swap_i, 10.0)

    ant_keep = alloc_exc(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(ant_sens, ant_keep, 4.0)
    add_chem(swap_i, ant_keep, 15.0)

    post_keep = alloc_exc(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(post_sens, post_keep, 4.0)
    add_chem(swap_i, post_keep, 15.0)

    ant_swap = alloc_exc(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(ant_sens, ant_swap, 4.0)
    add_chem(not_swap_i, ant_swap, 15.0)

    post_swap = alloc_exc(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(post_sens, post_swap, 4.0)
    add_chem(not_swap_i, post_swap, 15.0)

    rev_hold = alloc_exc(250.0, -70.0, -55.0, 0.5, -5.0)
    add_chem(ant_keep, rev_hold, 6.0)
    add_chem(post_swap, rev_hold, 6.0)

    rev_hold_i = alloc_inh(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(rev_hold, rev_hold_i, 4.0)

    acc_hold = alloc_exc(250.0, -70.0, -64.0, 0.5, -5.0)
    add_chem(post_keep, acc_hold, 6.0)
    add_chem(ant_swap, acc_hold, 6.0)

    # 7. Effective navigation mode logic: PEAK (no cue), HIGH (0.80), LOW (0.20)
    high_i = alloc_inh(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(l_high_a, high_i, 4.0)

    low_i = alloc_inh(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(l_low_a, low_i, 4.0)

    burst_i = alloc_inh(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(l_burst_a, burst_i, 4.0)

    eff_peak = alloc_exc(25.0, -35.0, -42.0, 0.4, 15.0)
    add_chem(high_i, eff_peak, 10.0)
    add_chem(low_i, eff_peak, 10.0)

    eff_high = alloc_exc(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(l_high_a, eff_high, 4.0)
    add_chem(burst_i, eff_high, 15.0)

    eff_low = alloc_exc(25.0, -70.0, -42.0, 0.4, -5.0)
    add_chem(l_low_a, eff_low, 4.0)
    add_chem(l_burst_a, eff_low, 4.0)

    # 8. Standard chemotaxis comparator (PEAK mode, cancels rectified sensory noise)
    l_inh = alloc_inh(80.0, -75.0, -48.0, 0.10, -5.0)
    add_chem(asel, l_inh, 1.5)

    r_exc = alloc_exc(80.0, -75.0, -48.0, 0.10, -5.0)
    add_chem(aser, r_exc, 1.5)

    cmp_peak = alloc_exc(250.0, -40.0, -40.0, 0.50, 10.5)
    add_chem(r_exc, cmp_peak, 3.0)
    add_chem(l_inh, cmp_peak, 3.0)

    gate_peak = alloc_exc(60.0, -70.0, -30.0, 0.15, -5.0)
    add_chem(cmp_peak, gate_peak, 4.0)
    add_chem(high_i, gate_peak, 20.0)
    add_chem(low_i, gate_peak, 20.0)

    # 9. Four-quadrant set-point PD controllers for HIGH (0.80) and LOW (0.20)
    # Output is ON iff mode_exc is ON and sensor input < x_thresh.
    def make_salt_det(sensor, mode_exc, x_thresh, w_s):
        v_s = salt_el + salt_ig * float(x_thresh)
        s_th = 1.0 / (1.0 + math.exp(-salt_bt * (v_s - salt_th)))
        w_t = float(w_s) * s_th - 1.25
        det_i = alloc_inh(250.0, -75.0, -40.0, 0.80, -15.0)
        add_chem(sensor, det_i, w_s)
        add_chem(tonic_inh, det_i, w_t)
        out = alloc_exc(250.0, -70.0, -42.6923, 0.60, -5.0)
        add_chem(mode_exc, out, 6.0)
        add_chem(det_i, out, 12.0)
        return out

    # HIGH (c = 0.80): dorsal when ASEL < 0.160 (c<0.80 & not climbing), ventral when ASER < 0.041 (c>0.795 & not descending)
    high_dors = make_salt_det(asel, eff_high, 0.160, 25.0)
    high_vent = make_salt_det(aser, eff_high, 0.041, 50.0)

    # LOW (c = 0.20): ventral when ASER < 0.160 (c>0.20 & not descending), dorsal when ASEL < 0.040 (c<0.20 & not climbing)
    low_vent = make_salt_det(aser, eff_low, 0.160, 25.0)
    low_dors = make_salt_det(asel, eff_low, 0.040, 50.0)

    # 10. Motor neurons
    set_fwd = set(idx_fwd)
    set_steer = set(idx_dors + idx_vent)
    overlap_fs = set([i for i in idx_fwd if i in set_steer])

    for m_idx in idx_fwd:
        set_cell(m_idx, 40.0, -50.0, -40.0, 0.16, 15.0, 0.0)
        add_chem(eff_peak, m_idx, 0.60)
        add_chem(acc_hold, m_idx, 4.0)
        add_chem(rev_hold_i, m_idx, 15.0)

    for m_idx in idx_bwd:
        set_cell(m_idx, 40.0, -70.0, -40.0, 0.30, -5.0, 0.0)
        add_chem(rev_hold, m_idx, 4.0)

    if len(overlap_fs) == 0:
        for m_idx in idx_dors:
            set_cell(m_idx, 40.0, -70.0, -26.0, 0.20, -5.0, 0.0)
            add_chem(gate_peak, m_idx, 4.0)
            add_chem(high_dors, m_idx, 4.0)
            add_chem(low_dors, m_idx, 4.0)
        for m_idx in idx_vent:
            set_cell(m_idx, 40.0, -70.0, -26.0, 0.20, -5.0, 0.0)
            add_chem(high_vent, m_idx, 4.0)
            add_chem(low_vent, m_idx, 4.0)
    else:
        dors_cmd_i = alloc_inh(40.0, -70.0, -26.0, 0.20, -5.0)
        add_chem(gate_peak, dors_cmd_i, 4.0)
        add_chem(high_dors, dors_cmd_i, 4.0)
        add_chem(low_dors, dors_cmd_i, 4.0)
        vent_cmd_i = alloc_inh(40.0, -70.0, -26.0, 0.20, -5.0)
        add_chem(high_vent, vent_cmd_i, 4.0)
        add_chem(low_vent, vent_cmd_i, 4.0)
        for m_idx in idx_dors:
            if m_idx not in set_fwd:
                set_cell(m_idx, 40.0, -50.0, -40.0, 0.16, 15.0, 0.0)
            add_chem(gate_peak, m_idx, 3.0)
            add_chem(high_dors, m_idx, 3.0)
            add_chem(low_dors, m_idx, 3.0)
            add_chem(vent_cmd_i, m_idx, 3.0)
        for m_idx in idx_vent:
            if m_idx not in set_fwd:
                set_cell(m_idx, 40.0, -50.0, -40.0, 0.16, 15.0, 0.0)
            add_chem(high_vent, m_idx, 3.0)
            add_chem(low_vent, m_idx, 3.0)
            add_chem(dors_cmd_i, m_idx, 3.0)

    input_gain = np.where(input_mask, input_gain, 0.0).astype(np.float64)

    chem_src = []
    chem_dst = []
    chem_w = []
    for key, w in sorted(edges.items()):
        chem_src.append(key[0])
        chem_dst.append(key[1])
        chem_w.append(w)

    return {
        'parameters': {
            'tau_m': np.clip(tau_m, 20.0, 250.0).astype(np.float64),
            'e_leak': np.clip(e_leak, -75.0, -35.0).astype(np.float64),
            'theta': np.clip(theta, -65.0, -15.0).astype(np.float64),
            'beta': np.clip(beta, 0.05, 0.8).astype(np.float64),
            'input_gain': np.clip(input_gain, 0.0, 60.0).astype(np.float64),
            'bias': np.clip(bias, -15.0, 15.0).astype(np.float64),
        },
        'signs': signs.astype(np.int8),
        'chem_sources': np.asarray(chem_src, dtype=np.int32),
        'chem_destinations': np.asarray(chem_dst, dtype=np.int32),
        'chem_weights': np.asarray(chem_w, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
    }
