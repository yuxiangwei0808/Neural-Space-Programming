def build(context):
    n = int(context["n"])
    fixed_signs = np.asarray(context["fixed_signs"], dtype=np.int8)
    raw_mask = np.asarray(context["input_mask"])
    if len(raw_mask) == n:
        in_mask_bool = raw_mask.astype(np.bool_)
    else:
        in_mask_bool = np.zeros(n, dtype=np.bool_)
        for idx in raw_mask:
            in_mask_bool[int(idx)] = True

    idx_salt = [int(x) for x in context["idx_salt"]]
    idx_ant = [int(x) for x in context["idx_ant_touch"]]
    idx_post = [int(x) for x in context["idx_post_touch"]]
    idx_pd = [int(x) for x in context["idx_proprio_dorsal"]]
    idx_pv = [int(x) for x in context["idx_proprio_ventral"]]
    idx_cue = [int(x) for x in context["idx_cue"]]
    idx_cue_b = [int(x) for x in context["idx_cue_b"]]
    idx_fwd = [int(x) for x in context["idx_motor_fwd"]]
    idx_bwd = [int(x) for x in context["idx_motor_bwd"]]
    idx_dor = [int(x) for x in context["idx_motor_dorsal"]]
    idx_ven = [int(x) for x in context["idx_motor_ventral"]]

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -45.0, dtype=np.float64)
    beta = np.full(n, 0.25, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        if int(fixed_signs[i]) != 0:
            signs[i] = int(fixed_signs[i])

    reserved_list = []
    for i in range(n):
        if bool(in_mask_bool[i]):
            reserved_list.append(i)
    for group in (idx_salt, idx_ant, idx_post, idx_pd, idx_pv, idx_cue, idx_cue_b, idx_fwd, idx_bwd, idx_dor, idx_ven):
        for x in group:
            reserved_list.append(x)
    reserved = set(reserved_list)

    fixed_exc = []
    fixed_inh = []
    selectable = []
    for i in range(n):
        if i not in reserved:
            fs = int(fixed_signs[i])
            if fs == 1:
                fixed_exc.append(i)
            elif fs == -1:
                fixed_inh.append(i)
            else:
                selectable.append(i)

    split_idx = min(50, len(selectable))
    inh_free = fixed_inh + selectable[:split_idx]
    exc_free = fixed_exc + selectable[split_idx:]
    ptrs = {"exc": 0, "inh": 0}
    edge_map = {}

    def set_params(idx, tau, el, th, be, bi, ig):
        tau_m[idx] = float(tau)
        e_leak[idx] = float(el)
        theta[idx] = float(th)
        beta[idx] = float(be)
        bias[idx] = float(bi)
        input_gain[idx] = float(ig)

    def alloc_exc(tau, el, th, be, bi):
        p = ptrs["exc"]
        idx = exc_free[p]
        ptrs["exc"] = p + 1
        signs[idx] = 1
        set_params(idx, tau, el, th, be, bi, 0.0)
        return idx

    def alloc_inh(tau, el, th, be, bi):
        p = ptrs["inh"]
        idx = inh_free[p]
        ptrs["inh"] = p + 1
        signs[idx] = -1
        set_params(idx, tau, el, th, be, bi, 0.0)
        return idx

    def add_edge(src, dst, w):
        s_i = int(src)
        d_i = int(dst)
        wf = float(w)
        if s_i == d_i or wf <= 0.0:
            return
        key = (s_i, d_i)
        prev = edge_map.get(key, 0.0)
        edge_map[key] = min(50.0, prev + wf)

    def ensure_exc(src):
        if int(fixed_signs[src]) == 0:
            signs[src] = 1
        if int(signs[src]) == 1:
            return src
        buf_i = alloc_inh(20.0, -35.0, -45.0, 0.7, 10.0)
        add_edge(src, buf_i, 3.0)
        buf_e = alloc_exc(20.0, -35.0, -45.0, 0.7, 10.0)
        add_edge(buf_i, buf_e, 3.0)
        return buf_e

    def make_latch(tau_lat):
        la = alloc_exc(tau_lat, -75.0, -45.0, 0.6, -10.0)
        lb = alloc_exc(tau_lat, -75.0, -45.0, 0.6, -10.0)
        add_edge(la, lb, 2.5)
        add_edge(lb, la, 2.5)
        linh = alloc_inh(35.0, -75.0, -45.0, 0.7, -10.0)
        add_edge(la, linh, 2.5)
        return la, lb, linh

    # 1. Sensory neurons
    asel_raw = idx_salt[0]
    aser_raw = idx_salt[1]
    set_params(asel_raw, 200.0, -75.0, -52.0, 0.20, 15.0, 60.0)
    set_params(aser_raw, 200.0, -75.0, -52.0, 0.20, 15.0, 60.0)
    asel = ensure_exc(asel_raw)
    aser = ensure_exc(aser_raw)

    ant_exc = []
    for x in idx_ant:
        set_params(x, 25.0, -75.0, -50.0, 0.6, -10.0, 60.0)
        ant_exc.append(ensure_exc(x))
    post_exc = []
    for x in idx_post:
        set_params(x, 25.0, -75.0, -50.0, 0.6, -10.0, 60.0)
        post_exc.append(ensure_exc(x))

    awcl_raw = idx_cue[0]
    awcr_raw = idx_cue[1]
    set_params(awcl_raw, 50.0, -75.0, -45.0, 0.6, -10.0, 60.0)
    set_params(awcr_raw, 50.0, -75.0, -45.0, 0.6, -10.0, 60.0)
    awcl = ensure_exc(awcl_raw)
    awcr = ensure_exc(awcr_raw)

    awal_raw = idx_cue_b[0]
    awar_raw = idx_cue_b[1]
    set_params(awal_raw, 50.0, -75.0, -45.0, 0.6, -10.0, 60.0)
    set_params(awar_raw, 50.0, -75.0, -45.0, 0.6, -10.0, 60.0)
    awal = ensure_exc(awal_raw)
    awar = ensure_exc(awar_raw)

    for x in idx_pd:
        input_gain[x] = 0.0
    for x in idx_pv:
        input_gain[x] = 0.0

    # 2. Memory latches: Cue A (HIGH, LOW), Cue B (SWAP), and F5 Burst
    m_high_a, m_high_b, m_high_inh = make_latch(100.0)
    add_edge(awcl, m_high_a, 2.5)
    add_edge(awcl, m_high_b, 2.5)

    m_low_a, m_low_b, m_low_inh = make_latch(100.0)
    add_edge(awcr, m_low_a, 2.5)
    add_edge(awcr, m_low_b, 2.5)

    m_swap_a, m_swap_b, m_swap_inh = make_latch(100.0)
    add_edge(awar, m_swap_a, 2.5)
    add_edge(awar, m_swap_b, 2.5)
    awal_inh = alloc_inh(35.0, -75.0, -45.0, 0.7, -10.0)
    add_edge(awal, awal_inh, 2.5)
    add_edge(awal_inh, m_swap_a, 6.0)
    add_edge(awal_inh, m_swap_b, 6.0)

    m_burst_a, m_burst_b, m_burst_inh = make_latch(80.0)

    eff_high = alloc_exc(40.0, -75.0, -40.0, 0.7, -10.0)
    add_edge(m_high_a, eff_high, 2.0)
    add_edge(m_burst_inh, eff_high, 4.0)

    eff_low = alloc_exc(40.0, -75.0, -45.0, 0.7, -10.0)
    add_edge(m_low_a, eff_low, 2.0)
    add_edge(m_burst_a, eff_low, 2.0)

    eff_peak = alloc_exc(40.0, -35.0, -45.0, 0.7, 10.0)
    add_edge(m_high_inh, eff_peak, 3.0)
    add_edge(m_low_inh, eff_peak, 3.0)

    has_cue_inh = alloc_inh(40.0, -75.0, -45.0, 0.7, -10.0)
    add_edge(m_high_a, has_cue_inh, 2.0)
    add_edge(m_low_a, has_cue_inh, 2.0)

    # 3. Touch binarizers, F5 3-tap burst detector, and Cue-B escape routing
    ant_bin = alloc_exc(25.0, -75.0, -45.0, 0.7, -10.0)
    ant_bin_inh = alloc_inh(25.0, -75.0, -45.0, 0.7, -10.0)
    w_ant = 3.0 / max(1, len(ant_exc))
    for x in ant_exc:
        add_edge(x, ant_bin, w_ant)
        add_edge(x, ant_bin_inh, w_ant)

    post_bin = alloc_exc(25.0, -75.0, -45.0, 0.7, -10.0)
    post_bin_inh = alloc_inh(25.0, -75.0, -45.0, 0.7, -10.0)
    w_post = 3.0 / max(1, len(post_exc))
    for x in post_exc:
        add_edge(x, post_bin, w_post)
        add_edge(x, post_bin_inh, w_post)

    # F5 burst detector: 11-stage delay line (~0.85 s onset) + coincidence with ant_bin
    bd_chain = []
    for k in range(11):
        bd_k = alloc_exc(250.0, -65.0, -56.5, 0.7, 0.0)
        if k == 0:
            add_edge(ant_bin, bd_k, 0.55)
        else:
            add_edge(bd_chain[k - 1], bd_k, 0.55)
        bd_chain.append(bd_k)

    burst_and = alloc_exc(25.0, -75.0, -37.5, 0.7, -15.0)
    add_edge(ant_bin, burst_and, 1.0)
    add_edge(bd_chain[10], burst_and, 1.0)
    add_edge(burst_and, m_burst_a, 2.5)
    add_edge(burst_and, m_burst_b, 2.5)

    # Posterior touch resets F5 burst latch
    add_edge(post_bin_inh, m_burst_a, 6.0)
    add_edge(post_bin_inh, m_burst_b, 6.0)

    # Cue-B touch-to-escape mux
    r_ant_keep = alloc_exc(25.0, -75.0, -40.0, 0.7, -10.0)
    add_edge(ant_bin, r_ant_keep, 2.0)
    add_edge(m_swap_inh, r_ant_keep, 4.0)

    r_post_swap = alloc_exc(25.0, -75.0, -37.5, 0.7, -15.0)
    add_edge(post_bin, r_post_swap, 1.0)
    add_edge(m_swap_a, r_post_swap, 1.0)

    r_post_keep = alloc_exc(25.0, -75.0, -40.0, 0.7, -10.0)
    add_edge(post_bin, r_post_keep, 2.0)
    add_edge(m_swap_inh, r_post_keep, 4.0)

    r_ant_swap = alloc_exc(25.0, -75.0, -37.5, 0.7, -15.0)
    add_edge(ant_bin, r_ant_swap, 1.0)
    add_edge(m_swap_a, r_ant_swap, 1.0)

    # Reversal (~1.0 s pulse stretcher) and Acceleration (~1.0 s pulse stretcher)
    rev_trig = alloc_exc(25.0, -75.0, -45.0, 0.7, -10.0)
    add_edge(r_ant_keep, rev_trig, 2.0)
    add_edge(r_post_swap, rev_trig, 2.0)
    rev_s = [rev_trig]
    for k in range(2):
        rs = alloc_exc(250.0, -65.0, -56.5, 0.7, 0.0)
        add_edge(rev_s[k], rs, 0.55)
        rev_s.append(rs)
    rev_cmd = alloc_exc(30.0, -75.0, -45.0, 0.7, -10.0)
    rev_cmd_inh = alloc_inh(30.0, -75.0, -45.0, 0.7, -10.0)
    for rs in rev_s:
        add_edge(rs, rev_cmd, 2.0)
        add_edge(rs, rev_cmd_inh, 2.0)

    acc_trig = alloc_exc(25.0, -75.0, -45.0, 0.7, -10.0)
    add_edge(r_post_keep, acc_trig, 2.0)
    add_edge(r_ant_swap, acc_trig, 2.0)
    acc_s = [acc_trig]
    for k in range(2):
        as_k = alloc_exc(250.0, -65.0, -56.5, 0.7, 0.0)
        add_edge(acc_s[k], as_k, 0.55)
        acc_s.append(as_k)
    acc_cmd = alloc_exc(30.0, -75.0, -45.0, 0.7, -10.0)
    for as_k in acc_s:
        add_edge(as_k, acc_cmd, 2.0)

    # 4. Autonomous 7-stage inhibitory ring CPG (T ~ 1.68 s) + exact 51.4 deg ring-tap demodulator
    ring = []
    for k in range(7):
        if k == 0:
            rk = alloc_inh(250.0, -55.0, -52.36, 0.8, 15.0)
        else:
            rk = alloc_inh(250.0, -40.0, -52.36, 0.8, 0.0)
        ring.append(rk)
    for k in range(7):
        add_edge(ring[k], ring[(k + 1) % 7], 1.0)

    osc_d = alloc_exc(20.0, -40.0, -52.36, 0.8, 0.0)
    osc_d_inh = alloc_inh(20.0, -40.0, -52.36, 0.8, 0.0)
    add_edge(ring[0], osc_d, 1.0)
    add_edge(ring[0], osc_d_inh, 1.0)
    osc_v = alloc_exc(20.0, -40.0, -52.36, 0.8, 0.0)
    add_edge(osc_d_inh, osc_v, 1.0)

    # ring[2] lags ring[0] by 240.6 ms (51.4 deg), matching nose + dC + ASEL/ASER phase lag
    not_demod_v_inh = alloc_inh(20.0, -40.0, -52.36, 0.8, 0.0)
    add_edge(ring[2], not_demod_v_inh, 1.0)
    not_demod_d_inh = alloc_inh(20.0, -40.0, -52.36, 0.8, 0.0)
    add_edge(not_demod_v_inh, not_demod_d_inh, 1.0)

    # 5. True-hysteresis concentration comparators ([0.79, 0.81] for HIGH, [0.19, 0.21] for LOW)
    s_038 = 1.0 / (1.0 + math.exp(-0.20 * (-60.0 + 60.0 * 0.038 + 52.0)))
    s_158 = 1.0 / (1.0 + math.exp(-0.20 * (-60.0 + 60.0 * 0.158 + 52.0)))
    w_038 = 1.0 / s_038
    w_158 = 1.0 / s_158

    r_gt_038 = alloc_inh(250.0, -75.0, -45.0, 0.8, -15.0)
    add_edge(aser, r_gt_038, w_038)
    l_gt_158 = alloc_inh(250.0, -75.0, -45.0, 0.8, -15.0)
    add_edge(asel, l_gt_158, w_158)
    l_gt_038 = alloc_inh(250.0, -75.0, -45.0, 0.8, -15.0)
    add_edge(asel, l_gt_038, w_038)
    r_gt_158 = alloc_inh(250.0, -75.0, -45.0, 0.8, -15.0)
    add_edge(aser, r_gt_158, w_158)

    trig_up_hi = alloc_exc(60.0, -75.0, -45.56, 0.8, -10.0)
    add_edge(eff_high, trig_up_hi, 2.0)
    add_edge(l_gt_158, trig_up_hi, 3.0)

    trig_dn_hi = alloc_inh(60.0, -75.0, -45.56, 0.8, -10.0)
    add_edge(eff_high, trig_dn_hi, 2.0)
    add_edge(r_gt_038, trig_dn_hi, 3.0)

    trig_up_lo = alloc_exc(60.0, -75.0, -45.56, 0.8, -10.0)
    add_edge(eff_low, trig_up_lo, 2.0)
    add_edge(l_gt_038, trig_up_lo, 3.0)

    trig_dn_lo = alloc_inh(60.0, -75.0, -45.56, 0.8, -10.0)
    add_edge(eff_low, trig_dn_lo, 2.0)
    add_edge(r_gt_158, trig_dn_lo, 3.0)

    dir_a, dir_b, dir_inh = make_latch(60.0)
    for tr in (trig_up_hi, trig_up_lo):
        add_edge(tr, dir_a, 2.5)
        add_edge(tr, dir_b, 2.5)
    add_edge(eff_peak, dir_a, 3.0)
    add_edge(eff_peak, dir_b, 3.0)
    for tr in (trig_dn_hi, trig_dn_lo):
        add_edge(tr, dir_a, 6.0)
        add_edge(tr, dir_b, 6.0)

    not_dir_inh = alloc_inh(25.0, -35.0, -45.0, 0.7, 10.0)
    add_edge(dir_inh, not_dir_inh, 3.0)

    # 6. Klinotaxis 8-way gated demodulators + push-pull steering integrators
    steer_d = alloc_exc(250.0, -70.0, -45.0, 0.20, 0.0)
    steer_d_inh = alloc_inh(250.0, -70.0, -45.0, 0.20, 0.0)
    steer_v = alloc_exc(250.0, -70.0, -45.0, 0.20, 0.0)
    steer_v_inh = alloc_inh(250.0, -70.0, -45.0, 0.20, 0.0)

    klino_specs = [
        (asel, not_dir_inh, not_demod_d_inh, steer_d, steer_d_inh),
        (asel, not_dir_inh, not_demod_v_inh, steer_v, steer_v_inh),
        (aser, not_dir_inh, not_demod_d_inh, steer_v, steer_v_inh),
        (aser, not_dir_inh, not_demod_v_inh, steer_d, steer_d_inh),
        (asel, dir_inh, not_demod_d_inh, steer_v, steer_v_inh),
        (asel, dir_inh, not_demod_v_inh, steer_d, steer_d_inh),
        (aser, dir_inh, not_demod_d_inh, steer_d, steer_d_inh),
        (aser, dir_inh, not_demod_v_inh, steer_v, steer_v_inh),
    ]
    for sig, dgate, pgate, sd_out, si_out in klino_specs:
        kn = alloc_exc(30.0, -75.0, -36.0, 0.25, 0.0)
        add_edge(sig, kn, 1.5)
        add_edge(dgate, kn, 15.0)
        add_edge(pgate, kn, 15.0)
        add_edge(kn, sd_out, 1.5)
        add_edge(kn, si_out, 1.5)

    # 7. Sustained wrong-way pirouette (strictly above tonic max u=0.20 -> u>0.226, sustained >=0.76 s)
    w_ww = 1.0 / 0.76
    ww_r_det = alloc_exc(40.0, -75.0, -45.0, 0.8, -15.0)
    add_edge(aser, ww_r_det, w_ww)
    add_edge(not_dir_inh, ww_r_det, 10.0)

    ww_l_det = alloc_exc(40.0, -75.0, -45.0, 0.8, -15.0)
    add_edge(asel, ww_l_det, w_ww)
    add_edge(dir_inh, ww_l_det, 10.0)

    ww_or = alloc_exc(30.0, -75.0, -45.0, 0.7, -10.0)
    add_edge(ww_r_det, ww_or, 2.0)
    add_edge(ww_l_det, ww_or, 2.0)

    ww_chain = []
    for k in range(4):
        wk = alloc_exc(250.0, -65.0, -49.0, 0.7, 0.0)
        if k == 0:
            add_edge(ww_or, wk, 0.55)
        else:
            add_edge(ww_chain[k - 1], wk, 0.55)
        ww_chain.append(wk)

    pir_exc = alloc_exc(40.0, -75.0, -45.0, 0.7, -10.0)
    pir_inh = alloc_inh(40.0, -75.0, -45.0, 0.7, -10.0)
    add_edge(ww_chain[3], pir_exc, 2.0)
    add_edge(ww_chain[3], pir_inh, 2.0)

    # 8. Motor outputs
    fwd_bwd_set = set(idx_fwd + idx_bwd)
    for x in idx_fwd:
        set_params(x, 40.0, -45.0, -36.5, 0.30, 15.0, 0.0)
        add_edge(has_cue_inh, x, 0.08)
        add_edge(acc_cmd, x, 2.0)
        add_edge(rev_cmd_inh, x, 5.0)

    for x in idx_bwd:
        set_params(x, 40.0, -75.0, -45.0, 0.30, -10.0, 0.0)
        add_edge(rev_cmd, x, 3.0)

    for x in idx_dor:
        if x not in fwd_bwd_set:
            set_params(x, 30.0, -65.0, -40.0, 0.18, 0.0, 0.0)
        add_edge(osc_d, x, 0.65)
        add_edge(steer_d, x, 1.20)
        add_edge(steer_v_inh, x, 1.20)
        add_edge(pir_exc, x, 5.0)

    for x in idx_ven:
        if x not in fwd_bwd_set:
            set_params(x, 30.0, -65.0, -40.0, 0.18, 0.0, 0.0)
        add_edge(osc_v, x, 0.65)
        add_edge(steer_v, x, 1.20)
        add_edge(steer_d_inh, x, 1.20)
        add_edge(pir_inh, x, 5.0)

    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.8)
    bias = np.clip(bias, -15.0, 15.0)
    input_gain = np.where(in_mask_bool, np.clip(input_gain, 0.0, 60.0), 0.0)

    chem_sources = []
    chem_destinations = []
    chem_weights = []
    for key in sorted(edge_map.keys()):
        w = edge_map[key]
        if w > 0.0:
            chem_sources.append(key[0])
            chem_destinations.append(key[1])
            chem_weights.append(min(50.0, float(w)))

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
        "chem_sources": np.array(chem_sources, dtype=np.int32),
        "chem_destinations": np.array(chem_destinations, dtype=np.int32),
        "chem_weights": np.array(chem_weights, dtype=np.float64),
        "gap_u": np.zeros(0, dtype=np.int32),
        "gap_v": np.zeros(0, dtype=np.int32),
        "gap_weights": np.zeros(0, dtype=np.float64),
    }
