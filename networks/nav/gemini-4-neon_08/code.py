def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(i) for i in context['idx_salt']]
    idx_ant = [int(i) for i in context['idx_ant_touch']]
    idx_post = [int(i) for i in context['idx_post_touch']]
    idx_pd = [int(i) for i in context['idx_proprio_dorsal']]
    idx_pv = [int(i) for i in context['idx_proprio_ventral']]
    idx_cue = [int(i) for i in context['idx_cue']]
    idx_cue_b = [int(i) for i in context['idx_cue_b']]
    idx_mfwd = [int(i) for i in context['idx_motor_fwd']]
    idx_mbwd = [int(i) for i in context['idx_motor_bwd']]
    idx_mdor = [int(i) for i in context['idx_motor_dorsal']]
    idx_mven = [int(i) for i in context['idx_motor_ventral']]

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -20.0, dtype=np.float64)
    beta = np.full(n, 0.50, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed != 0, fixed, np.int8(1)).astype(np.int8)

    reserved = {}
    for idx in list(np.flatnonzero(input_mask)):
        reserved[int(idx)] = True
    for group in (idx_salt, idx_ant, idx_post, idx_pd, idx_pv, idx_cue, idx_cue_b, idx_mfwd, idx_mbwd, idx_mdor, idx_mven):
        for idx in group:
            reserved[int(idx)] = True

    free_exc = []
    free_inh = []
    free_sel = []
    for i in range(n):
        if not reserved.get(i, False):
            if fixed[i] > 0:
                free_exc.append(i)
            elif fixed[i] < 0:
                free_inh.append(i)
            else:
                free_sel.append(i)

    sel_split = min(len(free_sel), max(0, 72 - len(free_exc)))
    exc_avail = free_exc + free_sel[:sel_split]
    inh_avail = free_inh + free_sel[sel_split:]
    exc_ptr = [0]
    inh_ptr = [0]

    def alloc_exc(k):
        res = []
        for j in range(k):
            idx = exc_avail[exc_ptr[0]]
            exc_ptr[0] = exc_ptr[0] + 1
            if fixed[idx] == 0:
                signs[idx] = np.int8(1)
            res.append(idx)
        return res

    def alloc_inh(k):
        res = []
        for j in range(k):
            idx = inh_avail[inh_ptr[0]]
            inh_ptr[0] = inh_ptr[0] + 1
            if fixed[idx] == 0:
                signs[idx] = np.int8(-1)
            res.append(idx)
        return res

    def set_params(indices, tau, el, th, be, bi, ig=None):
        for idx in indices:
            tau_m[idx] = tau
            e_leak[idx] = el
            theta[idx] = th
            beta[idx] = be
            bias[idx] = bi
            if ig is not None:
                input_gain[idx] = ig

    chem_map = {}
    gap_map = {}

    def add_chem(srcs, dsts, w):
        wf = float(w)
        for s in srcs:
            for d in dsts:
                if s != d:
                    key = (s, d)
                    chem_map[key] = chem_map.get(key, 0.0) + wf

    def add_gap_clique(pool, g):
        gf = float(g)
        m = len(pool)
        for a in range(m):
            for b in range(a + 1, m):
                u = pool[a]
                v = pool[b]
                if u != v:
                    key = (u, v) if u < v else (v, u)
                    gap_map[key] = gap_map.get(key, 0.0) + gf

    def make_latch(k, tau, w_rec, g_gap):
        pool = alloc_exc(k)
        set_params(pool, tau, -70.0, -35.0, 0.50, 0.0)
        add_chem(pool, pool, w_rec)
        add_gap_clique(pool, g_gap)
        return pool

    # Sensory neurons
    asel = [idx_salt[0]]
    aser = [idx_salt[1]]
    awcl = [idx_cue[0]]
    awcr = [idx_cue[1]]
    awal = [idx_cue_b[0]]
    awar = [idx_cue_b[1]]

    set_params(awcl + awcr + awal + awar, 40.0, -70.0, -40.0, 0.50, 0.0, 60.0)
    set_params(idx_ant + idx_post, 25.0, -70.0, -42.0, 0.50, 0.0, 60.0)
    set_params(idx_pd + idx_pv, 50.0, -70.0, -25.0, 0.30, 0.0, 0.0)
    set_params(asel + aser, 110.0, -70.0, -63.0, 0.20, 0.0, 60.0)

    # Tonic inhibitory reference (s = 1.0)
    tonic_inh = alloc_inh(2)
    set_params(tonic_inh, 50.0, -35.0, -50.0, 0.50, 15.0)

    # Bistable memory latches
    mem_cue_a = make_latch(4, 80.0, 2.0, 2.0)
    mem_low = make_latch(4, 80.0, 2.0, 2.0)
    mem_burst = make_latch(4, 80.0, 2.0, 2.0)
    mem_swap = make_latch(4, 80.0, 2.0, 2.0)

    add_chem(awcl, mem_cue_a, 4.0)
    add_chem(awcr, mem_cue_a, 4.0)
    add_chem(awcr, mem_low, 4.0)
    add_chem(awar, mem_swap, 4.0)

    keep_inh = alloc_inh(2)
    set_params(keep_inh, 35.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(awal, keep_inh, 6.0)
    add_chem(keep_inh, mem_swap, 10.0)

    mem_cue_a_inh = alloc_inh(2)
    set_params(mem_cue_a_inh, 40.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(mem_cue_a, mem_cue_a_inh, 1.5)

    mem_swap_inh = alloc_inh(2)
    set_params(mem_swap_inh, 40.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(mem_swap, mem_swap_inh, 1.5)

    # Mutually exclusive navigation mode flags
    mode_peak = alloc_exc(2)
    set_params(mode_peak, 40.0, -40.0, -50.0, 0.50, 15.0)
    add_chem(mem_cue_a_inh, mode_peak, 12.0)
    add_gap_clique(mode_peak, 2.0)

    mode_peak_inh = alloc_inh(2)
    set_params(mode_peak_inh, 40.0, -40.0, -50.0, 0.50, 15.0)
    add_chem(mem_cue_a_inh, mode_peak_inh, 12.0)

    mode_low = alloc_exc(2)
    set_params(mode_low, 40.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(mem_low, mode_low, 1.5)
    add_chem(mem_burst, mode_low, 1.5)
    add_gap_clique(mode_low, 2.0)

    mode_low_inh = alloc_inh(2)
    set_params(mode_low_inh, 40.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(mem_low, mode_low_inh, 1.5)
    add_chem(mem_burst, mode_low_inh, 1.5)

    mode_high = alloc_exc(2)
    set_params(mode_high, 40.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(mem_cue_a, mode_high, 1.5)
    add_chem(mode_low_inh, mode_high, 15.0)
    add_gap_clique(mode_high, 2.0)

    mode_high_inh = alloc_inh(2)
    set_params(mode_high_inh, 40.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(mem_cue_a, mode_high_inh, 1.5)
    add_chem(mode_low_inh, mode_high_inh, 15.0)

    # Touch detectors
    ant_exc = alloc_exc(2)
    set_params(ant_exc, 20.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(idx_ant, ant_exc, 3.0)
    add_gap_clique(ant_exc, 2.0)

    ant_inh = alloc_inh(2)
    set_params(ant_inh, 55.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(idx_ant, ant_inh, 5.0)

    post_exc = alloc_exc(2)
    set_params(post_exc, 20.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(idx_post, post_exc, 4.5)
    add_gap_clique(post_exc, 2.0)

    post_inh = alloc_inh(2)
    set_params(post_inh, 25.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(idx_post, post_inh, 4.5)

    # Posterior touch resets burst memory only (preserves Cue-A memory)
    add_chem(post_inh, mem_burst, 10.0)

    # Burst detector (detects gap + subsequent anterior tap within ~0.5 s)
    arm_pool = alloc_exc(2)
    set_params(arm_pool, 250.0, -70.0, -48.0, 0.40, 0.0)
    add_chem(ant_exc, arm_pool, 5.0)
    add_gap_clique(arm_pool, 2.0)

    gap_gate = alloc_exc(2)
    set_params(gap_gate, 30.0, -70.0, -35.0, 0.50, 0.0)
    add_chem(arm_pool, gap_gate, 3.0)
    add_chem(ant_inh, gap_gate, 15.0)
    add_gap_clique(gap_gate, 2.0)

    gap_hold = alloc_exc(2)
    set_params(gap_hold, 250.0, -70.0, -48.0, 0.40, 0.0)
    add_chem(gap_gate, gap_hold, 5.0)
    add_gap_clique(gap_hold, 2.0)

    burst_trig = alloc_exc(2)
    set_params(burst_trig, 30.0, -70.0, -40.2, 0.80, -10.0)
    add_chem(gap_hold, burst_trig, 0.35)
    add_chem(ant_exc, burst_trig, 0.35)
    add_chem(mem_swap_inh, burst_trig, 10.0)
    add_gap_clique(burst_trig, 2.0)
    add_chem(burst_trig, mem_burst, 3.0)

    # Cue-B 2x2 touch router (KEEP vs SWAP)
    gate_ak = alloc_exc(2)
    set_params(gate_ak, 25.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(ant_exc, gate_ak, 3.0)
    add_chem(mem_swap_inh, gate_ak, 15.0)
    add_gap_clique(gate_ak, 2.0)

    gate_pk = alloc_exc(2)
    set_params(gate_pk, 25.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(post_exc, gate_pk, 3.0)
    add_chem(mem_swap_inh, gate_pk, 15.0)
    add_gap_clique(gate_pk, 2.0)

    gate_ps = alloc_exc(2)
    set_params(gate_ps, 25.0, -70.0, -40.2, 0.80, -10.0)
    add_chem(post_exc, gate_ps, 0.35)
    add_chem(mem_swap, gate_ps, 0.175)
    add_gap_clique(gate_ps, 2.0)

    gate_as = alloc_exc(2)
    set_params(gate_as, 25.0, -70.0, -40.2, 0.80, -10.0)
    add_chem(ant_exc, gate_as, 0.35)
    add_chem(mem_swap, gate_as, 0.175)
    add_gap_clique(gate_as, 2.0)

    # Escape pulse shapers (~0.72 s duration for 0.5 s touch)
    rev_cmd = alloc_exc(2)
    set_params(rev_cmd, 250.0, -70.0, -45.0, 0.45, 0.0)
    add_chem(gate_ak, rev_cmd, 5.0)
    add_chem(gate_ps, rev_cmd, 5.0)
    add_gap_clique(rev_cmd, 2.0)

    rev_inh = alloc_inh(2)
    set_params(rev_inh, 25.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(rev_cmd, rev_inh, 5.0)

    acc_cmd = alloc_exc(2)
    set_params(acc_cmd, 250.0, -70.0, -45.0, 0.45, 0.0)
    add_chem(gate_pk, acc_cmd, 5.0)
    add_chem(gate_as, acc_cmd, 5.0)
    add_gap_clique(acc_cmd, 2.0)

    # Hysteretic direction latch GO_DOWN (0 = climb UP, 1 = go DOWN)
    go_down = make_latch(4, 60.0, 2.0, 2.0)
    add_chem(mode_peak_inh, go_down, 10.0)

    go_down_inh = alloc_inh(2)
    set_params(go_down_inh, 35.0, -70.0, -40.0, 0.50, 0.0)
    add_chem(go_down, go_down_inh, 1.5)

    go_up_inh = alloc_inh(2)
    set_params(go_up_inh, 35.0, -40.0, -50.0, 0.50, 15.0)
    add_chem(go_down_inh, go_up_inh, 12.0)

    # Closed-form salt threshold comparator factory (output active when i_src < i_thresh)
    def make_below(src_pool, i_thresh, inh_gates, tau_out):
        s0 = 1.0 / (1.0 + math.exp(-0.20 * (float(i_thresh) - 7.0)))
        w_e = 50.0
        w_i = (2250.0 * s0 - 45.0) / 35.0
        cmp_inh = alloc_inh(1)
        set_params(cmp_inh, 30.0, -75.0, -45.0, 0.80, -15.0)
        add_chem(src_pool, cmp_inh, w_e)
        add_chem(tonic_inh, cmp_inh, 0.5 * w_i)
        out_exc = alloc_exc(2)
        set_params(out_exc, tau_out, -40.0, -52.5, 0.80, 15.0)
        add_chem(cmp_inh, out_exc, 2.0)
        for gate_inh in inh_gates:
            add_chem(gate_inh, out_exc, 15.0)
        add_gap_clique(out_exc, 2.0)
        return out_exc

    # Set-point boundary detectors for GO_DOWN (with +-0.01 hysteresis around 0.80 and 0.20)
    set_dn_high = make_below(aser, 2.28, [mode_low_inh, mode_peak_inh], 35.0)
    set_dn_low = make_below(aser, 9.48, [mode_high_inh, mode_peak_inh], 35.0)
    rst_dn_high = make_below(asel, 9.48, [mode_low_inh, mode_peak_inh], 35.0)
    rst_dn_low = make_below(asel, 2.28, [mode_high_inh, mode_peak_inh], 35.0)

    add_chem(set_dn_high, go_down, 0.65)
    add_chem(set_dn_low, go_down, 0.65)

    rst_dn_inh = alloc_inh(2)
    set_params(rst_dn_inh, 25.0, -70.0, -35.0, 0.50, 0.0)
    add_chem(rst_dn_high, rst_dn_inh, 1.0)
    add_chem(rst_dn_low, rst_dn_inh, 1.0)
    add_chem(rst_dn_inh, go_down, 4.0)

    # Chiral steering drivers
    turn_h_up = make_below(asel, 13.0, [mode_low_inh, mode_peak_inh, go_down_inh], 35.0)
    turn_h_dn = make_below(aser, 7.0, [mode_low_inh, mode_peak_inh, go_up_inh], 35.0)
    turn_l_dn = make_below(aser, 13.0, [mode_high_inh, mode_peak_inh, go_up_inh], 35.0)
    turn_l_up = make_below(asel, 7.0, [mode_high_inh, mode_peak_inh, go_down_inh], 35.0)

    # Peak chemotaxis comparator (standard chemotaxis assay, differential ASEL vs ASER)
    asel_inh = alloc_inh(1)
    set_params(asel_inh, 60.0, -70.0, -55.3, 0.20, 0.0)
    add_chem(asel, asel_inh, 5.0)
    add_chem(tonic_inh, asel_inh, 2.5)

    turn_peak = alloc_exc(2)
    set_params(turn_peak, 120.0, -40.0, -40.0, 0.60, 0.0)
    add_chem(aser, turn_peak, 10.0)
    add_chem(asel_inh, turn_peak, 10.0)
    add_chem(mode_high_inh, turn_peak, 15.0)
    add_chem(mode_low_inh, turn_peak, 15.0)
    add_gap_clique(turn_peak, 2.0)

    # Motor neurons (forward cruise 0.33 mm/s, peak mode 0.47 mm/s, acc 0.50 mm/s, rev -0.50 mm/s)
    set_params(idx_mfwd, 35.0, -50.0, -51.66, 0.40, 0.0)
    set_params(idx_mbwd, 35.0, -70.0, -40.0, 0.40, 0.0)
    set_params(idx_mdor, 30.0, -70.0, -25.0, 0.16, 0.0)
    set_params(idx_mven, 30.0, -70.0, -25.0, 0.16, 0.0)

    add_chem(mode_peak, idx_mfwd, 0.06)
    add_chem(acc_cmd, idx_mfwd, 6.0)
    add_chem(rev_inh, idx_mfwd, 12.0)
    add_chem(rev_cmd, idx_mbwd, 6.0)

    # Left (+phi, dorsal) for UP-gradient turns; Right (-phi, ventral) for DOWN-gradient turns
    add_chem(turn_h_up, idx_mdor, 2.0)
    add_chem(turn_l_up, idx_mdor, 2.0)
    add_chem(turn_peak, idx_mdor, 2.0)
    add_chem(turn_h_dn, idx_mven, 2.0)
    add_chem(turn_l_dn, idx_mven, 2.0)

    # Enforce strict parameter bounds and input_mask
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.80)
    bias = np.clip(bias, -15.0, 15.0)
    input_gain = np.where(input_mask, np.clip(input_gain, 0.0, 60.0), 0.0)

    chem_srcs = []
    chem_dsts = []
    chem_ws = []
    for key, val in sorted(chem_map.items()):
        if key[0] != key[1] and val > 0.0:
            chem_srcs.append(key[0])
            chem_dsts.append(key[1])
            chem_ws.append(min(50.0, max(1e-4, float(val))))

    gap_us = []
    gap_vs = []
    gap_ws = []
    for key, val in sorted(gap_map.items()):
        if key[0] != key[1] and val > 0.0:
            gap_us.append(key[0])
            gap_vs.append(key[1])
            gap_ws.append(min(50.0, max(1e-4, float(val))))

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
        'chem_sources': np.array(chem_srcs, dtype=np.int32),
        'chem_destinations': np.array(chem_dsts, dtype=np.int32),
        'chem_weights': np.array(chem_ws, dtype=np.float64),
        'gap_u': np.array(gap_us, dtype=np.int32),
        'gap_v': np.array(gap_vs, dtype=np.int32),
        'gap_weights': np.array(gap_ws, dtype=np.float64),
    }
