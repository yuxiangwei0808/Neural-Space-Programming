def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant = [int(x) for x in context['idx_ant_touch']]
    idx_post = [int(x) for x in context['idx_post_touch']]
    idx_pd = [int(x) for x in context['idx_proprio_dorsal']]
    idx_pv = [int(x) for x in context['idx_proprio_ventral']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_cue_b = [int(x) for x in context['idx_cue_b']]
    idx_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    idx_ventral = [int(x) for x in context['idx_motor_ventral']]

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -35.0, dtype=np.float64)
    beta = np.full(n, 0.30, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs != 0, fixed_signs, np.int8(1)).astype(np.int8)

    reserved = {}
    for grp in (idx_salt, idx_ant, idx_post, idx_pd, idx_pv, idx_cue, idx_cue_b, idx_fwd, idx_bwd, idx_dorsal, idx_ventral):
        for i in grp:
            reserved[i] = True
    for i in range(n):
        if bool(input_mask[i]):
            reserved[i] = True

    fixed_exc = []
    fixed_inh = []
    free_sel = []
    for i in range(n):
        if not reserved.get(i, False):
            fs = int(fixed_signs[i])
            if fs == 1:
                fixed_exc.append(i)
            elif fs == -1:
                fixed_inh.append(i)
            else:
                free_sel.append(i)

    inh_pool = []
    for i in fixed_inh:
        inh_pool.append(i)
    free_idx = 0
    free_cap = len(free_sel)
    for k in range(free_cap):
        if len(inh_pool) < 60:
            inh_pool.append(free_sel[k])
            free_idx = k + 1

    exc_pool = []
    for i in fixed_exc:
        exc_pool.append(i)
    for k in range(free_idx, len(free_sel)):
        exc_pool.append(free_sel[k])

    exc_ptr = [0]
    inh_ptr = [0]
    edge_map = {}

    def set_cell(idx, tau, el, th, be, bi):
        tau_m[idx] = float(tau)
        e_leak[idx] = float(el)
        theta[idx] = float(th)
        beta[idx] = float(be)
        bias[idx] = float(bi)

    def alloc_exc(tau, el, th, be, bi):
        idx = exc_pool[exc_ptr[0]]
        exc_ptr[0] = exc_ptr[0] + 1
        if int(fixed_signs[idx]) == 0:
            signs[idx] = np.int8(1)
        set_cell(idx, tau, el, th, be, bi)
        return idx

    def alloc_inh(tau, el, th, be, bi):
        idx = inh_pool[inh_ptr[0]]
        inh_ptr[0] = inh_ptr[0] + 1
        if int(fixed_signs[idx]) == 0:
            signs[idx] = np.int8(-1)
        set_cell(idx, tau, el, th, be, bi)
        return idx

    def add_edge(src, dst, w):
        s = int(src)
        d = int(dst)
        if s != d and w > 0.0:
            key = (s, d)
            val = edge_map.get(key, 0.0) + float(w)
            edge_map[key] = min(50.0, val)

    asel = idx_salt[0]
    aser = idx_salt[1]
    awcl = idx_cue[0]
    awcr = idx_cue[1]
    awal = idx_cue_b[0]
    awar = idx_cue_b[1]

    set_cell(asel, 60.0, -70.0, -46.0, 0.14, 0.0)
    set_cell(aser, 60.0, -70.0, -46.0, 0.14, 0.0)
    input_gain[asel] = 60.0
    input_gain[aser] = 60.0

    for i in idx_ant:
        set_cell(i, 30.0, -65.0, -35.0, 0.50, 0.0)
        input_gain[i] = 60.0
    for i in idx_post:
        set_cell(i, 30.0, -65.0, -35.0, 0.50, 0.0)
        input_gain[i] = 60.0
    for i in idx_cue:
        set_cell(i, 30.0, -65.0, -35.0, 0.50, 0.0)
        input_gain[i] = 60.0
    for i in idx_cue_b:
        set_cell(i, 30.0, -65.0, -35.0, 0.50, 0.0)
        input_gain[i] = 60.0
    for i in idx_pd:
        input_gain[i] = 0.0
    for i in idx_pv:
        input_gain[i] = 0.0

    lh1 = alloc_exc(200.0, -70.0, -35.0, 0.50, 0.0)
    lh2 = alloc_exc(200.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(lh1, lh2, 6.0)
    add_edge(lh2, lh1, 6.0)
    add_edge(awcl, lh1, 5.0)
    add_edge(awcl, lh2, 5.0)

    ll1 = alloc_exc(200.0, -70.0, -35.0, 0.50, 0.0)
    ll2 = alloc_exc(200.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(ll1, ll2, 6.0)
    add_edge(ll2, ll1, 6.0)
    add_edge(awcr, ll1, 5.0)
    add_edge(awcr, ll2, 5.0)

    ls1 = alloc_exc(200.0, -70.0, -35.0, 0.50, 0.0)
    ls2 = alloc_exc(200.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(ls1, ls2, 6.0)
    add_edge(ls2, ls1, 6.0)
    add_edge(awar, ls1, 5.0)
    add_edge(awar, ls2, 5.0)

    lb1 = alloc_exc(200.0, -70.0, -35.0, 0.50, 0.0)
    lb2 = alloc_exc(200.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(lb1, lb2, 6.0)
    add_edge(lb2, lb1, 6.0)

    is_swap_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(ls1, is_swap_i, 5.0)
    not_swap = alloc_inh(30.0, -35.0, -50.0, 0.50, 15.0)
    add_edge(is_swap_i, not_swap, 15.0)

    any_cue_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(lh1, any_cue_i, 5.0)
    add_edge(ll1, any_cue_i, 5.0)
    no_cue_boost = alloc_exc(30.0, -35.0, -50.0, 0.50, 15.0)
    add_edge(any_cue_i, no_cue_boost, 15.0)

    ant_bin = alloc_exc(25.0, -70.0, -35.0, 0.50, 0.0)
    ant_bin_i = alloc_inh(25.0, -70.0, -35.0, 0.50, 0.0)
    for i in idx_ant:
        add_edge(i, ant_bin, 2.5)
        add_edge(i, ant_bin_i, 2.5)

    post_bin = alloc_exc(25.0, -70.0, -35.0, 0.50, 0.0)
    post_bin_i = alloc_inh(25.0, -70.0, -35.0, 0.50, 0.0)
    for i in idx_post:
        add_edge(i, post_bin, 3.5)
        add_edge(i, post_bin_i, 3.5)

    add_edge(post_bin_i, lb1, 25.0)
    add_edge(post_bin_i, lb2, 25.0)

    saw_on = alloc_exc(250.0, -75.0, -58.0, 0.60, 0.0)
    add_edge(ant_bin, saw_on, 3.0)
    gap_gate = alloc_exc(30.0, -75.0, -40.0, 0.60, 0.0)
    add_edge(saw_on, gap_gate, 4.0)
    add_edge(ant_bin_i, gap_gate, 15.0)
    saw_gap_hold = alloc_exc(250.0, -75.0, -58.0, 0.60, 0.0)
    add_edge(gap_gate, saw_gap_hold, 4.0)
    saw_gap_hold_i = alloc_inh(25.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(saw_gap_hold, saw_gap_hold_i, 5.0)
    not_gap_hold = alloc_inh(25.0, -35.0, -50.0, 0.50, 15.0)
    add_edge(saw_gap_hold_i, not_gap_hold, 15.0)
    burst_trig = alloc_exc(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(ant_bin, burst_trig, 5.0)
    add_edge(not_gap_hold, burst_trig, 20.0)
    add_edge(burst_trig, lb1, 5.0)
    add_edge(burst_trig, lb2, 5.0)

    ant_keep = alloc_exc(25.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(ant_bin, ant_keep, 5.0)
    add_edge(is_swap_i, ant_keep, 20.0)
    post_swap = alloc_exc(25.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(post_bin, post_swap, 5.0)
    add_edge(not_swap, post_swap, 20.0)
    post_keep = alloc_exc(25.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(post_bin, post_keep, 5.0)
    add_edge(is_swap_i, post_keep, 20.0)
    ant_swap = alloc_exc(25.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(ant_bin, ant_swap, 5.0)
    add_edge(not_swap, ant_swap, 20.0)

    rev_trig = alloc_exc(25.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(ant_keep, rev_trig, 6.0)
    add_edge(post_swap, rev_trig, 6.0)
    acc_trig = alloc_exc(25.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(post_keep, acc_trig, 6.0)
    add_edge(ant_swap, acc_trig, 6.0)

    rev_hold = alloc_exc(250.0, -75.0, -55.0, 0.50, 0.0)
    add_edge(rev_trig, rev_hold, 6.0)
    rev_inh = alloc_inh(250.0, -75.0, -55.0, 0.50, 0.0)
    add_edge(rev_trig, rev_inh, 6.0)
    acc_hold = alloc_exc(250.0, -75.0, -55.0, 0.50, 0.0)
    add_edge(acc_trig, acc_hold, 6.0)

    fwd_bwd_map = {}
    for m in idx_fwd:
        fwd_bwd_map[m] = True
        set_cell(m, 40.0, -50.0, -43.5, 0.20, 10.0)
        add_edge(no_cue_boost, m, 0.10)
        add_edge(acc_hold, m, 5.0)
        add_edge(rev_inh, m, 10.0)
    for m in idx_bwd:
        fwd_bwd_map[m] = True
        set_cell(m, 40.0, -70.0, -40.0, 0.30, 0.0)
        add_edge(rev_hold, m, 6.0)

    d_act = alloc_exc(80.0, -35.0, -38.0, 0.40, 10.0)
    v_act = alloc_exc(80.0, -40.0, -38.0, 0.40, 15.0)
    d_inh = alloc_inh(50.0, -70.0, -45.0, 0.40, 0.0)
    v_inh = alloc_inh(50.0, -70.0, -45.0, 0.40, 0.0)
    add_edge(d_act, d_inh, 4.0)
    add_edge(v_act, v_inh, 4.0)
    add_edge(d_inh, v_act, 3.0)
    add_edge(v_inh, d_act, 3.0)

    d_d1 = alloc_exc(250.0, -75.0, -43.5, 0.45, 0.0)
    add_edge(d_act, d_d1, 1.1)
    d_prev = d_d1
    for k in range(2):
        d_nxt = alloc_exc(250.0, -75.0, -43.5, 0.45, 0.0)
        add_edge(d_prev, d_nxt, 1.1)
        d_prev = d_nxt
    d_self = alloc_inh(250.0, -75.0, -43.5, 0.45, 0.0)
    add_edge(d_prev, d_self, 1.1)
    add_edge(d_self, d_act, 4.0)

    v_d1 = alloc_exc(250.0, -75.0, -43.5, 0.45, 0.0)
    add_edge(v_act, v_d1, 1.1)
    v_prev = v_d1
    for k in range(2):
        v_nxt = alloc_exc(250.0, -75.0, -43.5, 0.45, 0.0)
        add_edge(v_prev, v_nxt, 1.1)
        v_prev = v_nxt
    v_self = alloc_inh(250.0, -75.0, -43.5, 0.45, 0.0)
    add_edge(v_prev, v_self, 1.1)
    add_edge(v_self, v_act, 4.0)

    d_phase_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(d_d1, d_phase_i, 5.0)
    d_phase_not = alloc_inh(30.0, -35.0, -50.0, 0.50, 15.0)
    add_edge(d_phase_i, d_phase_not, 15.0)

    v_phase_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(v_d1, v_phase_i, 5.0)
    v_phase_not = alloc_inh(30.0, -35.0, -50.0, 0.50, 15.0)
    add_edge(v_phase_i, v_phase_not, 15.0)

    asel_e = alloc_exc(40.0, -75.0, -40.0, 0.08, 0.0)
    asel_i = alloc_inh(40.0, -75.0, -40.0, 0.08, 0.0)
    add_edge(asel, asel_e, 2.0)
    add_edge(asel, asel_i, 2.0)

    aser_e = alloc_exc(40.0, -75.0, -40.0, 0.08, 0.0)
    aser_i = alloc_inh(40.0, -75.0, -40.0, 0.08, 0.0)
    add_edge(aser, aser_e, 2.0)
    add_edge(aser, aser_i, 2.0)

    diff_pos = alloc_exc(250.0, -40.0, -36.5, 0.25, 0.0)
    add_edge(asel_e, diff_pos, 8.0)
    add_edge(aser_i, diff_pos, 8.0)

    diff_neg = alloc_exc(250.0, -40.0, -36.5, 0.25, 0.0)
    add_edge(aser_e, diff_neg, 8.0)
    add_edge(asel_i, diff_neg, 8.0)

    lb_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(lb1, lb_i, 5.0)
    eff_high = alloc_exc(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(lh1, eff_high, 5.0)
    add_edge(lb_i, eff_high, 20.0)
    eff_high_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(eff_high, eff_high_i, 5.0)

    eff_low = alloc_exc(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(ll1, eff_low, 5.0)
    add_edge(lb1, eff_low, 5.0)
    eff_low_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(eff_low, eff_low_i, 5.0)

    aser_lp = alloc_inh(200.0, -75.0, -45.44, 0.80, -15.0)
    add_edge(aser, aser_lp, 21.5)
    set_th = alloc_exc(100.0, -35.0, -46.67, 0.80, 15.0)
    add_edge(aser_lp, set_th, 1.6)

    asel_hi_lp = alloc_inh(200.0, -75.0, -45.36, 0.80, -15.0)
    add_edge(asel, asel_hi_lp, 8.5)
    rst_th_i = alloc_inh(100.0, -35.0, -46.67, 0.80, 15.0)
    add_edge(asel_hi_lp, rst_th_i, 1.6)

    th_l1 = alloc_exc(80.0, -70.0, -35.0, 0.50, 0.0)
    th_l2 = alloc_exc(80.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(th_l1, th_l2, 4.0)
    add_edge(th_l2, th_l1, 4.0)
    add_edge(set_th, th_l1, 3.0)
    add_edge(set_th, th_l2, 3.0)
    add_edge(rst_th_i, th_l1, 10.0)
    add_edge(rst_th_i, th_l2, 10.0)
    add_edge(eff_low_i, th_l1, 15.0)
    add_edge(eff_low_i, th_l2, 15.0)

    th_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(th_l1, th_i, 5.0)
    not_th = alloc_inh(30.0, -35.0, -50.0, 0.50, 15.0)
    add_edge(th_i, not_th, 15.0)

    asel_lo_lp = alloc_inh(200.0, -75.0, -45.80, 0.80, -15.0)
    add_edge(asel, asel_lo_lp, 21.5)
    set_tl = alloc_exc(100.0, -35.0, -46.67, 0.80, 15.0)
    add_edge(asel_lo_lp, set_tl, 1.6)

    aser_lo_lp = alloc_inh(200.0, -75.0, -45.02, 0.80, -15.0)
    add_edge(aser, aser_lo_lp, 8.5)
    rst_tl_i = alloc_inh(100.0, -35.0, -46.67, 0.80, 15.0)
    add_edge(aser_lo_lp, rst_tl_i, 1.6)

    tl_l1 = alloc_exc(80.0, -70.0, -35.0, 0.50, 0.0)
    tl_l2 = alloc_exc(80.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(tl_l1, tl_l2, 4.0)
    add_edge(tl_l2, tl_l1, 4.0)
    add_edge(set_tl, tl_l1, 3.0)
    add_edge(set_tl, tl_l2, 3.0)
    add_edge(rst_tl_i, tl_l1, 10.0)
    add_edge(rst_tl_i, tl_l2, 10.0)
    add_edge(eff_high_i, tl_l1, 15.0)
    add_edge(eff_high_i, tl_l2, 15.0)

    tl_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(tl_l1, tl_i, 5.0)

    dn_from_high = alloc_exc(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(eff_high, dn_from_high, 5.0)
    add_edge(not_th, dn_from_high, 20.0)
    dn_from_low = alloc_exc(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(eff_low, dn_from_low, 5.0)
    add_edge(tl_i, dn_from_low, 20.0)

    seek_down_i = alloc_inh(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(dn_from_high, seek_down_i, 5.0)
    add_edge(dn_from_low, seek_down_i, 5.0)
    seek_up_i = alloc_inh(30.0, -35.0, -50.0, 0.50, 15.0)
    add_edge(seek_down_i, seek_up_i, 15.0)

    dl = alloc_exc(40.0, -70.0, -38.0, 0.20, 0.0)
    dr = alloc_exc(40.0, -70.0, -38.0, 0.20, 0.0)
    vl = alloc_exc(40.0, -70.0, -38.0, 0.20, 0.0)
    vr = alloc_exc(40.0, -70.0, -38.0, 0.20, 0.0)
    add_edge(diff_pos, dl, 3.0)
    add_edge(d_phase_not, dl, 20.0)
    add_edge(diff_neg, dr, 3.0)
    add_edge(d_phase_not, dr, 20.0)
    add_edge(diff_pos, vl, 3.0)
    add_edge(v_phase_not, vl, 20.0)
    add_edge(diff_neg, vr, 3.0)
    add_edge(v_phase_not, vr, 20.0)

    st_d_up_e = alloc_exc(60.0, -70.0, -34.0, 0.22, 0.0)
    st_d_up_i = alloc_inh(60.0, -70.0, -34.0, 0.22, 0.0)
    for u in (st_d_up_e, st_d_up_i):
        add_edge(dl, u, 2.5)
        add_edge(vr, u, 2.5)
        add_edge(seek_down_i, u, 25.0)

    st_v_up_e = alloc_exc(60.0, -70.0, -34.0, 0.22, 0.0)
    st_v_up_i = alloc_inh(60.0, -70.0, -34.0, 0.22, 0.0)
    for u in (st_v_up_e, st_v_up_i):
        add_edge(dr, u, 2.5)
        add_edge(vl, u, 2.5)
        add_edge(seek_down_i, u, 25.0)

    st_d_dn_e = alloc_exc(60.0, -70.0, -34.0, 0.22, 0.0)
    st_d_dn_i = alloc_inh(60.0, -70.0, -34.0, 0.22, 0.0)
    for u in (st_d_dn_e, st_d_dn_i):
        add_edge(dr, u, 2.5)
        add_edge(vl, u, 2.5)
        add_edge(seek_up_i, u, 25.0)

    st_v_dn_e = alloc_exc(60.0, -70.0, -34.0, 0.22, 0.0)
    st_v_dn_i = alloc_inh(60.0, -70.0, -34.0, 0.22, 0.0)
    for u in (st_v_dn_e, st_v_dn_i):
        add_edge(dl, u, 2.5)
        add_edge(vr, u, 2.5)
        add_edge(seek_up_i, u, 25.0)

    rw_prev = diff_neg
    for k in range(3):
        rw_nxt = alloc_exc(250.0, -75.0, -42.0, 0.45, 0.0)
        add_edge(rw_prev, rw_nxt, 1.25 if k == 0 else 1.15)
        rw_prev = rw_nxt

    lw_prev = diff_pos
    for k in range(3):
        lw_nxt = alloc_exc(250.0, -75.0, -42.0, 0.45, 0.0)
        add_edge(lw_prev, lw_nxt, 1.25 if k == 0 else 1.15)
        lw_prev = lw_nxt

    wrong_up = alloc_exc(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(rw_prev, wrong_up, 5.0)
    add_edge(seek_down_i, wrong_up, 20.0)
    wrong_dn = alloc_exc(30.0, -70.0, -35.0, 0.50, 0.0)
    add_edge(lw_prev, wrong_dn, 5.0)
    add_edge(seek_up_i, wrong_dn, 20.0)

    turn_wrong = alloc_exc(40.0, -70.0, -35.0, 0.50, 0.0)
    turn_wrong_i = alloc_inh(40.0, -70.0, -35.0, 0.50, 0.0)
    for u in (turn_wrong, turn_wrong_i):
        add_edge(wrong_up, u, 5.0)
        add_edge(wrong_dn, u, 5.0)

    for m in idx_dorsal:
        if not fwd_bwd_map.get(m, False):
            set_cell(m, 40.0, -65.0, -38.0, 0.16, 0.0)
        add_edge(d_act, m, 1.1)
        add_edge(v_inh, m, 0.6)
        add_edge(st_d_up_e, m, 2.0)
        add_edge(st_d_dn_e, m, 2.0)
        add_edge(st_v_up_i, m, 1.6)
        add_edge(st_v_dn_i, m, 1.6)
        add_edge(turn_wrong, m, 3.0)

    for m in idx_ventral:
        if not fwd_bwd_map.get(m, False):
            set_cell(m, 40.0, -65.0, -38.0, 0.16, 0.0)
        add_edge(v_act, m, 1.1)
        add_edge(d_inh, m, 0.6)
        add_edge(st_v_up_e, m, 2.0)
        add_edge(st_v_dn_e, m, 2.0)
        add_edge(st_d_up_i, m, 1.6)
        add_edge(st_d_dn_i, m, 1.6)
        add_edge(turn_wrong_i, m, 2.0)

    input_gain = np.where(input_mask, input_gain, 0.0)
    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.8)
    input_gain = np.clip(input_gain, 0.0, 60.0)
    bias = np.clip(bias, -15.0, 15.0)
    signs = np.where(fixed_signs != 0, fixed_signs, signs).astype(np.int8)

    edge_keys = sorted(edge_map.keys())
    chem_sources = np.array([k[0] for k in edge_keys], dtype=np.int32)
    chem_destinations = np.array([k[1] for k in edge_keys], dtype=np.int32)
    chem_weights = np.array([edge_map[k] for k in edge_keys], dtype=np.float64)
    gap_u = np.zeros(0, dtype=np.int32)
    gap_v = np.zeros(0, dtype=np.int32)
    gap_weights = np.zeros(0, dtype=np.float64)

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
        'gap_u': gap_u,
        'gap_v': gap_v,
        'gap_weights': gap_weights,
    }
