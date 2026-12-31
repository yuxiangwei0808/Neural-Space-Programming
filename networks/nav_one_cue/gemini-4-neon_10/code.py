def build(context):
    n = int(context['n'])
    fixed_signs = context['fixed_signs']
    input_mask = context['input_mask']
    idx_salt = [int(x) for x in context['idx_salt']]
    idx_ant_touch = [int(x) for x in context['idx_ant_touch']]
    idx_post_touch = [int(x) for x in context['idx_post_touch']]
    idx_cue = [int(x) for x in context['idx_cue']]
    idx_motor_fwd = [int(x) for x in context['idx_motor_fwd']]
    idx_motor_bwd = [int(x) for x in context['idx_motor_bwd']]
    idx_motor_dorsal = [int(x) for x in context['idx_motor_dorsal']]
    idx_motor_ventral = [int(x) for x in context['idx_motor_ventral']]
    idx_inter = [int(x) for x in context['idx_interneurons']]

    tau_m = np.full(n, 100.0, dtype=np.float64)
    e_leak = np.full(n, -65.0, dtype=np.float64)
    theta = np.full(n, -35.0, dtype=np.float64)
    beta = np.full(n, 0.25, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)

    signs = np.ones(n, dtype=np.int8)
    for i in range(n):
        fs = int(fixed_signs[i])
        if fs != 0:
            signs[i] = fs

    fixed_pos = []
    fixed_neg = []
    flex = []
    for idx in idx_inter:
        fs = int(fixed_signs[idx])
        if fs == 1:
            fixed_pos.append(idx)
        elif fs == -1:
            fixed_neg.append(idx)
        else:
            flex.append(idx)

    pool_state = {'pos_i': 0, 'neg_i': 0, 'flex_lo': 0, 'flex_hi': len(flex) - 1}

    def alloc(sign_val, tm, el, th, bt, bs):
        if sign_val == 1:
            if pool_state['pos_i'] < len(fixed_pos):
                cid = fixed_pos[pool_state['pos_i']]
                pool_state['pos_i'] = pool_state['pos_i'] + 1
            else:
                cid = flex[pool_state['flex_lo']]
                pool_state['flex_lo'] = pool_state['flex_lo'] + 1
            signs[cid] = 1
        else:
            if pool_state['neg_i'] < len(fixed_neg):
                cid = fixed_neg[pool_state['neg_i']]
                pool_state['neg_i'] = pool_state['neg_i'] + 1
            else:
                cid = flex[pool_state['flex_hi']]
                pool_state['flex_hi'] = pool_state['flex_hi'] - 1
            signs[cid] = -1
        tau_m[cid] = tm
        e_leak[cid] = el
        theta[cid] = th
        beta[cid] = bt
        bias[cid] = bs
        return cid

    chem_map = {}
    gap_map = {}

    def add_chem(src, dst, w):
        s = int(src)
        d = int(dst)
        if s == d:
            return
        key = (s, d)
        prev = chem_map.get(key, 0.0)
        chem_map[key] = min(50.0, prev + float(w))

    def add_gap(u, v, w):
        a = int(u)
        b = int(v)
        if a == b:
            return
        if a > b:
            tmp = a
            a = b
            b = tmp
        key = (a, b)
        prev = gap_map.get(key, 0.0)
        gap_map[key] = min(50.0, prev + float(w))

    asel = idx_salt[0]
    aser = idx_salt[1]
    awcl = idx_cue[0]
    awcr = idx_cue[1]

    for cid in idx_salt:
        tau_m[cid] = 25.0
        e_leak[cid] = -70.0
        theta[cid] = -56.0
        beta[cid] = 0.20
        bias[cid] = 0.0
        input_gain[cid] = 60.0
        if int(fixed_signs[cid]) == 0:
            signs[cid] = 1

    for cid in idx_cue:
        tau_m[cid] = 40.0
        e_leak[cid] = -65.0
        theta[cid] = -35.0
        beta[cid] = 0.40
        bias[cid] = 0.0
        input_gain[cid] = 60.0
        if int(fixed_signs[cid]) == 0:
            signs[cid] = 1

    for cid in idx_ant_touch:
        tau_m[cid] = 25.0
        e_leak[cid] = -65.0
        theta[cid] = -40.0
        beta[cid] = 0.40
        bias[cid] = 0.0
        input_gain[cid] = 60.0
        if int(fixed_signs[cid]) == 0:
            signs[cid] = 1

    for cid in idx_post_touch:
        tau_m[cid] = 25.0
        e_leak[cid] = -65.0
        theta[cid] = -40.0
        beta[cid] = 0.40
        bias[cid] = 0.0
        input_gain[cid] = 60.0
        if int(fixed_signs[cid]) == 0:
            signs[cid] = 1

    for cid in idx_motor_fwd:
        tau_m[cid] = 30.0
        e_leak[cid] = -51.5
        theta[cid] = -53.8
        beta[cid] = 0.16
        bias[cid] = 0.0
        input_gain[cid] = 0.0

    for cid in idx_motor_bwd:
        tau_m[cid] = 30.0
        e_leak[cid] = -68.0
        theta[cid] = -40.0
        beta[cid] = 0.25
        bias[cid] = 0.0
        input_gain[cid] = 0.0

    for cid in idx_motor_dorsal:
        tau_m[cid] = 25.0
        e_leak[cid] = -40.0
        theta[cid] = -40.0
        beta[cid] = 0.16
        bias[cid] = 0.0
        input_gain[cid] = 0.0

    for cid in idx_motor_ventral:
        tau_m[cid] = 25.0
        e_leak[cid] = -40.0
        theta[cid] = -40.0
        beta[cid] = 0.16
        bias[cid] = 0.0
        input_gain[cid] = 0.0

    cpg_ring = []
    cpg0 = alloc(1, 200.0, -35.0, -43.54, 0.40, 15.0)
    cpg_ring.append(cpg0)
    for k in range(1, 6):
        cpg_ring.append(alloc(1, 200.0, -60.0, -36.46, 0.40, 0.0))
    cpg6 = alloc(-1, 200.0, -60.0, -36.46, 0.40, 0.0)
    cpg_ring.append(cpg6)
    for k in range(6):
        add_chem(cpg_ring[k], cpg_ring[k + 1], 1.5)
    add_chem(cpg6, cpg0, 1.5)

    cpg_d = alloc(1, 20.0, -65.0, -35.0, 0.40, 0.0)
    cpg_d_inh = alloc(-1, 20.0, -65.0, -35.0, 0.40, 0.0)
    cpg_v = alloc(1, 20.0, -35.0, -45.0, 0.40, 15.0)
    cpg_v_inh = alloc(-1, 20.0, -65.0, -35.0, 0.40, 0.0)
    add_chem(cpg0, cpg_d, 4.0)
    add_chem(cpg0, cpg_d_inh, 4.0)
    add_chem(cpg_d_inh, cpg_v, 4.0)
    add_chem(cpg_v, cpg_v_inh, 4.0)
    for cid in idx_motor_dorsal:
        add_chem(cpg_d, cid, 0.65)
        add_chem(cpg_v_inh, cid, 0.25)
    for cid in idx_motor_ventral:
        add_chem(cpg_v, cid, 0.65)
        add_chem(cpg_d_inh, cid, 0.25)

    asel_dc = alloc(1, 20.0, -75.0, -28.0, 0.45, -15.0)
    asel_dc_inh = alloc(-1, 20.0, -75.0, -28.0, 0.45, -15.0)
    aser_dc = alloc(1, 20.0, -75.0, -28.0, 0.45, -15.0)
    aser_dc_inh = alloc(-1, 20.0, -75.0, -28.0, 0.45, -15.0)
    add_chem(asel, asel_dc, 3.5)
    add_chem(asel, asel_dc_inh, 3.5)
    add_chem(aser, aser_dc, 3.5)
    add_chem(aser, aser_dc_inh, 3.5)

    pos_dc = alloc(1, 20.0, -40.0, -30.0, 0.60, 0.0)
    neg_dc = alloc(1, 20.0, -40.0, -30.0, 0.60, 0.0)
    add_chem(asel_dc, pos_dc, 6.0)
    add_chem(aser_dc_inh, pos_dc, 6.0)
    add_chem(aser_dc, neg_dc, 6.0)
    add_chem(asel_dc_inh, neg_dc, 6.0)

    pos_dc_s1 = alloc(1, 250.0, -72.0, -55.0, 0.60, 0.0)
    pos_dc_s2 = alloc(-1, 250.0, -72.0, -55.0, 0.60, 0.0)
    neg_dc_s1 = alloc(1, 250.0, -72.0, -55.0, 0.60, 0.0)
    neg_dc_s2 = alloc(-1, 250.0, -72.0, -55.0, 0.60, 0.0)
    add_chem(pos_dc, pos_dc_s1, 4.0)
    add_chem(pos_dc_s1, pos_dc_s2, 4.0)
    add_chem(neg_dc, neg_dc_s1, 4.0)
    add_chem(neg_dc_s1, neg_dc_s2, 4.0)

    g2_hm1 = alloc(1, 100.0, -65.0, -35.0, 0.40, 0.0)
    g2_hm2 = alloc(1, 100.0, -65.0, -35.0, 0.40, 0.0)
    add_chem(awcl, g2_hm1, 5.0)
    add_chem(awcl, g2_hm2, 5.0)
    add_chem(g2_hm1, g2_hm2, 4.0)
    add_chem(g2_hm2, g2_hm1, 4.0)
    add_gap(g2_hm1, g2_hm2, 0.2)

    g2_h_set_filt = alloc(-1, 150.0, -75.0, -45.0, 0.80, -15.0)
    g2_h_set = alloc(1, 40.0, -35.0, -50.0, 0.60, 15.0)
    g2_h_rst_filt = alloc(-1, 150.0, -75.0, -45.0, 0.80, -15.0)
    g2_h_rst = alloc(-1, 40.0, -35.0, -50.0, 0.60, 15.0)
    g2_ho1 = alloc(1, 60.0, -65.0, -35.0, 0.40, 0.0)
    g2_ho2 = alloc(1, 60.0, -65.0, -35.0, 0.40, 0.0)
    g2_ho_gate = alloc(1, 25.0, -75.0, -29.0, 0.60, -15.0)
    add_chem(aser, g2_h_set_filt, 11.423)
    add_chem(g2_h_set_filt, g2_h_set, 2.0)
    add_chem(asel, g2_h_rst_filt, 3.530)
    add_chem(g2_h_rst_filt, g2_h_rst, 2.0)
    add_chem(g2_h_set, g2_ho1, 8.0)
    add_chem(g2_h_set, g2_ho2, 8.0)
    add_chem(g2_h_rst, g2_ho1, 4.0)
    add_chem(g2_h_rst, g2_ho2, 4.0)
    add_chem(g2_ho1, g2_ho2, 3.0)
    add_chem(g2_ho2, g2_ho1, 3.0)
    add_gap(g2_ho1, g2_ho2, 0.2)
    add_chem(g2_hm2, g2_ho_gate, 1.5)
    add_chem(g2_ho2, g2_ho_gate, 1.5)
    for cid in idx_motor_fwd:
        add_chem(g2_ho_gate, cid, 0.13)
    g2_cells = [g2_hm1, g2_hm2, g2_h_set_filt, g2_h_set, g2_h_rst_filt, g2_h_rst, g2_ho1, g2_ho2, g2_ho_gate]

    g3_lm1 = alloc(1, 100.0, -65.0, -35.0, 0.40, 0.0)
    g3_lm2 = alloc(1, 100.0, -65.0, -35.0, 0.40, 0.0)
    add_chem(awcr, g3_lm1, 5.0)
    add_chem(awcr, g3_lm2, 5.0)
    add_chem(g3_lm1, g3_lm2, 4.0)
    add_chem(g3_lm2, g3_lm1, 4.0)
    add_gap(g3_lm1, g3_lm2, 0.2)
    g3_cells = [g3_lm1, g3_lm2]
    prev_lm = g3_lm2
    for k in range(7):
        nxt = alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0)
        add_chem(prev_lm, nxt, 4.0)
        g3_cells.append(nxt)
        prev_lm = nxt
    low_mem = prev_lm
    for cid in idx_motor_fwd:
        add_chem(low_mem, cid, 0.09)

    g4_l_set_filt = alloc(-1, 150.0, -75.0, -45.0, 0.80, -15.0)
    g4_l_set = alloc(1, 40.0, -35.0, -50.0, 0.60, 15.0)
    g4_l_rst_filt = alloc(-1, 150.0, -75.0, -45.0, 0.80, -15.0)
    g4_l_rst = alloc(-1, 40.0, -35.0, -50.0, 0.60, 15.0)
    g4_lu1 = alloc(1, 60.0, -65.0, -35.0, 0.40, 0.0)
    g4_lu2 = alloc(1, 60.0, -65.0, -35.0, 0.40, 0.0)
    g4_lu_gate = alloc(1, 25.0, -75.0, -29.0, 0.60, -15.0)
    g4_lu_out1 = alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0)
    g4_lu_out2 = alloc(-1, 25.0, -65.0, -35.0, 0.40, 0.0)
    add_chem(asel, g4_l_set_filt, 11.423)
    add_chem(g4_l_set_filt, g4_l_set, 2.0)
    add_chem(aser, g4_l_rst_filt, 3.530)
    add_chem(g4_l_rst_filt, g4_l_rst, 2.0)
    add_chem(g4_l_set, g4_lu1, 8.0)
    add_chem(g4_l_set, g4_lu2, 8.0)
    add_chem(g4_l_rst, g4_lu1, 4.0)
    add_chem(g4_l_rst, g4_lu2, 4.0)
    add_chem(g4_lu1, g4_lu2, 3.0)
    add_chem(g4_lu2, g4_lu1, 3.0)
    add_gap(g4_lu1, g4_lu2, 0.2)
    add_chem(low_mem, g4_lu_gate, 1.5)
    add_chem(g4_lu2, g4_lu_gate, 1.5)
    add_chem(g4_lu_gate, g4_lu_out1, 4.0)
    add_chem(g4_lu_out1, g4_lu_out2, 4.0)
    for cid in idx_motor_fwd:
        add_chem(g4_lu_out2, cid, 0.32)
    g4_cells = [g4_l_set_filt, g4_l_set, g4_l_rst_filt, g4_l_rst, g4_lu1, g4_lu2, g4_lu_gate, g4_lu_out1, g4_lu_out2]

    g5_cells = []
    for k in range(10):
        g5_cells.append(alloc(1, 250.0, -75.0, -64.0, 0.80, 0.0))
    for cid in idx_post_touch:
        add_chem(cid, g5_cells[0], 4.0)
    for k in range(9):
        add_chem(g5_cells[k], g5_cells[k + 1], 8.0)
    for cid in idx_motor_fwd:
        add_chem(g5_cells[9], cid, 4.0)

    g6_cells = []
    for k in range(4):
        g6_cells.append(alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0))
    for k in range(5):
        g6_cells.append(alloc(1, 250.0, -75.0, -62.5, 0.80, 0.0))
    for cid in idx_ant_touch:
        add_chem(cid, g6_cells[0], 2.0)
    for k in range(3):
        add_chem(g6_cells[k], g6_cells[k + 1], 4.0)
    for k in range(3, 8):
        add_chem(g6_cells[k], g6_cells[k + 1], 8.0)
    a_inh = alloc(-1, 25.0, -65.0, -35.0, 0.40, 0.0)
    add_chem(g6_cells[8], a_inh, 4.0)
    for cid in idx_motor_bwd:
        add_chem(g6_cells[8], cid, 6.0)
    for cid in idx_motor_fwd:
        add_chem(a_inh, cid, 8.0)
    for cid in idx_motor_dorsal:
        add_chem(g6_cells[8], cid, 3.0)
    for cid in idx_motor_ventral:
        add_chem(a_inh, cid, 3.0)

    g7_d1 = alloc(1, 250.0, -65.0, -53.0, 0.60, 0.0)
    for cid in idx_ant_touch:
        add_chem(cid, g7_d1, 1.0)
    g7_d2 = alloc(1, 250.0, -70.0, -42.5, 0.70, -10.0)
    g7_d3 = alloc(1, 250.0, -70.0, -42.5, 0.70, -10.0)
    g7_d4 = alloc(1, 250.0, -70.0, -42.5, 0.70, -10.0)
    g7_d5 = alloc(1, 250.0, -70.0, -42.5, 0.70, -10.0)
    add_chem(g7_d1, g7_d2, 1.1)
    add_chem(g7_d2, g7_d3, 1.1)
    add_chem(g7_d3, g7_d4, 1.1)
    add_chem(g7_d4, g7_d5, 1.1)
    g7_b1 = alloc(1, 100.0, -65.0, -35.0, 0.40, 0.0)
    g7_b2 = alloc(1, 100.0, -65.0, -35.0, 0.40, 0.0)
    g7_b3 = alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0)
    g7_b4 = alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0)
    add_chem(g7_d5, g7_b1, 6.0)
    add_chem(g7_d5, g7_b2, 6.0)
    add_chem(g7_b1, g7_b2, 4.0)
    add_chem(g7_b2, g7_b1, 4.0)
    add_gap(g7_b1, g7_b2, 0.2)
    add_chem(g7_b2, g7_b3, 4.0)
    add_chem(g7_b3, g7_b4, 4.0)
    for cid in idx_motor_fwd:
        add_chem(g7_b4, cid, 2.0)
    g7_cells = [g7_d1, g7_d2, g7_d3, g7_d4, g7_d5, g7_b1, g7_b2, g7_b3, g7_b4]

    g8_cells = []
    for k in range(8):
        g8_cells.append(alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0))
    g8_cells.append(alloc(-1, 40.0, -65.0, -35.0, 0.40, 0.0))
    for cid in idx_post_touch:
        add_chem(cid, g8_cells[0], 4.0)
    for k in range(8):
        add_chem(g8_cells[k], g8_cells[k + 1], 4.0)
    add_chem(g8_cells[8], g7_b1, 12.0)
    add_chem(g8_cells[8], g7_b2, 12.0)

    low_down_gate = alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0)
    add_chem(low_mem, low_down_gate, 4.0)
    add_chem(g4_lu_out2, low_down_gate, 15.0)

    down_or = alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0)
    down_or_inh = alloc(-1, 25.0, -65.0, -35.0, 0.40, 0.0)
    add_chem(low_down_gate, down_or, 4.0)
    add_chem(g2_ho_gate, down_or, 4.0)
    add_chem(g7_b4, down_or, 4.0)
    add_chem(low_down_gate, down_or_inh, 4.0)
    add_chem(g2_ho_gate, down_or_inh, 4.0)
    add_chem(g7_b4, down_or_inh, 4.0)

    g1_cells = []
    g1_u0 = alloc(1, 25.0, -35.0, -45.0, 0.40, 15.0)
    add_chem(down_or_inh, g1_u0, 4.0)
    g1_cells.append(g1_u0)
    prev_u = g1_u0
    for k in range(8):
        nxt = alloc(1, 25.0, -65.0, -35.0, 0.40, 0.0)
        add_chem(prev_u, nxt, 4.0)
        g1_cells.append(nxt)
        prev_u = nxt
    up_en = prev_u
    for cid in idx_motor_fwd:
        add_chem(up_en, cid, 0.04)

    up_dd = alloc(1, 25.0, -75.0, -27.5, 0.60, -15.0)
    up_dv = alloc(1, 25.0, -75.0, -27.5, 0.60, -15.0)
    up_vd = alloc(1, 25.0, -75.0, -27.5, 0.60, -15.0)
    up_vv = alloc(1, 25.0, -75.0, -27.5, 0.60, -15.0)
    up_wrong = alloc(1, 35.0, -75.0, -27.5, 0.60, -15.0)
    add_chem(up_en, up_dd, 1.5)
    add_chem(pos_dc, up_dd, 1.5)
    add_chem(cpg_v_inh, up_dd, 15.0)
    add_chem(up_en, up_dv, 1.5)
    add_chem(neg_dc, up_dv, 1.5)
    add_chem(cpg_v_inh, up_dv, 15.0)
    add_chem(up_en, up_vd, 1.5)
    add_chem(neg_dc, up_vd, 1.5)
    add_chem(cpg_d_inh, up_vd, 15.0)
    add_chem(up_en, up_vv, 1.5)
    add_chem(pos_dc, up_vv, 1.5)
    add_chem(cpg_d_inh, up_vv, 15.0)
    add_chem(up_en, up_wrong, 1.5)
    add_chem(neg_dc, up_wrong, 1.5)
    add_chem(pos_dc_s2, up_wrong, 15.0)

    dn_dd = alloc(1, 25.0, -75.0, -27.5, 0.60, -15.0)
    dn_dv = alloc(1, 25.0, -75.0, -27.5, 0.60, -15.0)
    dn_vd = alloc(1, 25.0, -75.0, -27.5, 0.60, -15.0)
    dn_vv = alloc(1, 25.0, -75.0, -27.5, 0.60, -15.0)
    dn_wrong = alloc(1, 35.0, -75.0, -27.5, 0.60, -15.0)
    add_chem(down_or, dn_dd, 1.5)
    add_chem(neg_dc, dn_dd, 1.5)
    add_chem(cpg_v_inh, dn_dd, 15.0)
    add_chem(down_or, dn_dv, 1.5)
    add_chem(pos_dc, dn_dv, 1.5)
    add_chem(cpg_v_inh, dn_dv, 15.0)
    add_chem(down_or, dn_vd, 1.5)
    add_chem(pos_dc, dn_vd, 1.5)
    add_chem(cpg_d_inh, dn_vd, 15.0)
    add_chem(down_or, dn_vv, 1.5)
    add_chem(neg_dc, dn_vv, 1.5)
    add_chem(cpg_d_inh, dn_vv, 15.0)
    add_chem(down_or, dn_wrong, 1.5)
    add_chem(pos_dc, dn_wrong, 1.5)
    add_chem(neg_dc_s2, dn_wrong, 15.0)

    steer_d = alloc(1, 30.0, -65.0, -33.0, 0.25, 0.0)
    steer_d_inh = alloc(-1, 30.0, -65.0, -33.0, 0.25, 0.0)
    steer_v = alloc(1, 30.0, -65.0, -33.0, 0.25, 0.0)
    steer_v_inh = alloc(-1, 30.0, -65.0, -33.0, 0.25, 0.0)
    for src in [up_dd, up_vd, dn_dd, dn_vd]:
        add_chem(src, steer_d, 2.5)
        add_chem(src, steer_d_inh, 2.5)
    for src in [up_dv, up_vv, dn_dv, dn_vv]:
        add_chem(src, steer_v, 2.5)
        add_chem(src, steer_v_inh, 2.5)
    for cid in idx_motor_dorsal:
        add_chem(steer_d, cid, 0.55)
        add_chem(steer_v_inh, cid, 0.35)
    for cid in idx_motor_ventral:
        add_chem(steer_v, cid, 0.55)
        add_chem(steer_d_inh, cid, 0.35)

    wrong_d = alloc(1, 30.0, -65.0, -33.0, 0.25, 0.0)
    wrong_d_inh = alloc(-1, 30.0, -65.0, -33.0, 0.25, 0.0)
    for src in [up_wrong, dn_wrong]:
        add_chem(src, wrong_d, 2.5)
        add_chem(src, wrong_d_inh, 2.5)
    for cid in idx_motor_dorsal:
        add_chem(wrong_d, cid, 2.0)
    for cid in idx_motor_ventral:
        add_chem(wrong_d_inh, cid, 2.0)

    input_gain = input_gain * input_mask.astype(np.float64)

    chem_src = []
    chem_dst = []
    chem_w = []
    for key, w in sorted(chem_map.items()):
        chem_src.append(key[0])
        chem_dst.append(key[1])
        chem_w.append(w)

    gap_u = []
    gap_v = []
    gap_w = []
    for key, w in sorted(gap_map.items()):
        gap_u.append(key[0])
        gap_v.append(key[1])
        gap_w.append(w)

    groups = [
        {'family': 'F1', 'cells': g1_cells},
        {'family': 'F2', 'cells': g2_cells},
        {'family': 'F3', 'cells': g3_cells},
        {'family': 'F6', 'cells': g4_cells},
        {'family': 'F4', 'cells': g5_cells},
        {'family': 'F4', 'cells': g6_cells},
        {'family': 'F5', 'cells': g7_cells},
        {'family': 'F5', 'cells': g8_cells},
    ]

    return {
        'parameters': {
            'tau_m': np.clip(tau_m, 20.0, 250.0),
            'e_leak': np.clip(e_leak, -75.0, -35.0),
            'theta': np.clip(theta, -65.0, -15.0),
            'beta': np.clip(beta, 0.05, 0.8),
            'input_gain': np.clip(input_gain, 0.0, 60.0),
            'bias': np.clip(bias, -15.0, 15.0),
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
