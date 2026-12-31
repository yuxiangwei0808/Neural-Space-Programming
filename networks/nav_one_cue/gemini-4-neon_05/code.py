def build(context):
    n = int(context['n'])
    fixed_signs = np.asarray(context['fixed_signs'], dtype=np.int8)
    input_mask = np.asarray(context['input_mask'], dtype=np.bool_)

    tau_m = np.full(n, 50.0, dtype=np.float64)
    e_leak = np.full(n, -70.0, dtype=np.float64)
    theta = np.full(n, -20.0, dtype=np.float64)
    beta = np.full(n, 0.20, dtype=np.float64)
    input_gain = np.zeros(n, dtype=np.float64)
    bias = np.zeros(n, dtype=np.float64)
    signs = np.where(fixed_signs == 0, np.int8(1), fixed_signs).astype(np.int8)

    inter = [int(i) for i in context['idx_interneurons']]
    fixed_exc = [i for i in inter if int(fixed_signs[i]) == 1]
    fixed_inh = [i for i in inter if int(fixed_signs[i]) == -1]
    free_cells = [i for i in inter if int(fixed_signs[i]) == 0]

    ptr_fe = [0]
    ptr_fi = [0]
    ptr_ff = [0]
    ptr_fb = [len(free_cells) - 1]

    def alloc_exc():
        if ptr_fe[0] < len(fixed_exc):
            c = fixed_exc[ptr_fe[0]]
            ptr_fe[0] = ptr_fe[0] + 1
            signs[c] = np.int8(1)
            return c
        c = free_cells[ptr_ff[0]]
        ptr_ff[0] = ptr_ff[0] + 1
        signs[c] = np.int8(1)
        return c

    def alloc_inh():
        if ptr_fi[0] < len(fixed_inh):
            c = fixed_inh[ptr_fi[0]]
            ptr_fi[0] = ptr_fi[0] + 1
            signs[c] = np.int8(-1)
            return c
        c = free_cells[ptr_fb[0]]
        ptr_fb[0] = ptr_fb[0] - 1
        signs[c] = np.int8(-1)
        return c

    def set_cell(idx, tau, el, th, bt, gn=0.0, bs=0.0):
        i = int(idx)
        tau_m[i] = float(tau)
        e_leak[i] = float(el)
        theta[i] = float(th)
        beta[i] = float(bt)
        input_gain[i] = float(gn)
        bias[i] = float(bs)

    def set_relay(idx):
        set_cell(idx, 25.0, -70.0, -40.0, 0.30, 0.0, 0.0)

    def set_latch(idx):
        set_cell(idx, 60.0, -70.0, -35.0, 0.25, 0.0, 0.0)

    edge_map = {}

    def add_chem(src, dst, w):
        si = int(src)
        di = int(dst)
        if si == di:
            return
        key = (si, di)
        if key in edge_map:
            edge_map[key] = min(50.0, edge_map[key] + float(w))
        else:
            edge_map[key] = min(50.0, float(w))

    asel = int(context['idx_salt'][0])
    aser = int(context['idx_salt'][1])
    ant_touch = [int(i) for i in context['idx_ant_touch']]
    post_touch = [int(i) for i in context['idx_post_touch']]
    awcl = int(context['idx_cue'][0])
    awcr = int(context['idx_cue'][1])
    motor_fwd = [int(i) for i in context['idx_motor_fwd']]
    motor_bwd = [int(i) for i in context['idx_motor_bwd']]
    motor_dorsal = [int(i) for i in context['idx_motor_dorsal']]
    motor_ventral = [int(i) for i in context['idx_motor_ventral']]

    set_cell(asel, 140.0, -70.0, -57.0, 0.09, 60.0, 0.0)
    set_cell(aser, 140.0, -70.0, -57.0, 0.09, 60.0, 0.0)
    for c in ant_touch:
        set_cell(c, 20.0, -70.0, -45.0, 0.30, 60.0, 0.0)
    for c in post_touch:
        set_cell(c, 20.0, -70.0, -45.0, 0.30, 60.0, 0.0)
    set_cell(awcl, 20.0, -70.0, -45.0, 0.30, 60.0, 0.0)
    set_cell(awcr, 20.0, -70.0, -45.0, 0.30, 60.0, 0.0)

    for c in motor_fwd:
        set_cell(c, 40.0, -45.0, -39.0, 0.25, 0.0, 10.0)
    for c in motor_bwd:
        set_cell(c, 40.0, -70.0, -45.0, 0.25, 0.0, 0.0)
    for c in motor_dorsal:
        set_cell(c, 25.0, -70.0, -40.0, 0.25, 0.0, 0.0)
    for c in motor_ventral:
        set_cell(c, 25.0, -70.0, -40.0, 0.25, 0.0, 0.0)

    asel_exc = alloc_exc()
    aser_exc = alloc_exc()
    asel_inh = alloc_inh()
    aser_inh = alloc_inh()
    set_cell(asel_exc, 25.0, -75.0, -50.0, 0.11, 0.0, 0.0)
    set_cell(aser_exc, 25.0, -75.0, -50.0, 0.11, 0.0, 0.0)
    set_cell(asel_inh, 25.0, -75.0, -50.0, 0.11, 0.0, 0.0)
    set_cell(aser_inh, 25.0, -75.0, -50.0, 0.11, 0.0, 0.0)
    add_chem(asel, asel_exc, 1.0)
    add_chem(aser, aser_exc, 1.0)
    add_chem(asel, asel_inh, 1.0)
    add_chem(aser, aser_inh, 1.0)

    no_down = alloc_inh()
    set_cell(no_down, 25.0, -35.0, -45.0, 0.30, 0.0, 15.0)

    turn_down = alloc_exc()
    td_out1 = alloc_exc()
    td_out2 = alloc_exc()
    set_cell(turn_down, 100.0, -40.0, -40.0, 0.70, 0.0, 13.8)
    set_relay(td_out1)
    set_relay(td_out2)
    add_chem(asel_exc, turn_down, 4.0)
    add_chem(aser_inh, turn_down, 4.0)
    add_chem(no_down, turn_down, 15.0)
    add_chem(turn_down, td_out1, 3.5)
    add_chem(td_out1, td_out2, 3.5)
    for m in motor_dorsal:
        add_chem(td_out2, m, 1.35)

    d_hi_set_in = alloc_inh()
    d_hi_rst_in = alloc_inh()
    rst_above80 = alloc_inh()
    set_cell(d_hi_set_in, 200.0, -75.0, -42.78, 0.80, 0.0, -15.0)
    set_cell(d_hi_rst_in, 200.0, -75.0, -43.83, 0.80, 0.0, -15.0)
    set_cell(rst_above80, 60.0, -35.0, -55.0, 0.80, 0.0, 15.0)
    add_chem(aser, d_hi_set_in, 4.0)
    add_chem(asel, d_hi_rst_in, 2.5)
    add_chem(d_hi_rst_in, rst_above80, 3.0)

    d_lo_set_in = alloc_inh()
    set_below20 = alloc_exc()
    d_lo_rst_in = alloc_inh()
    rst_below20 = alloc_inh()
    below20_l1 = alloc_exc()
    below20_l2 = alloc_exc()
    below20_inh = alloc_inh()
    set_cell(d_lo_set_in, 200.0, -75.0, -42.78, 0.80, 0.0, -15.0)
    set_cell(set_below20, 60.0, -70.0, -36.5, 0.80, 0.0, 0.0)
    set_cell(d_lo_rst_in, 200.0, -75.0, -43.83, 0.80, 0.0, -15.0)
    set_cell(rst_below20, 60.0, -35.0, -55.0, 0.80, 0.0, 15.0)
    set_latch(below20_l1)
    set_latch(below20_l2)
    set_relay(below20_inh)
    add_chem(asel, d_lo_set_in, 4.0)
    add_chem(d_lo_set_in, set_below20, 3.5)
    add_chem(aser, d_lo_rst_in, 2.5)
    add_chem(d_lo_rst_in, rst_below20, 3.0)
    add_chem(set_below20, below20_l1, 4.0)
    add_chem(below20_l1, below20_l2, 2.5)
    add_chem(below20_l2, below20_l1, 2.5)
    add_chem(rst_below20, below20_l1, 6.0)
    add_chem(rst_below20, below20_l2, 6.0)
    add_chem(below20_l2, below20_inh, 3.5)

    b_tfast = alloc_exc()
    b_tinh = alloc_inh()
    set_cell(b_tfast, 20.0, -70.0, -40.0, 0.30, 0.0, 0.0)
    set_cell(b_tinh, 40.0, -70.0, -45.0, 0.35, 0.0, 0.0)
    for c in ant_touch:
        add_chem(c, b_tfast, 1.5)
        add_chem(c, b_tinh, 2.0)

    g6_fast_gate = alloc_inh()
    g6_fast_exc = alloc_exc()
    set_cell(g6_fast_gate, 25.0, -35.0, -45.0, 0.30, 0.0, 15.0)
    set_cell(g6_fast_exc, 25.0, -35.0, -45.0, 0.30, 0.0, 15.0)
    add_chem(g6_fast_gate, g6_fast_exc, 10.0)
    for m in motor_fwd:
        add_chem(g6_fast_exc, m, 1.80)

    rev_inh = alloc_inh()
    set_relay(rev_inh)

    g1 = [alloc_exc() for k in range(9)]
    set_cell(g1[0], 100.0, -40.0, -40.0, 0.70, 0.0, 8.0)
    for k in range(1, 9):
        set_relay(g1[k])
    add_chem(aser_exc, g1[0], 4.0)
    add_chem(asel_inh, g1[0], 4.0)
    for k in range(1, 9):
        add_chem(g1[k - 1], g1[k], 3.5)
    for m in motor_dorsal:
        add_chem(g1[8], m, 1.35)

    g2 = [alloc_exc() for k in range(8)] + [alloc_inh()]
    set_relay(g2[0])
    set_latch(g2[1])
    set_latch(g2[2])
    set_cell(g2[3], 60.0, -70.0, -36.5, 0.80, 0.0, 0.0)
    set_latch(g2[4])
    set_latch(g2[5])
    set_relay(g2[6])
    set_relay(g2[7])
    set_relay(g2[8])
    add_chem(awcl, g2[0], 4.0)
    add_chem(g2[0], g2[1], 4.0)
    add_chem(g2[1], g2[2], 2.5)
    add_chem(g2[2], g2[1], 2.5)
    add_chem(g2[2], g2[3], 3.0)
    add_chem(d_hi_set_in, g2[3], 3.5)
    add_chem(g2[3], g2[4], 4.0)
    add_chem(g2[4], g2[5], 2.5)
    add_chem(g2[5], g2[4], 2.5)
    add_chem(rst_above80, g2[4], 6.0)
    add_chem(rst_above80, g2[5], 6.0)
    add_chem(g2[5], g2[6], 3.5)
    add_chem(g2[6], g2[7], 3.5)
    add_chem(g2[7], g2[8], 3.5)
    add_chem(g2[8], g1[0], 15.0)
    add_chem(g2[8], no_down, 10.0)

    g3 = [alloc_exc() for k in range(9)]
    for k in range(3):
        set_relay(g3[k])
    set_latch(g3[3])
    set_latch(g3[4])
    for k in range(5, 9):
        set_relay(g3[k])
    add_chem(awcr, g3[0], 4.0)
    add_chem(g3[0], g3[1], 3.5)
    add_chem(g3[1], g3[2], 3.5)
    add_chem(g3[2], g3[3], 4.0)
    add_chem(g3[3], g3[4], 2.5)
    add_chem(g3[4], g3[3], 2.5)
    add_chem(g3[4], g3[5], 3.5)
    add_chem(g3[5], g3[6], 3.5)
    add_chem(g3[6], g3[7], 3.5)
    add_chem(g3[7], g3[8], 3.5)
    add_chem(g3[8], set_below20, 3.0)

    g4 = [alloc_exc() for k in range(8)] + [alloc_inh()]
    for k in range(9):
        set_relay(g4[k])
    add_chem(g3[8], g4[0], 3.5)
    add_chem(below20_inh, g4[0], 10.0)
    for k in range(1, 9):
        add_chem(g4[k - 1], g4[k], 3.5)
    add_chem(g4[8], g1[0], 15.0)
    add_chem(g4[8], no_down, 10.0)

    g5 = [alloc_exc() for k in range(9)]
    set_relay(g5[0])
    set_relay(g5[1])
    set_latch(g5[2])
    set_latch(g5[3])
    for k in range(4, 9):
        set_relay(g5[k])
    for c in post_touch:
        add_chem(c, g5[0], 2.0)
    add_chem(g5[0], g5[1], 3.5)
    add_chem(g5[1], g5[2], 4.0)
    add_chem(g5[2], g5[3], 2.5)
    add_chem(g5[3], g5[2], 2.5)
    for k in range(4, 9):
        add_chem(g5[k - 1], g5[k], 3.5)
    for m in motor_fwd:
        add_chem(g5[8], m, 0.22)

    g6 = [alloc_exc() for k in range(8)] + [alloc_inh()]
    set_cell(g6[0], 250.0, -70.0, -50.0, 0.35, 0.0, 0.0)
    set_cell(g6[1], 25.0, -70.0, -40.0, 0.35, 0.0, 0.0)
    set_cell(g6[2], 250.0, -70.0, -50.0, 0.35, 0.0, 0.0)
    set_cell(g6[3], 25.0, -75.0, -28.0, 0.60, 0.0, -15.0)
    set_latch(g6[4])
    set_latch(g6[5])
    set_relay(g6[6])
    set_relay(g6[7])
    set_relay(g6[8])
    add_chem(b_tfast, g6[0], 4.0)
    add_chem(g6[0], g6[1], 3.5)
    add_chem(b_tinh, g6[1], 20.0)
    add_chem(g6[1], g6[2], 4.0)
    add_chem(b_tfast, g6[3], 1.5)
    add_chem(g6[2], g6[3], 1.5)
    add_chem(g6[3], g6[4], 4.0)
    add_chem(g6[4], g6[5], 2.5)
    add_chem(g6[5], g6[4], 2.5)
    add_chem(g6[5], g6[6], 3.5)
    add_chem(g6[6], g6[7], 3.5)
    add_chem(g6[7], g6[8], 3.5)
    add_chem(g6[8], g1[0], 15.0)
    add_chem(g6[8], no_down, 10.0)
    add_chem(g6[8], g6_fast_gate, 10.0)

    g7 = [alloc_exc() for k in range(8)] + [alloc_inh()]
    for k in range(9):
        set_relay(g7[k])
    for c in post_touch:
        add_chem(c, g7[0], 2.0)
    for k in range(1, 9):
        add_chem(g7[k - 1], g7[k], 3.5)
    add_chem(g7[8], g6[4], 6.0)
    add_chem(g7[8], g6[5], 6.0)

    g8 = [alloc_exc() for k in range(9)]
    set_relay(g8[0])
    set_cell(g8[1], 250.0, -70.0, -58.0, 0.75, 0.0, 0.0)
    set_cell(g8[2], 250.0, -70.0, -58.0, 0.75, 0.0, 0.0)
    set_cell(g8[3], 250.0, -70.0, -58.0, 0.75, 0.0, 0.0)
    for k in range(4, 9):
        set_relay(g8[k])
    for c in ant_touch:
        add_chem(c, g8[0], 1.5)
    add_chem(g8[0], g8[1], 6.0)
    add_chem(g8[1], g8[2], 6.0)
    add_chem(g8[2], g8[3], 6.0)
    for k in range(4, 9):
        add_chem(g8[k - 1], g8[k], 3.5)
    add_chem(g8[8], rev_inh, 3.5)
    for m in motor_bwd:
        add_chem(g8[8], m, 0.45)
    for m in motor_ventral:
        add_chem(g8[8], m, 2.5)
    for m in motor_fwd:
        add_chem(rev_inh, m, 8.0)
    for m in motor_dorsal:
        add_chem(rev_inh, m, 8.0)

    tau_m = np.clip(tau_m, 20.0, 250.0)
    e_leak = np.clip(e_leak, -75.0, -35.0)
    theta = np.clip(theta, -65.0, -15.0)
    beta = np.clip(beta, 0.05, 0.80)
    input_gain = np.where(input_mask, np.clip(input_gain, 0.0, 60.0), 0.0)
    bias = np.clip(bias, -15.0, 15.0)

    items = sorted(edge_map.items())
    chem_sources = np.array([k[0] for k, w in items], dtype=np.int32)
    chem_destinations = np.array([k[1] for k, w in items], dtype=np.int32)
    chem_weights = np.array([w for k, w in items], dtype=np.float64)

    gap_u = np.zeros(0, dtype=np.int32)
    gap_v = np.zeros(0, dtype=np.int32)
    gap_weights = np.zeros(0, dtype=np.float64)

    groups = [
        {'family': 'F1', 'cells': g1},
        {'family': 'F2', 'cells': g2},
        {'family': 'F3', 'cells': g3},
        {'family': 'F3', 'cells': g4},
        {'family': 'F4', 'cells': g5},
        {'family': 'F5', 'cells': g6},
        {'family': 'F5', 'cells': g7},
        {'family': 'F6', 'cells': g8},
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
        'chem_sources': chem_sources,
        'chem_destinations': chem_destinations,
        'chem_weights': chem_weights,
        'gap_u': gap_u,
        'gap_v': gap_v,
        'gap_weights': gap_weights,
        'groups': groups,
    }
