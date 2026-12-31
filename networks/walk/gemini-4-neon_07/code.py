def build(context):
    n = int(context['n'])
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)

    rest = np.full(n, -65.0, dtype=np.float64)
    reset = np.full(n, -70.0, dtype=np.float64)
    threshold = np.full(n, -60.0, dtype=np.float64)
    tau_m = np.full(n, 20.0, dtype=np.float64)
    tau_e = np.full(n, 10.0, dtype=np.float64)
    tau_i = np.full(n, 10.0, dtype=np.float64)
    tau_a = np.full(n, 100.0, dtype=np.float64)
    adapt_jump = np.zeros(n, dtype=np.float64)
    refractory = np.full(n, 2.0, dtype=np.float64)
    input_weight = np.zeros(n, dtype=np.float64)
    graded_gain = np.full(n, 10.0, dtype=np.float64)

    cursor = [int(context['idx_interneurons'][0])]
    edge_w = {}

    def alloc(count, sign_val, rest_v, thresh_v, tm_v, te_v, ti_v, gain_v):
        start = cursor[0]
        ids = list(range(start, start + count))
        cursor[0] = start + count
        for cid in ids:
            signs[cid] = sign_val
            rest[cid] = rest_v
            reset[cid] = max(-75.0, min(thresh_v - 3.0, rest_v - 5.0))
            threshold[cid] = thresh_v
            tau_m[cid] = tm_v
            tau_e[cid] = te_v
            tau_i[cid] = ti_v
            graded_gain[cid] = gain_v
        return ids

    def add_edge(src, dst, w):
        if src == dst or w <= 1e-9:
            return
        key = (int(src), int(dst))
        edge_w[key] = edge_w.get(key, 0.0) + float(w)

    def connect_pop(src_ids, dst_ids, g_target, r_ref, tau_syn_ms):
        if len(src_ids) == 0 or len(dst_ids) == 0 or g_target <= 0.0:
            return
        w = float(g_target) / (float(len(src_ids)) * float(r_ref) * (float(tau_syn_ms) / 1000.0))
        for s in src_ids:
            for d in dst_ids:
                if s != d:
                    add_edge(s, d, w)

    def connect_recurrent(pop_ids, g_target, r_ref, tau_syn_ms):
        m = len(pop_ids)
        if m <= 1 or g_target <= 0.0:
            return
        w = float(g_target) / (float(m - 1) * float(r_ref) * (float(tau_syn_ms) / 1000.0))
        for s in pop_ids:
            for d in pop_ids:
                if s != d:
                    add_edge(s, d, w)

    def inv3x3(mat):
        a00, a01, a02 = mat[0][0], mat[0][1], mat[0][2]
        a10, a11, a12 = mat[1][0], mat[1][1], mat[1][2]
        a20, a21, a22 = mat[2][0], mat[2][1], mat[2][2]
        c00 = a11 * a22 - a12 * a21
        c01 = -(a10 * a22 - a12 * a20)
        c02 = a10 * a21 - a11 * a20
        c10 = -(a01 * a22 - a02 * a21)
        c11 = a00 * a22 - a02 * a20
        c12 = -(a00 * a21 - a01 * a20)
        c20 = a01 * a12 - a02 * a11
        c21 = -(a00 * a12 - a02 * a10)
        c22 = a00 * a11 - a01 * a10
        det = a00 * c00 + a01 * c01 + a02 * c02
        inv_det = 1.0 / det
        return [
            [c00 * inv_det, c10 * inv_det, c20 * inv_det],
            [c01 * inv_det, c11 * inv_det, c21 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ]

    def dge_for_torque(tau_mag, ge_base):
        if tau_mag <= 1e-6:
            return 0.0
        dv = float(tau_mag) / 1.5
        b = 1.0 + float(ge_base)
        denom = max(5.0, 60.0 - b * dv)
        return (b * b * dv) / denom

    # 1. Configure sensory cells (0..233)
    for cid in range(0, 84):
        signs[cid] = 1
        rest[cid] = -65.0
        reset[cid] = -70.0
        threshold[cid] = -60.0
        tau_m[cid] = 5.0
        tau_e[cid] = 15.0
        input_weight[cid] = 0.60
        graded_gain[cid] = 10.0

    for cid in range(84, 168):
        signs[cid] = 1
        rest[cid] = -65.0
        reset[cid] = -70.0
        threshold[cid] = -60.0
        tau_m[cid] = 5.0
        tau_e[cid] = 10.0
        input_weight[cid] = 1.50
        graded_gain[cid] = 10.0

    cue0_gloms = [6, 17, 20]
    cue1_gloms = [10, 15, 21]
    a_gloms = [4, 8, 11, 18]
    b_gloms = [2, 3, 7, 19]

    cue0_cells = []
    for g in cue0_gloms:
        cue0_cells.append(180 + g)
        cue0_cells.append(203 + g)
    cue1_cells = []
    for g in cue1_gloms:
        cue1_cells.append(180 + g)
        cue1_cells.append(203 + g)

    for cid in cue0_cells + cue1_cells:
        signs[cid] = 1
        rest[cid] = -65.0
        reset[cid] = -70.0
        threshold[cid] = -50.0
        tau_m[cid] = 80.0
        tau_e[cid] = 20.0
        input_weight[cid] = 0.85
        graded_gain[cid] = 10.0

    a_left_cells = [180 + g for g in a_gloms]
    a_right_cells = [203 + g for g in a_gloms]
    b_left_cells = [180 + g for g in b_gloms]
    b_right_cells = [203 + g for g in b_gloms]

    for cid in a_left_cells + a_right_cells + b_left_cells + b_right_cells:
        signs[cid] = 1
        rest[cid] = -63.5
        reset[cid] = -68.5
        threshold[cid] = -60.0
        tau_m[cid] = 80.0
        tau_e[cid] = 20.0
        input_weight[cid] = 0.90
        graded_gain[cid] = 15.0

    eye_cells = list(range(226, 234))
    for cid in eye_cells:
        signs[cid] = 1
        rest[cid] = -65.0
        reset[cid] = -70.0
        threshold[cid] = -60.0
        tau_m[cid] = 10.0
        tau_e[cid] = 10.0
        input_weight[cid] = 2.0
        graded_gain[cid] = 10.0

    # 2. Configure motor cells (234..401)
    motor_pools = context['motor_pool_cells']
    for cid in range(234, 402):
        signs[cid] = 1
        rest[cid] = -60.0
        reset[cid] = -65.0
        threshold[cid] = -55.0
        tau_m[cid] = 6.0
        tau_e[cid] = 6.0
        tau_i[cid] = 6.0
        graded_gain[cid] = 10.0

    # 3. Tonic excitatory and inhibitory reference pools
    tonic_exc = alloc(16, 1, -65.0, -60.0, 5.0, 10.0, 10.0, 30.0)
    tonic_inh = alloc(16, -1, -65.0, -60.0, 5.0, 10.0, 10.0, 30.0)
    vel_cells = list(range(84, 168))
    connect_pop(vel_cells, tonic_exc, 4.0, 178.0, 10.0)
    connect_pop(vel_cells, tonic_inh, 4.0, 178.0, 10.0)

    # 4. Looming detector, hotspot park detector, and walking gate
    loom_inh = alloc(12, -1, -65.0, -55.0, 15.0, 10.0, 10.0, 20.0)
    connect_pop(eye_cells, loom_inh, 4.0, 250.0, 10.0)

    park_a = alloc(8, 1, -60.0, -50.0, 40.0, 20.0, 20.0, 20.0)
    park_b = alloc(8, 1, -60.0, -50.0, 40.0, 20.0, 20.0, 20.0)
    park_inh = alloc(12, -1, -65.0, -55.0, 30.0, 20.0, 10.0, 30.0)
    connect_pop(park_a, park_inh, 1.5, 30.0, 20.0)
    connect_pop(park_b, park_inh, 1.5, 30.0, 20.0)

    walk_go = alloc(12, 1, -65.0, -60.0, 20.0, 10.0, 20.0, 15.0)
    connect_pop(tonic_exc, walk_go, 1.5, 300.0, 10.0)
    connect_pop(loom_inh, walk_go, 8.0, 300.0, 20.0)
    connect_pop(park_inh, walk_go, 8.0, 300.0, 20.0)

    # 5. Autonomous 4-stage quadrature ring CPG (E0 -> E1 -> E2 -> E3 -> E0, ~1.95 Hz)
    # Each inhibitory pool I_k suppresses previous stage E_{k-1} and opposite stage E_{k+2}
    cpg_e = [
        alloc(8, 1, -63.2, -60.0, 45.0, 10.0, 32.0, 40.0),
        alloc(8, 1, -66.0, -60.0, 45.0, 10.0, 38.0, 40.0),
        alloc(8, 1, -66.0, -60.0, 45.0, 10.0, 38.0, 40.0),
        alloc(8, 1, -66.0, -60.0, 45.0, 10.0, 38.0, 40.0),
    ]
    cpg_i = [
        alloc(8, -1, -65.0, -60.0, 8.0, 7.0, 10.0, 40.0),
        alloc(8, -1, -65.0, -60.0, 8.0, 7.0, 10.0, 40.0),
        alloc(8, -1, -65.0, -60.0, 8.0, 7.0, 10.0, 40.0),
        alloc(8, -1, -65.0, -60.0, 8.0, 7.0, 10.0, 40.0),
    ]
    for k in range(4):
        ti_dst = 32.0 if k == 0 else 38.0
        connect_pop(walk_go, cpg_e[k], 0.55, 300.0, 10.0)
        connect_pop(cpg_e[k], cpg_i[k], 0.80, 300.0, 7.0)
        connect_pop(cpg_i[(k + 1) % 4], cpg_e[k], 5.0, 300.0, ti_dst)
        connect_pop(cpg_i[(k + 2) % 4], cpg_e[k], 5.0, 300.0, ti_dst)

    # Symmetric phase readouts with double-support handover and strict anti-double-lift interlock
    z_lift_a = alloc(8, 1, -65.0, -60.0, 15.0, 10.0, 10.0, 15.0)
    z_lift_b = alloc(8, 1, -65.0, -60.0, 15.0, 10.0, 10.0, 15.0)
    x_a = alloc(8, 1, -65.0, -60.0, 10.0, 10.0, 10.0, 15.0)
    x_b = alloc(8, 1, -65.0, -60.0, 10.0, 10.0, 10.0, 15.0)

    connect_pop(cpg_e[0], z_lift_a, 0.90, 300.0, 10.0)
    connect_pop(cpg_i[1], z_lift_a, 4.00, 300.0, 10.0)
    connect_pop(cpg_i[2], z_lift_a, 4.00, 300.0, 10.0)

    connect_pop(cpg_e[2], z_lift_b, 0.90, 300.0, 10.0)
    connect_pop(cpg_i[3], z_lift_b, 4.00, 300.0, 10.0)
    connect_pop(cpg_i[0], z_lift_b, 4.00, 300.0, 10.0)

    connect_pop(cpg_e[0], x_a, 0.90, 300.0, 10.0)
    connect_pop(cpg_e[1], x_a, 0.90, 300.0, 10.0)
    connect_pop(cpg_i[2], x_a, 4.00, 300.0, 10.0)
    connect_pop(cpg_i[3], x_a, 4.00, 300.0, 10.0)

    connect_pop(cpg_e[2], x_b, 0.90, 300.0, 10.0)
    connect_pop(cpg_e[3], x_b, 0.90, 300.0, 10.0)
    connect_pop(cpg_i[0], x_b, 4.00, 300.0, 10.0)
    connect_pop(cpg_i[1], x_b, 4.00, 300.0, 10.0)

    # Left and right stride relays modulated by gentle proportional steering brakes
    x_a_l = alloc(8, 1, -65.0, -60.0, 10.0, 10.0, 10.0, 10.0)
    x_b_l = alloc(8, 1, -65.0, -60.0, 10.0, 10.0, 10.0, 10.0)
    x_a_r = alloc(8, 1, -65.0, -60.0, 10.0, 10.0, 10.0, 10.0)
    x_b_r = alloc(8, 1, -65.0, -60.0, 10.0, 10.0, 10.0, 10.0)

    connect_pop(x_a, x_a_l, 0.75, 300.0, 10.0)
    connect_pop(x_a, x_a_r, 0.75, 300.0, 10.0)
    connect_pop(x_b, x_b_l, 0.75, 300.0, 10.0)
    connect_pop(x_b, x_b_r, 0.75, 300.0, 10.0)

    brake_l = alloc(8, -1, -65.0, -60.0, 20.0, 15.0, 10.0, 10.0)
    brake_r = alloc(8, -1, -65.0, -60.0, 20.0, 15.0, 10.0, 10.0)
    connect_pop(brake_l, x_a_l, 0.75, 200.0, 10.0)
    connect_pop(brake_l, x_b_l, 0.75, 200.0, 10.0)
    connect_pop(brake_r, x_a_r, 0.75, 200.0, 10.0)
    connect_pop(brake_r, x_b_r, 0.75, 200.0, 10.0)

    # 6. Tristable recurrent working memory (OFF / Mem0 / Mem1)
    mem0 = alloc(16, 1, -65.0, -50.0, 60.0, 20.0, 20.0, 15.0)
    mem1 = alloc(16, 1, -65.0, -50.0, 60.0, 20.0, 20.0, 15.0)
    mem_inh0 = alloc(8, -1, -65.0, -55.0, 10.0, 10.0, 10.0, 20.0)
    mem_inh1 = alloc(8, -1, -65.0, -55.0, 10.0, 10.0, 10.0, 20.0)

    connect_recurrent(mem0, 2.00, 300.0, 20.0)
    connect_recurrent(mem1, 2.00, 300.0, 20.0)
    connect_pop(cue0_cells, mem0, 0.80, 54.5, 20.0)
    connect_pop(cue1_cells, mem1, 0.80, 54.5, 20.0)
    connect_pop(mem0, mem_inh0, 2.0, 300.0, 10.0)
    connect_pop(mem1, mem_inh1, 2.0, 300.0, 10.0)
    connect_pop(mem_inh0, mem1, 6.0, 300.0, 20.0)
    connect_pop(mem_inh1, mem0, 6.0, 300.0, 20.0)

    # 7. Low-ripple matched excitatory/inhibitory odour relays and comparators
    exc_al = alloc(8, 1, -63.5, -60.0, 80.0, 20.0, 10.0, 15.0)
    exc_ar = alloc(8, 1, -63.5, -60.0, 80.0, 20.0, 10.0, 15.0)
    exc_bl = alloc(8, 1, -63.5, -60.0, 80.0, 20.0, 10.0, 15.0)
    exc_br = alloc(8, 1, -63.5, -60.0, 80.0, 20.0, 10.0, 15.0)
    inh_al = alloc(8, -1, -63.5, -60.0, 80.0, 20.0, 10.0, 15.0)
    inh_ar = alloc(8, -1, -63.5, -60.0, 80.0, 20.0, 10.0, 15.0)
    inh_bl = alloc(8, -1, -63.5, -60.0, 80.0, 20.0, 10.0, 15.0)
    inh_br = alloc(8, -1, -63.5, -60.0, 80.0, 20.0, 10.0, 15.0)

    connect_pop(a_left_cells, exc_al, 0.40, 255.1, 20.0)
    connect_pop(a_left_cells, inh_al, 0.40, 255.1, 20.0)
    connect_pop(a_right_cells, exc_ar, 0.40, 255.1, 20.0)
    connect_pop(a_right_cells, inh_ar, 0.40, 255.1, 20.0)
    connect_pop(b_left_cells, exc_bl, 0.40, 255.1, 20.0)
    connect_pop(b_left_cells, inh_bl, 0.40, 255.1, 20.0)
    connect_pop(b_right_cells, exc_br, 0.40, 255.1, 20.0)
    connect_pop(b_right_cells, inh_br, 0.40, 255.1, 20.0)

    # Wire hotspot park detectors (trigger strictly inside remembered target hotspot, x >= 15.5 mm)
    connect_pop(tonic_inh, park_a, 2.90, 300.0, 20.0)
    connect_pop(mem0, park_a, 0.70, 300.0, 20.0)
    connect_pop(exc_al, park_a, 0.72, 219.6, 20.0)
    connect_pop(exc_ar, park_a, 0.72, 219.6, 20.0)

    connect_pop(tonic_inh, park_b, 2.90, 300.0, 20.0)
    connect_pop(mem1, park_b, 0.70, 300.0, 20.0)
    connect_pop(exc_bl, park_b, 0.72, 219.6, 20.0)
    connect_pop(exc_br, park_b, 0.72, 219.6, 20.0)

    # Conductance-balanced comparators: target attraction + half-weight distractor repulsion
    # Exact common-mode cancellation at threshold -55 mV (ci / ce = 55 / 25 = 2.2)
    steer_l_a = alloc(8, 1, -60.0, -55.0, 40.0, 20.0, 20.0, 30.0)
    steer_r_a = alloc(8, 1, -60.0, -55.0, 40.0, 20.0, 20.0, 30.0)
    steer_l_b = alloc(8, 1, -60.0, -55.0, 40.0, 20.0, 20.0, 30.0)
    steer_r_b = alloc(8, 1, -60.0, -55.0, 40.0, 20.0, 20.0, 30.0)

    for pop_s, mem_p, exc_pref, inh_opp, exc_dist_opp, inh_dist_pref in [
        (steer_l_a, mem0, exc_al, inh_ar, exc_br, inh_bl),
        (steer_r_a, mem0, exc_ar, inh_al, exc_bl, inh_br),
        (steer_l_b, mem1, exc_bl, inh_br, exc_ar, inh_al),
        (steer_r_b, mem1, exc_br, inh_bl, exc_al, inh_ar),
    ]:
        connect_pop(tonic_inh, pop_s, 2.20, 300.0, 20.0)
        connect_pop(mem_p, pop_s, 0.960, 300.0, 20.0)
        connect_pop(exc_pref, pop_s, 1.40, 100.0, 20.0)
        connect_pop(inh_opp, pop_s, 3.08, 100.0, 20.0)
        connect_pop(exc_dist_opp, pop_s, 0.70, 100.0, 20.0)
        connect_pop(inh_dist_pref, pop_s, 1.54, 100.0, 20.0)

    connect_pop(steer_l_a, brake_l, 0.45, 150.0, 15.0)
    connect_pop(steer_l_b, brake_l, 0.45, 150.0, 15.0)
    connect_pop(steer_r_a, brake_r, 0.45, 150.0, 15.0)
    connect_pop(steer_r_b, brake_r, 0.45, 150.0, 15.0)

    # 8. Motor layer: linear proprioceptive joint stiffness, roll/pitch-balanced gravity support, tripod gait
    all_motor_cells = list(range(234, 402))
    connect_pop(tonic_exc, all_motor_cells, 0.080, 300.0, 6.0)

    for a in range(42):
        pos_pool = [int(motor_pools[2 * a, 0]), int(motor_pools[2 * a, 1])]
        neg_pool = [int(motor_pools[2 * a + 1, 0]), int(motor_pools[2 * a + 1, 1])]
        for mcid in pos_pool:
            add_edge(2 * a + 1, mcid, 0.0968)
        for mcid in neg_pool:
            add_edge(2 * a, mcid, 0.0968)

    def add_motor_dge(src_pop, r_ref, joint_idx, pool_sign, dge_val):
        if dge_val <= 1e-6:
            return
        pool_idx = 2 * joint_idx if pool_sign > 0 else 2 * joint_idx + 1
        dst_cells = [int(motor_pools[pool_idx, 0]), int(motor_pools[pool_idx, 1])]
        connect_pop(src_pop, dst_cells, dge_val, r_ref, 6.0)

    jac_all = context['foot_jacobian_mm_per_rad']
    ge_0 = 0.1509
    k_total = 25.0
    tripod_a_legs = set([0, 2, 4])
    f_stand_by_pair = [1.6, 1.6, 1.4]
    f_press_by_pair = [0.6, 1.5, 1.2]
    dz_lift_by_pair = [0.23, 0.29, 0.35]
    dx_amp = 0.18

    for leg in range(6):
        j0 = 7 * leg
        jmat = jac_all[leg, :, j0:j0 + 7]
        gram = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for r in range(3):
            for c in range(3):
                sval = 0.0
                for col in range(7):
                    sval += float(jmat[r, col]) * float(jmat[c, col])
                gram[r][c] = sval
        ginv = inv3x3(gram)

        pinv_x = [0.0] * 7
        pinv_z = [0.0] * 7
        for col in range(7):
            px = 0.0
            pz = 0.0
            for r in range(3):
                jval = float(jmat[r, col])
                px += jval * ginv[r][0]
                pz += jval * ginv[r][2]
            pinv_x[col] = px
            pinv_z[col] = pz

        pair_idx = leg % 3
        is_left = leg < 3
        in_tripod_a = leg in tripod_a_legs
        f_stand = f_stand_by_pair[pair_idx]
        f_press = f_press_by_pair[pair_idx]
        dz_lift = dz_lift_by_pair[pair_idx]

        z_lift_pop = z_lift_a if in_tripod_a else z_lift_b
        z_press_pop = z_lift_b if in_tripod_a else z_lift_a
        if in_tripod_a:
            x_pro_pop = x_a_l if is_left else x_a_r
            x_ret_pop = x_b_l if is_left else x_b_r
        else:
            x_pro_pop = x_b_l if is_left else x_b_r
            x_ret_pop = x_a_l if is_left else x_a_r

        for col in range(7):
            joint_idx = j0 + col
            jz = float(jmat[2, col])
            tau_stand = -jz * f_stand
            tau_press = -jz * f_press
            tau_up = k_total * pinv_z[col] * dz_lift
            tau_x = k_total * pinv_x[col] * dx_amp

            sgn_stand = 1 if tau_stand >= 0.0 else -1
            dge_stand = dge_for_torque(abs(tau_stand), ge_0)
            dge_stand_plus_press = dge_for_torque(abs(tau_stand) + abs(tau_press), ge_0)
            dge_press = max(0.0, dge_stand_plus_press - dge_stand)

            add_motor_dge(tonic_exc, 300.0, joint_idx, sgn_stand, dge_stand)
            add_motor_dge(z_press_pop, 300.0, joint_idx, sgn_stand, dge_press)

            # During swing, cancel standing torque on opposite pool and apply upward lift
            add_motor_dge(z_lift_pop, 300.0, joint_idx, -sgn_stand, dge_stand)
            sgn_up = 1 if tau_up >= 0.0 else -1
            dge_up = dge_for_torque(abs(tau_up), ge_0 + dge_stand)
            add_motor_dge(z_lift_pop, 300.0, joint_idx, sgn_up, dge_up)

            # Protraction and retraction stride
            sgn_x = 1 if tau_x >= 0.0 else -1
            dge_x = dge_for_torque(abs(tau_x), ge_0 + 0.5 * dge_stand)
            add_motor_dge(x_pro_pop, 228.6, joint_idx, sgn_x, dge_x)
            add_motor_dge(x_ret_pop, 228.6, joint_idx, -sgn_x, dge_x)

    sorted_keys = sorted(edge_w.keys())
    sources = np.zeros(len(sorted_keys), dtype=np.int32)
    destinations = np.zeros(len(sorted_keys), dtype=np.int32)
    weights = np.zeros(len(sorted_keys), dtype=np.float64)
    for idx, key in enumerate(sorted_keys):
        sources[idx] = key[0]
        destinations[idx] = key[1]
        weights[idx] = min(10.0, max(1e-6, edge_w[key]))

    parameters = {
        'rest': rest,
        'reset': reset,
        'threshold': threshold,
        'tau_m': tau_m,
        'tau_e': tau_e,
        'tau_i': tau_i,
        'tau_a': tau_a,
        'adapt_jump': adapt_jump,
        'refractory': refractory,
        'input_weight': input_weight,
        'graded_gain': graded_gain,
    }

    return {
        'kind': kind,
        'signs': signs,
        'parameters': parameters,
        'sources': sources,
        'destinations': destinations,
        'weights': weights,
    }