def build(context):
    n = int(context['n'])
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)

    rest = np.full(n, -65.0, dtype=np.float64)
    reset = np.full(n, -72.0, dtype=np.float64)
    threshold = np.full(n, -58.0, dtype=np.float64)
    tau_m = np.full(n, 20.0, dtype=np.float64)
    tau_e = np.full(n, 10.0, dtype=np.float64)
    tau_i = np.full(n, 10.0, dtype=np.float64)
    tau_a = np.full(n, 100.0, dtype=np.float64)
    adapt_jump = np.zeros(n, dtype=np.float64)
    refractory = np.full(n, 2.0, dtype=np.float64)
    input_weight = np.zeros(n, dtype=np.float64)
    graded_gain = np.full(n, 10.0, dtype=np.float64)

    syn_map = {}

    def add_syn(src, dst, w):
        if src == dst or w <= 0.0:
            return
        key = (int(src), int(dst))
        prev = syn_map.get(key, 0.0)
        syn_map[key] = min(10.0, prev + float(w))

    def connect_all(srcs, dsts, w):
        for s in srcs:
            for d in dsts:
                add_syn(s, d, w)

    def set_group(ids, sign, v_rest, v_thr, tm, te, ti, gain):
        for i in ids:
            signs[i] = sign
            rest[i] = v_rest
            reset[i] = min(-72.0, v_thr - 3.0)
            threshold[i] = v_thr
            tau_m[i] = tm
            tau_e[i] = te
            tau_i[i] = ti
            graded_gain[i] = gain

    inter = context['idx_interneurons']
    cursor = [0]

    def alloc(count, sign, v_rest, v_thr, tm, te, ti, gain):
        start = cursor[0]
        ids = [int(inter[start + k]) for k in range(count)]
        cursor[0] = start + count
        set_group(ids, sign, v_rest, v_thr, tm, te, ti, gain)
        return ids

    # 1. SENSORY CELLS (0..233)
    # Joint angle sensors (0..83): low-ripple linear encoders (w_in=0.6, tau_e=10 ms)
    for i in range(84):
        signs[i] = 1
        rest[i] = -65.0
        reset[i] = -72.0
        threshold[i] = -60.0
        tau_m[i] = 5.0
        tau_e[i] = 10.0
        tau_i[i] = 10.0
        input_weight[i] = 0.6
        graded_gain[i] = 10.0

    # Joint velocity sensors (84..167): constant pair-sum powers tonic DC rail
    for i in range(84, 168):
        signs[i] = 1
        rest[i] = -65.0
        reset[i] = -72.0
        threshold[i] = -60.0
        tau_m[i] = 20.0
        tau_e[i] = 10.0
        tau_i[i] = 10.0
        input_weight[i] = 1.5
        graded_gain[i] = 10.0

    # Foot contact sensors (168..179): unused
    for i in range(168, 180):
        input_weight[i] = 0.0

    # Antenna glomeruli (180..225): slow low-ripple linear filters (w_in=1.2, tau_m=80 ms)
    for i in range(180, 226):
        signs[i] = 1
        rest[i] = -65.0
        reset[i] = -72.0
        threshold[i] = -60.0
        tau_m[i] = 80.0
        tau_e[i] = 20.0
        tau_i[i] = 20.0
        input_weight[i] = 1.2
        graded_gain[i] = 12.0

    # Eye looming sensors (226..233): fast, silent at looming=0
    for i in range(226, 234):
        signs[i] = 1
        rest[i] = -65.0
        reset[i] = -72.0
        threshold[i] = -56.0
        tau_m[i] = 10.0
        tau_e[i] = 10.0
        tau_i[i] = 10.0
        input_weight[i] = 0.8
        graded_gain[i] = 15.0

    # 2. MOTOR CELLS (234..401)
    motor_pool_cells = context['motor_pool_cells']
    for i in range(234, 402):
        signs[i] = 1
        rest[i] = -64.0
        reset[i] = -72.0
        threshold[i] = -60.0
        tau_m[i] = 5.0
        tau_e[i] = 5.0
        tau_i[i] = 5.0
        graded_gain[i] = 22.0

    # 3. TONIC DC POWER RAIL, ACTIVE JOINT STIFFNESS & ARREST HUB
    tonic_e = alloc(8, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 50.0)
    connect_all(range(84, 168), tonic_e, 0.04)

    # Symmetric motor bias (em_bias=0.065) + local active stiffness (k_active=31.1, k_tot=41.1)
    w_mbias = 0.065 / (8.0 * 300.0 * 0.005)
    connect_all(tonic_e, range(234, 402), w_mbias)

    w_stiff = 0.115
    for a in range(42):
        s_pos = 2 * a
        s_neg = 2 * a + 1
        p_pos = [int(motor_pool_cells[2 * a, 0]), int(motor_pool_cells[2 * a, 1])]
        p_neg = [int(motor_pool_cells[2 * a + 1, 0]), int(motor_pool_cells[2 * a + 1, 1])]
        connect_all([s_pos], p_neg, w_stiff)
        connect_all([s_neg], p_pos, w_stiff)

    arrest_i = alloc(4, -1, -65.0, -52.0, 10.0, 10.0, 10.0, 60.0)
    connect_all(range(226, 234), arrest_i, 0.15)

    # 4. 4-PHASE QUADRATURE CPG (~2.9 Hz, tiny 2% startup asymmetry preserves straight yaw)
    te_cpg = 16.0
    cpg_a = [
        alloc(4, 1, -65.0, -56.333, 50.5 if k == 0 else 52.0, te_cpg, te_cpg, 18.0)
        for k in range(4)
    ]
    cpg_be = [alloc(4, 1, -65.0, -56.5, 50.0, te_cpg, te_cpg, 33.333) for k in range(4)]
    cpg_bi = [alloc(4, -1, -65.0, -56.5, 50.0, te_cpg, te_cpg, 33.333) for k in range(4)]

    s_tonic = 8.0 * 300.0 * (te_cpg / 1000.0)
    s_cpg = 4.0 * 150.0 * (te_cpg / 1000.0)

    for k in range(4):
        connect_all(tonic_e, cpg_a[k], 0.354 / s_tonic)
        connect_all(cpg_be[(k - 1) % 4], cpg_a[k], 0.50 / s_cpg)
        connect_all(cpg_bi[(k + 1) % 4], cpg_a[k], 0.75 / s_cpg)
        connect_all(cpg_a[k], cpg_be[k], 0.25 / s_cpg)
        connect_all(cpg_a[k], cpg_bi[k], 0.25 / s_cpg)
        connect_all(arrest_i, cpg_a[k], 0.45)
        connect_all(arrest_i, cpg_be[k], 0.45)
        connect_all(arrest_i, cpg_bi[k], 0.45)

    # Non-overlapping tripod lift relays (~35% swing / 65% stance with 6-leg double support)
    lift_a = alloc(4, 1, -65.0, -51.5, 10.0, 10.0, 10.0, 30.0)
    lift_b = alloc(4, 1, -65.0, -51.5, 10.0, 10.0, 10.0, 30.0)
    connect_all(cpg_be[0], lift_a, 0.055)
    connect_all(cpg_bi[2], lift_a, 0.085)
    connect_all(arrest_i, lift_a, 0.30)
    connect_all(cpg_be[2], lift_b, 0.055)
    connect_all(cpg_bi[0], lift_b, 0.085)
    connect_all(arrest_i, lift_b, 0.30)

    # 5. DIFFERENTIAL STRIDE RELAYS
    stride_l_a_fwd = alloc(4, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 15.0)
    stride_l_a_bwd = alloc(4, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 15.0)
    stride_l_b_fwd = alloc(4, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 15.0)
    stride_l_b_bwd = alloc(4, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 15.0)

    stride_r_a_fwd = alloc(4, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 15.0)
    stride_r_a_bwd = alloc(4, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 15.0)
    stride_r_b_fwd = alloc(4, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 15.0)
    stride_r_b_bwd = alloc(4, 1, -65.0, -58.0, 10.0, 10.0, 10.0, 15.0)

    w_cpg_stride = 0.035
    w_cpg_anti = 0.025
    connect_all(cpg_be[1], stride_l_a_fwd, w_cpg_stride)
    connect_all(cpg_bi[3], stride_l_a_fwd, w_cpg_anti)
    connect_all(cpg_be[3], stride_l_a_bwd, w_cpg_stride)
    connect_all(cpg_bi[1], stride_l_a_bwd, w_cpg_anti)
    connect_all(cpg_be[3], stride_l_b_fwd, w_cpg_stride)
    connect_all(cpg_bi[1], stride_l_b_fwd, w_cpg_anti)
    connect_all(cpg_be[1], stride_l_b_bwd, w_cpg_stride)
    connect_all(cpg_bi[3], stride_l_b_bwd, w_cpg_anti)

    connect_all(cpg_be[1], stride_r_a_fwd, w_cpg_stride)
    connect_all(cpg_bi[3], stride_r_a_fwd, w_cpg_anti)
    connect_all(cpg_be[3], stride_r_a_bwd, w_cpg_stride)
    connect_all(cpg_bi[1], stride_r_a_bwd, w_cpg_anti)
    connect_all(cpg_be[3], stride_r_b_fwd, w_cpg_stride)
    connect_all(cpg_bi[1], stride_r_b_fwd, w_cpg_anti)
    connect_all(cpg_be[1], stride_r_b_bwd, w_cpg_stride)
    connect_all(cpg_bi[3], stride_r_b_bwd, w_cpg_anti)

    for pool in [
        stride_l_a_fwd, stride_l_a_bwd, stride_l_b_fwd, stride_l_b_bwd,
        stride_r_a_fwd, stride_r_a_bwd, stride_r_b_fwd, stride_r_b_bwd,
    ]:
        connect_all(arrest_i, pool, 0.25)

    # 6. LEVEL-POSTURE, REAR-MARGIN-ENLARGED PSEUDOINVERSE GAIT DRIVE
    foot_jac = context['foot_jacobian_mm_per_rad']
    em0 = 0.1036
    alpha_m = 1.0 + em0
    c_m = 211.2 / alpha_m

    def add_motor_drive(srcs, peak_hz, joint_idx, torque_val):
        t_abs = abs(float(torque_val))
        if t_abs < 1e-4:
            return
        t_eff = min(t_abs, 24.0)
        delta_em = alpha_m * t_eff / (c_m - t_eff)
        w = delta_em / (0.005 * len(srcs) * peak_hz)
        pool_idx = 2 * joint_idx if torque_val > 0.0 else 2 * joint_idx + 1
        dsts = [int(motor_pool_cells[pool_idx, 0]), int(motor_pool_cells[pool_idx, 1])]
        connect_all(srcs, dsts, w)

    tripod_a = [0, 4, 2]
    left_legs = [0, 1, 2]
    k_tot = 41.1

    # Coplanar standing feet (~1.25 mm height), rear-shifted mid/hind feet for static pitch stability,
    # slightly widened lateral stance, modest 3-leg sag compensation, ~0.25 mm swing clearance
    dx_stand_by_pair = [0.0, -0.10, -0.15]
    dy_stand_by_pair = [0.08, 0.08, 0.08]
    dz_stand_by_pair = [-0.28, -0.22, -0.18]
    dz_stance_by_pair = [-0.14, -0.16, -0.18]
    dz_lift_by_pair = [0.39, 0.46, 0.54]
    dx_stride_by_pair = [0.22, 0.22, 0.22]

    for leg in range(6):
        pair = leg % 3
        j_blk = foot_jac[leg, :, 7 * leg:7 * leg + 7]
        jx = j_blk[0]
        jy = j_blk[1]
        jz = j_blk[2]

        g00 = float(np.sum(jx * jx)) + 0.15
        g11 = float(np.sum(jy * jy)) + 0.15
        g22 = float(np.sum(jz * jz)) + 0.15
        g01 = float(np.sum(jx * jy))
        g02 = float(np.sum(jx * jz))
        g12 = float(np.sum(jy * jz))

        c00 = g11 * g22 - g12 * g12
        c01 = -(g01 * g22 - g12 * g02)
        c02 = g01 * g12 - g11 * g02
        det = g00 * c00 + g01 * c01 + g02 * c02

        c10 = c01
        c11 = g00 * g22 - g02 * g02
        c12 = -(g00 * g12 - g01 * g02)

        c20 = c02
        c21 = c12
        c22 = g00 * g11 - g01 * g01

        vx = (c00 * jx + c01 * jy + c02 * jz) / det
        vy = (c10 * jx + c11 * jy + c12 * jz) / det
        vz = (c20 * jx + c21 * jy + c22 * jz) / det

        in_a = leg in tripod_a
        is_left = leg in left_legs
        dy_sign = 1.0 if is_left else -1.0

        tau_stand = k_tot * (
            dx_stand_by_pair[pair] * vx
            + (dy_sign * dy_stand_by_pair[pair]) * vy
            + dz_stand_by_pair[pair] * vz
        )
        tau_stance = (k_tot * dz_stance_by_pair[pair]) * vz
        tau_lift = (k_tot * dz_lift_by_pair[pair]) * vz
        tau_fwd = (k_tot * dx_stride_by_pair[pair]) * vx
        tau_bwd = -(k_tot * dx_stride_by_pair[pair]) * vx

        lift_src = lift_a if in_a else lift_b
        stance_src = lift_b if in_a else lift_a

        if is_left:
            fwd_src = stride_l_a_fwd if in_a else stride_l_b_fwd
            bwd_src = stride_l_a_bwd if in_a else stride_l_b_bwd
        else:
            fwd_src = stride_r_a_fwd if in_a else stride_r_b_fwd
            bwd_src = stride_r_a_bwd if in_a else stride_r_b_bwd

        for j in range(7):
            a = 7 * leg + j
            add_motor_drive(tonic_e, 300.0, a, float(tau_stand[j]))
            add_motor_drive(stance_src, 300.0, a, float(tau_stance[j]))
            add_motor_drive(lift_src, 300.0, a, float(tau_lift[j]))
            add_motor_drive(fwd_src, 183.0, a, float(tau_fwd[j]))
            add_motor_drive(bwd_src, 183.0, a, float(tau_bwd[j]))

    # 7. CUE DETECTION & BISTABLE WORKING MEMORY (M0: cue0->A, M1: cue1->B)
    cue0_gloms = [6, 13, 17, 20]
    cue1_gloms = [10, 15, 21, 22]
    a_gloms = [4, 8, 11, 18]
    b_gloms = [2, 3, 7, 19]

    cue0_sens = [180 + g for g in cue0_gloms] + [203 + g for g in cue0_gloms]
    cue1_sens = [180 + g for g in cue1_gloms] + [203 + g for g in cue1_gloms]

    cue_op_i = [alloc(4, -1, -65.0, -58.0, 30.0, 20.0, 20.0, 20.0) for m in range(2)]
    cue_det = [alloc(4, 1, -65.0, -50.0, 40.0, 20.0, 20.0, 40.0) for m in range(2)]
    mem_e = [alloc(8, 1, -68.0, -46.0, 80.0, 20.0, 20.0, 40.0) for m in range(2)]
    mem_i = [alloc(4, -1, -65.0, -55.0, 20.0, 20.0, 20.0, 40.0) for m in range(2)]
    mem_off_i = [alloc(4, -1, -65.0, -58.0, 15.0, 15.0, 15.0, 40.0) for m in range(2)]

    connect_all(cue1_sens, cue_op_i[0], 0.060)
    connect_all(cue0_sens, cue_op_i[1], 0.060)
    connect_all(cue0_sens, cue_det[0], 0.028)
    connect_all(cue1_sens, cue_det[1], 0.028)
    connect_all(cue_op_i[0], cue_det[0], 0.060)
    connect_all(cue_op_i[1], cue_det[1], 0.060)

    for m in range(2):
        connect_all(cue_det[m], mem_e[m], 0.060)
        connect_all(mem_e[m], mem_e[m], 0.060)
        connect_all(mem_e[m], mem_i[m], 0.030)
        connect_all(mem_i[m], mem_e[1 - m], 0.25)
        connect_all(tonic_e, mem_off_i[m], 0.030)
        connect_all(mem_i[m], mem_off_i[m], 0.35)

    # 8. BILATERAL ODOUR RELAYS, PROPORTIONAL STEERING & HOTSPOT ARRIVAL ARREST
    a_l_sens = [180 + g for g in a_gloms]
    a_r_sens = [203 + g for g in a_gloms]
    b_l_sens = [180 + g for g in b_gloms]
    b_r_sens = [203 + g for g in b_gloms]

    # Thresholded above pure-carrier baseline (-59.0 mV) to prevent delay-period steering drift
    a_l_e = alloc(4, 1, -65.0, -59.0, 50.0, 20.0, 20.0, 14.0)
    a_l_i = alloc(4, -1, -65.0, -59.0, 50.0, 20.0, 20.0, 14.0)
    a_r_e = alloc(4, 1, -65.0, -59.0, 50.0, 20.0, 20.0, 14.0)
    a_r_i = alloc(4, -1, -65.0, -59.0, 50.0, 20.0, 20.0, 14.0)

    b_l_e = alloc(4, 1, -65.0, -59.0, 50.0, 20.0, 20.0, 14.0)
    b_l_i = alloc(4, -1, -65.0, -59.0, 50.0, 20.0, 20.0, 14.0)
    b_r_e = alloc(4, 1, -65.0, -59.0, 50.0, 20.0, 20.0, 14.0)
    b_r_i = alloc(4, -1, -65.0, -59.0, 50.0, 20.0, 20.0, 14.0)

    connect_all(a_l_sens, a_l_e, 0.045)
    connect_all(a_l_sens, a_l_i, 0.045)
    connect_all(a_r_sens, a_r_e, 0.045)
    connect_all(a_r_sens, a_r_i, 0.045)
    connect_all(b_l_sens, b_l_e, 0.045)
    connect_all(b_l_sens, b_l_i, 0.045)
    connect_all(b_r_sens, b_r_e, 0.045)
    connect_all(b_r_sens, b_r_i, 0.045)

    # Common-mode rejecting bilateral comparators (w_st_i / w_st_e = 1.80 > 50/30)
    steer_a_l = alloc(4, 1, -55.0, -50.0, 40.0, 20.0, 20.0, 40.0)
    steer_a_r = alloc(4, 1, -55.0, -50.0, 40.0, 20.0, 20.0, 40.0)
    steer_b_l = alloc(4, 1, -55.0, -50.0, 40.0, 20.0, 20.0, 40.0)
    steer_b_r = alloc(4, 1, -55.0, -50.0, 40.0, 20.0, 20.0, 40.0)

    w_st_e = 0.25
    w_st_i = 0.45

    connect_all(a_l_e, steer_a_l, w_st_e)
    connect_all(a_r_i, steer_a_l, w_st_i)
    connect_all(b_r_e, steer_a_l, 0.5 * w_st_e)
    connect_all(b_l_i, steer_a_l, 0.5 * w_st_i)
    connect_all(mem_off_i[0], steer_a_l, 0.25)

    connect_all(a_r_e, steer_a_r, w_st_e)
    connect_all(a_l_i, steer_a_r, w_st_i)
    connect_all(b_l_e, steer_a_r, 0.5 * w_st_e)
    connect_all(b_r_i, steer_a_r, 0.5 * w_st_i)
    connect_all(mem_off_i[0], steer_a_r, 0.25)

    connect_all(b_l_e, steer_b_l, w_st_e)
    connect_all(b_r_i, steer_b_l, w_st_i)
    connect_all(a_r_e, steer_b_l, 0.5 * w_st_e)
    connect_all(a_l_i, steer_b_l, 0.5 * w_st_i)
    connect_all(mem_off_i[1], steer_b_l, 0.25)

    connect_all(b_r_e, steer_b_r, w_st_e)
    connect_all(b_l_i, steer_b_r, w_st_i)
    connect_all(a_l_e, steer_b_r, 0.5 * w_st_e)
    connect_all(a_r_i, steer_b_r, 0.5 * w_st_i)
    connect_all(mem_off_i[1], steer_b_r, 0.25)

    # Proportional differential turning (~36% min inner stride at full turn)
    turn_l_i = alloc(4, -1, -63.5, -60.0, 15.0, 20.0, 20.0, 14.0)
    turn_r_i = alloc(4, -1, -63.5, -60.0, 15.0, 20.0, 20.0, 14.0)
    connect_all(steer_a_l, turn_l_i, 0.015)
    connect_all(steer_b_l, turn_l_i, 0.015)
    connect_all(steer_a_r, turn_r_i, 0.015)
    connect_all(steer_b_r, turn_r_i, 0.015)

    for pool in [stride_l_a_fwd, stride_l_a_bwd, stride_l_b_fwd, stride_l_b_bwd]:
        connect_all(turn_l_i, pool, 0.055)
    for pool in [stride_r_a_fwd, stride_r_a_bwd, stride_r_b_fwd, stride_r_b_bwd]:
        connect_all(turn_r_i, pool, 0.055)

    # Memory-gated source-hotspot arrival arrest (fires only inside hotspot peak, silent along plume)
    arrive_a = alloc(4, 1, -65.0, -39.0, 40.0, 20.0, 20.0, 80.0)
    arrive_b = alloc(4, 1, -65.0, -39.0, 40.0, 20.0, 20.0, 80.0)

    connect_all(a_l_sens + a_r_sens, arrive_a, 0.023)
    connect_all(mem_off_i[0], arrive_a, 0.30)
    connect_all(arrive_a, arrest_i, 0.15)

    connect_all(b_l_sens + b_r_sens, arrive_b, 0.023)
    connect_all(mem_off_i[1], arrive_b, 0.30)
    connect_all(arrive_b, arrest_i, 0.15)

    syn_items = sorted(syn_map.items())
    sources = np.array([k[0] for k, w in syn_items], dtype=np.int32)
    destinations = np.array([k[1] for k, w in syn_items], dtype=np.int32)
    weights = np.array([w for k, w in syn_items], dtype=np.float64)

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
