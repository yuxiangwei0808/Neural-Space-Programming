def build(context):
    n = int(context['n'])
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)

    rest = np.full(n, -65.0, dtype=np.float64)
    reset = np.full(n, -55.0, dtype=np.float64)
    threshold = np.full(n, -45.0, dtype=np.float64)
    tau_m = np.full(n, 20.0, dtype=np.float64)
    tau_e = np.full(n, 10.0, dtype=np.float64)
    tau_i = np.full(n, 10.0, dtype=np.float64)
    tau_a = np.full(n, 100.0, dtype=np.float64)
    adapt_jump = np.zeros(n, dtype=np.float64)
    refractory = np.full(n, 2.0, dtype=np.float64)
    input_weight = np.zeros(n, dtype=np.float64)
    graded_gain = np.zeros(n, dtype=np.float64)

    def set_cells(idxs, sgn, v_rest, v_th, v_rst, tm, te, ti, gain, w_in=0.0):
        for i in idxs:
            signs[i] = sgn
            rest[i] = v_rest
            threshold[i] = v_th
            reset[i] = v_rst
            tau_m[i] = tm
            tau_e[i] = te
            tau_i[i] = ti
            graded_gain[i] = gain
            input_weight[i] = w_in

    cursor = [402]
    def alloc(count, sgn, v_rest, v_th, v_rst, tm, te, ti, gain):
        start = cursor[0]
        cursor[0] = start + count
        idxs = list(range(start, start + count))
        set_cells(idxs, sgn, v_rest, v_th, v_rst, tm, te, ti, gain, 0.0)
        return idxs

    syn = {}
    def connect(srcs, dsts, w):
        w_val = float(w)
        if w_val <= 1e-7:
            return
        for s in srcs:
            for d in dsts:
                if s != d:
                    key = (int(s), int(d))
                    syn[key] = syn.get(key, 0.0) + w_val

    def w_for(conductance, n_pre, tau_syn_ms, rate_hz=300.0):
        return float(conductance) / (float(n_pre) * float(rate_hz) * (float(tau_syn_ms) / 1000.0))

    # 1. Configure sensory cells (0-233)
    vel_sens = list(range(84, 168))
    set_cells(vel_sens, 1, -55.0, -52.0, -54.0, 40.0, 20.0, 10.0, 10.0, 1.0)

    olf_left = list(range(180, 203))
    olf_right = list(range(203, 226))
    set_cells(olf_left + olf_right, 1, -55.0, -52.0, -54.0, 80.0, 20.0, 10.0, 12.0, 1.0)

    loom_sens = list(range(226, 234))
    set_cells(loom_sens, 1, -65.0, -55.0, -60.0, 20.0, 15.0, 10.0, 20.0, 2.0)

    # 2. Configure motor cells (234-401)
    motor_all = list(range(234, 402))
    set_cells(motor_all, 1, -55.0, -52.0, -54.0, 10.0, 10.0, 10.0, 12.0, 0.0)

    # 3. Tonic reference pools driven by always-on 40 Hz joint-velocity sensors
    tonic_e = alloc(10, 1, -65.0, -55.0, -60.0, 10.0, 10.0, 10.0, 100.0)
    tonic_i = alloc(10, -1, -65.0, -55.0, -60.0, 10.0, 10.0, 10.0, 100.0)
    connect(vel_sens, tonic_e, 0.05)
    connect(vel_sens, tonic_i, 0.05)

    # 4. Looming arrest inhibitor
    loom_inh = alloc(10, -1, -65.0, -50.0, -58.0, 20.0, 10.0, 10.0, 100.0)
    connect(loom_sens, loom_inh, 0.25)

    # 5. Glomerular subsets from context profiles
    pA = context['odor_profile_A']
    pB = context['odor_profile_B']
    pc0 = context['odor_profile_cue0']
    pc1 = context['odor_profile_cue1']

    pure_c0 = [g for g in range(23) if pc0[g] > 0.05 and pA[g] < 0.01 and pB[g] < 0.01 and pc1[g] < 0.01]
    pure_c1 = [g for g in range(23) if pc1[g] > 0.05 and pA[g] < 0.01 and pB[g] < 0.01 and pc0[g] < 0.01]
    pure_A = [g for g in range(23) if pA[g] > 0.1 and pB[g] < 0.01 and pc0[g] < 0.01 and pc1[g] < 0.01]
    pure_B = [g for g in range(23) if pB[g] > 0.1 and pA[g] < 0.01 and pc0[g] < 0.01 and pc1[g] < 0.01]
    all_A = [g for g in range(23) if pA[g] > 0.05 and pB[g] < 0.01]
    all_B = [g for g in range(23) if pB[g] > 0.05 and pA[g] < 0.01]

    c0_cells = [180 + g for g in pure_c0] + [203 + g for g in pure_c0]
    c1_cells = [180 + g for g in pure_c1] + [203 + g for g in pure_c1]
    pure_A_cells = [180 + g for g in pure_A] + [203 + g for g in pure_A]
    pure_B_cells = [180 + g for g in pure_B] + [203 + g for g in pure_B]
    sum_p_cells = [180 + g for g in all_A] + [203 + g for g in all_B]
    sum_n_cells = [203 + g for g in all_A] + [180 + g for g in all_B]

    # 6. Differential cue detectors (immune to neutral carrier)
    cue0_sum_i = alloc(10, -1, -55.0, -52.0, -54.0, 50.0, 20.0, 20.0, 15.0)
    cue1_sum_i = alloc(10, -1, -55.0, -52.0, -54.0, 50.0, 20.0, 20.0, 15.0)
    connect(c0_cells, cue0_sum_i, 0.05)
    connect(c1_cells, cue1_sum_i, 0.05)

    cue0_det = alloc(10, 1, -65.0, -40.0, -45.0, 50.0, 20.0, 20.0, 100.0)
    cue1_det = alloc(10, 1, -65.0, -40.0, -45.0, 50.0, 20.0, 20.0, 100.0)
    connect(c0_cells, cue0_det, 0.04)
    connect(cue1_sum_i, cue0_det, 0.02)
    connect(c1_cells, cue1_det, 0.04)
    connect(cue0_sum_i, cue1_det, 0.02)

    # 7. Recurrent 3-state working memory (OFF / MEM_A / MEM_B)
    mem_a_e = alloc(20, 1, -68.0, -45.0, -50.0, 60.0, 20.0, 20.0, 40.0)
    mem_a_i = alloc(10, -1, -65.0, -50.0, -55.0, 30.0, 20.0, 20.0, 50.0)
    mem_b_e = alloc(20, 1, -68.0, -45.0, -50.0, 60.0, 20.0, 20.0, 40.0)
    mem_b_i = alloc(10, -1, -65.0, -50.0, -55.0, 30.0, 20.0, 20.0, 50.0)

    connect(mem_a_e, mem_a_e, 0.025)
    connect(mem_b_e, mem_b_e, 0.025)
    connect(cue0_det, mem_a_e, 0.04)
    connect(cue1_det, mem_b_e, 0.04)
    connect(mem_a_e, mem_a_i, 0.025)
    connect(mem_b_e, mem_b_i, 0.025)
    connect(mem_a_i, mem_b_e, 0.05)
    connect(mem_b_i, mem_a_e, 0.05)

    # 8. Target-source arrival detector (parks at target hotspot, avoids overshoot)
    a_high = alloc(10, 1, -65.0, -40.0, -45.0, 40.0, 20.0, 20.0, 100.0)
    b_high = alloc(10, 1, -65.0, -40.0, -45.0, 40.0, 20.0, 20.0, 100.0)
    connect(pure_A_cells, a_high, 0.25)
    connect(tonic_i, a_high, w_for(5.95, len(tonic_i), 20.0))
    connect(pure_B_cells, b_high, 0.25)
    connect(tonic_i, b_high, w_for(5.95, len(tonic_i), 20.0))

    arrive_a = alloc(10, 1, -70.0, -35.0, -45.0, 30.0, 20.0, 20.0, 100.0)
    arrive_b = alloc(10, 1, -70.0, -35.0, -45.0, 30.0, 20.0, 20.0, 100.0)
    connect(tonic_i, arrive_a, w_for(2.0, len(tonic_i), 20.0))
    connect(mem_a_e, arrive_a, w_for(2.6, len(mem_a_e), 20.0))
    connect(a_high, arrive_a, w_for(2.6, len(a_high), 20.0))
    connect(tonic_i, arrive_b, w_for(2.0, len(tonic_i), 20.0))
    connect(mem_b_e, arrive_b, w_for(2.6, len(mem_b_e), 20.0))
    connect(b_high, arrive_b, w_for(2.6, len(b_high), 20.0))

    arrive_inh = alloc(10, -1, -65.0, -50.0, -55.0, 20.0, 10.0, 10.0, 100.0)
    connect(arrive_a, arrive_inh, 0.15)
    connect(arrive_b, arrive_inh, 0.15)

    # 9. Walk enable and 4-phase quadrature tripod CPG (~2.0 Hz)
    walk_en = alloc(10, 1, -65.0, -50.0, -55.0, 15.0, 10.0, 15.0, 100.0)
    connect(tonic_e, walk_en, w_for(2.0, len(tonic_e), 10.0))
    connect(loom_inh, walk_en, w_for(5.0, len(loom_inh), 15.0))
    connect(arrive_inh, walk_en, w_for(5.0, len(arrive_inh), 15.0))

    cpg_e = []
    cpg_i = []
    for k in range(4):
        cpg_e.append(alloc(6, 1, -55.0, -46.0, -48.0, 80.0, 20.0, 50.0, 60.0))
        cpg_i.append(alloc(4, -1, -55.0, -46.0, -48.0, 80.0, 20.0, 50.0, 60.0))

    for k in range(4):
        g_walk = 0.445 if k == 0 else 0.430
        w_walk = w_for(g_walk, len(walk_en), 20.0)
        w_fwd = w_for(0.24, len(cpg_e[0]), 20.0)
        w_bwd = w_for(0.24, len(cpg_i[0]), 50.0)
        w_opp = w_for(0.42, len(cpg_i[0]), 50.0)
        targets = cpg_e[k] + cpg_i[k]
        connect(walk_en, targets, w_walk)
        connect(cpg_e[(k - 1) % 4], targets, w_fwd)
        connect(cpg_i[(k + 1) % 4], targets, w_bwd)
        connect(cpg_i[(k + 2) % 4], targets, w_opp)

    # 10. Duty-factor swing (40%) and stance (60%) gates for double-support transitions
    swing_a = alloc(10, 1, -65.0, -40.0, -45.0, 15.0, 10.0, 10.0, 100.0)
    swing_b = alloc(10, 1, -65.0, -40.0, -45.0, 15.0, 10.0, 10.0, 100.0)
    stance_a = alloc(10, 1, -65.0, -40.0, -45.0, 15.0, 10.0, 10.0, 100.0)
    stance_b = alloc(10, 1, -65.0, -40.0, -45.0, 15.0, 10.0, 10.0, 100.0)
    connect(cpg_e[0], swing_a, w_for(1.10, len(cpg_e[0]), 10.0))
    connect(cpg_e[2], swing_b, w_for(1.10, len(cpg_e[2]), 10.0))
    connect(cpg_e[2], stance_a, w_for(2.50, len(cpg_e[2]), 10.0))
    connect(cpg_e[0], stance_b, w_for(2.50, len(cpg_e[0]), 10.0))

    # 11. Bilateral odour comparator (A_L + B_R vs A_R + B_L) and memory-gated steering
    sum_p_e = alloc(8, 1, -55.0, -52.0, -54.0, 60.0, 20.0, 10.0, 12.0)
    sum_p_i = alloc(8, -1, -55.0, -52.0, -54.0, 60.0, 20.0, 10.0, 12.0)
    sum_n_e = alloc(8, 1, -55.0, -52.0, -54.0, 60.0, 20.0, 10.0, 12.0)
    sum_n_i = alloc(8, -1, -55.0, -52.0, -54.0, 60.0, 20.0, 10.0, 12.0)
    connect(sum_p_cells, sum_p_e + sum_p_i, 0.025)
    connect(sum_n_cells, sum_n_e + sum_n_i, 0.025)

    ab_pos = alloc(10, 1, -55.0, -40.0, -45.0, 60.0, 20.0, 20.0, 60.0)
    ab_neg = alloc(10, 1, -55.0, -40.0, -45.0, 60.0, 20.0, 20.0, 60.0)
    connect(tonic_e, ab_pos, w_for(0.365, len(tonic_e), 20.0))
    connect(tonic_e, ab_neg, w_for(0.365, len(tonic_e), 20.0))
    connect(sum_p_e, ab_pos, 0.08)
    connect(sum_n_i, ab_pos, 0.08)
    connect(sum_n_e, ab_neg, 0.08)
    connect(sum_p_i, ab_neg, 0.08)

    gate_a_l = alloc(10, 1, -65.0, -40.0, -45.0, 40.0, 20.0, 20.0, 40.0)
    gate_a_r = alloc(10, 1, -65.0, -40.0, -45.0, 40.0, 20.0, 20.0, 40.0)
    gate_b_l = alloc(10, 1, -65.0, -40.0, -45.0, 40.0, 20.0, 20.0, 40.0)
    gate_b_r = alloc(10, 1, -65.0, -40.0, -45.0, 40.0, 20.0, 20.0, 40.0)

    for g_pool, mem_pool, sig_pool in (
        (gate_a_l, mem_a_e, ab_pos),
        (gate_a_r, mem_a_e, ab_neg),
        (gate_b_l, mem_b_e, ab_neg),
        (gate_b_r, mem_b_e, ab_pos),
    ):
        connect(tonic_i, g_pool, w_for(0.50, len(tonic_i), 20.0))
        connect(mem_pool, g_pool, w_for(1.12, len(mem_pool), 20.0))
        connect(sig_pool, g_pool, w_for(0.60, len(sig_pool), 20.0))

    steer_l_e = alloc(10, 1, -55.0, -52.0, -54.0, 20.0, 10.0, 10.0, 15.0)
    steer_l_i = alloc(10, -1, -55.0, -52.0, -54.0, 20.0, 10.0, 10.0, 15.0)
    steer_r_e = alloc(10, 1, -55.0, -52.0, -54.0, 20.0, 10.0, 10.0, 15.0)
    steer_r_i = alloc(10, -1, -55.0, -52.0, -54.0, 20.0, 10.0, 10.0, 15.0)
    w_st_pass = w_for(0.72, 10, 10.0)
    connect(gate_a_l, steer_l_e + steer_l_i, w_st_pass)
    connect(gate_b_l, steer_l_e + steer_l_i, w_st_pass)
    connect(gate_a_r, steer_r_e + steer_r_i, w_st_pass)
    connect(gate_b_r, steer_r_e + steer_r_i, w_st_pass)

    # 12. Differential-drive fore-aft stride pools (L/R x quadrature phases 1 and 3)
    l_x1 = alloc(10, 1, -65.0, -40.0, -45.0, 15.0, 10.0, 10.0, 10.0)
    l_x3 = alloc(10, 1, -65.0, -40.0, -45.0, 15.0, 10.0, 10.0, 10.0)
    r_x1 = alloc(10, 1, -65.0, -40.0, -45.0, 15.0, 10.0, 10.0, 10.0)
    r_x3 = alloc(10, 1, -65.0, -40.0, -45.0, 15.0, 10.0, 10.0, 10.0)

    w_cpg_x = w_for(1.60, len(cpg_e[0]), 10.0)
    w_st_ex = w_for(0.60, len(steer_r_e), 10.0)
    w_st_in = w_for(0.65, len(steer_l_i), 10.0)
    for pool, ph in ((l_x1, 1), (l_x3, 3)):
        connect(cpg_e[ph], pool, w_cpg_x)
        connect(steer_r_e, pool, w_st_ex)
        connect(steer_l_i, pool, w_st_in)
    for pool, ph in ((r_x1, 1), (r_x3, 3)):
        connect(cpg_e[ph], pool, w_cpg_x)
        connect(steer_l_e, pool, w_st_ex)
        connect(steer_r_i, pool, w_st_in)

    # 13. Motor pool projections via closed-form damped foot Jacobian pseudoinverse
    pool_cells = context['motor_pool_cells']
    connect(tonic_e, motor_all, w_for(0.08, len(tonic_e), 10.0))

    g_per_nNm = 1.0 / 77.5
    def add_torque(src_pool, joint_idx, tau_nNm, ref_rate=300.0):
        if abs(tau_nNm) <= 1e-5:
            return
        p_idx = 2 * joint_idx if tau_nNm > 0.0 else (2 * joint_idx + 1)
        dst = [int(pool_cells[p_idx, 0]), int(pool_cells[p_idx, 1])]
        g_req = abs(tau_nNm) * g_per_nNm
        connect(src_pool, dst, w_for(g_req, len(src_pool), 10.0, ref_rate))

    J_all = context['foot_jacobian_mm_per_rad']
    f_base = [2.9, 2.6, 2.3, 2.9, 2.6, 2.3]
    f_stance = [1.8, 2.2, 1.8, 1.8, 2.2, 1.8]
    z_lift_mm = 0.65
    a_x_mm = 0.52
    k_spring = 10.0
    lam = 0.05

    # Tripod A = LF(0), LH(2), RM(4); Tripod B = LM(1), RF(3), RH(5)
    tripod_a_legs = (0, 2, 4)
    left_legs = (0, 1, 2)

    for leg in range(6):
        j0 = 7 * leg
        Jl = J_all[leg, :, j0:j0 + 7]
        A = np.zeros((3, 3), dtype=np.float64)
        for r in range(3):
            for c in range(3):
                s_val = 0.0
                for jj in range(7):
                    s_val += float(Jl[r, jj]) * float(Jl[c, jj])
                if r == c:
                    s_val += lam
                A[r, c] = s_val

        a00, a01, a02 = A[0, 0], A[0, 1], A[0, 2]
        a10, a11, a12 = A[1, 0], A[1, 1], A[1, 2]
        a20, a21, a22 = A[2, 0], A[2, 1], A[2, 2]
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
        invA = np.array([
            [c00, c10, c20],
            [c01, c11, c21],
            [c02, c12, c22],
        ], dtype=np.float64) / det

        Jpinv_x = np.zeros(7, dtype=np.float64)
        Jpinv_z = np.zeros(7, dtype=np.float64)
        for jj in range(7):
            Jpinv_x[jj] = Jl[0, jj] * invA[0, 0] + Jl[1, jj] * invA[1, 0] + Jl[2, jj] * invA[2, 0]
            Jpinv_z[jj] = Jl[0, jj] * invA[0, 2] + Jl[1, jj] * invA[1, 2] + Jl[2, jj] * invA[2, 2]

        is_a = leg in tripod_a_legs
        is_left = leg in left_legs
        sw_pool = swing_a if is_a else swing_b
        st_pool = stance_a if is_a else stance_b
        if is_left:
            xfwd_pool = l_x1 if is_a else l_x3
            xbwd_pool = l_x3 if is_a else l_x1
        else:
            xfwd_pool = r_x1 if is_a else r_x3
            xbwd_pool = r_x3 if is_a else r_x1

        for jj in range(7):
            ja = j0 + jj
            tau_base = -f_base[leg] * float(Jl[2, jj])
            tau_st = -f_stance[leg] * float(Jl[2, jj])
            tau_sw = -tau_base + k_spring * z_lift_mm * float(Jpinv_z[jj])
            tau_fx = k_spring * a_x_mm * float(Jpinv_x[jj])

            add_torque(tonic_e, ja, tau_base, 300.0)
            add_torque(st_pool, ja, tau_st, 300.0)
            add_torque(sw_pool, ja, tau_sw, 300.0)
            add_torque(xfwd_pool, ja, tau_fx, 150.0)
            add_torque(xbwd_pool, ja, -tau_fx, 150.0)

    sources = []
    destinations = []
    weights = []
    for key in sorted(syn.keys()):
        w_val = syn[key]
        if w_val > 1e-7:
            sources.append(key[0])
            destinations.append(key[1])
            weights.append(min(w_val, 10.0))

    return {
        'kind': kind,
        'signs': signs,
        'parameters': {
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
        },
        'sources': np.asarray(sources, dtype=np.int32),
        'destinations': np.asarray(destinations, dtype=np.int32),
        'weights': np.asarray(weights, dtype=np.float64),
    }