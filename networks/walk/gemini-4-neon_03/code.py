def build(context):
    n = int(context['n'])
    inter = context['idx_interneurons']
    motor_cells = context['motor_pool_cells']
    jac = context['foot_jacobian_mm_per_rad']
    pA = context['odor_profile_A']
    pB = context['odor_profile_B']
    p0 = context['odor_profile_cue0']
    p1 = context['odor_profile_cue1']

    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)
    rest = np.full(n, -65.0, dtype=np.float64)
    reset = np.full(n, -70.0, dtype=np.float64)
    threshold = np.full(n, -50.0, dtype=np.float64)
    tau_m = np.full(n, 20.0, dtype=np.float64)
    tau_e = np.full(n, 10.0, dtype=np.float64)
    tau_i = np.full(n, 20.0, dtype=np.float64)
    tau_a = np.full(n, 100.0, dtype=np.float64)
    adapt_jump = np.zeros(n, dtype=np.float64)
    refractory = np.full(n, 2.0, dtype=np.float64)
    input_weight = np.zeros(n, dtype=np.float64)
    graded_gain = np.full(n, 10.0, dtype=np.float64)

    cursor = [0]
    syn = {}

    def alloc(count):
        start = cursor[0]
        out = [int(inter[start + k]) for k in range(count)]
        cursor[0] = start + count
        return out

    def set_cells(ids, sign_val, r_val, th_val, tm_val, te_val, ti_val, gg_val):
        for cid in ids:
            signs[cid] = sign_val
            rest[cid] = r_val
            reset[cid] = -70.0
            threshold[cid] = th_val
            tau_m[cid] = tm_val
            tau_e[cid] = te_val
            tau_i[cid] = ti_val
            graded_gain[cid] = gg_val

    def connect_all(src_ids, dst_ids, w_val):
        if w_val <= 1e-9:
            return
        for s in src_ids:
            for d in dst_ids:
                if s != d:
                    key = (s, d)
                    syn[key] = syn.get(key, 0.0) + w_val

    def inv3x3(a):
        a00, a01, a02 = a[0][0], a[0][1], a[0][2]
        a10, a11, a12 = a[1][0], a[1][1], a[1][2]
        a20, a21, a22 = a[2][0], a[2][1], a[2][2]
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
        return [
            [c00 / det, c10 / det, c20 / det],
            [c01 / det, c11 / det, c21 / det],
            [c02 / det, c12 / det, c22 / det],
        ]

    def leg_pinv_dq(leg_idx, dp, reg):
        base_j = 7 * leg_idx
        jmat = [[float(jac[leg_idx, r, base_j + c]) for c in range(7)] for r in range(3)]
        gram = [[0.0, 0.0, 0.0] for r in range(3)]
        for r in range(3):
            for c in range(3):
                val = sum(jmat[r][k] * jmat[c][k] for k in range(7))
                if r == c:
                    val += reg
                gram[r][c] = val
        ginv = inv3x3(gram)
        rhs = [sum(ginv[r][c] * dp[c] for c in range(3)) for r in range(3)]
        return [sum(jmat[r][k] * rhs[r] for r in range(3)) for k in range(7)]

    def project_leg_torques(src_ids, leg_idx, tau_vec, src_peak_hz):
        base_j = 7 * leg_idx
        denom = float(len(src_ids)) * src_peak_hz * 0.006
        for offset in range(7):
            tau_j = tau_vec[offset]
            if abs(tau_j) > 1e-6:
                j = base_j + offset
                pool_idx = 2 * j if tau_j > 0.0 else 2 * j + 1
                w_each = (abs(tau_j) / 64.0) / denom
                dst_pair = [int(motor_cells[pool_idx, 0]), int(motor_cells[pool_idx, 1])]
                connect_all(src_ids, dst_pair, w_each)

    angle_ids = list(range(0, 84))
    vel_ids = list(range(84, 168))
    eye_ids = list(range(226, 234))
    motor_ids = [int(motor_cells[p, c]) for p in range(84) for c in range(2)]

    set_cells(angle_ids, 1, -63.0, -60.0, 6.0, 6.0, 20.0, 12.0)
    for cid in angle_ids:
        input_weight[cid] = 1.0

    set_cells(vel_ids, 1, -63.0, -60.0, 10.0, 10.0, 20.0, 15.0)
    for cid in vel_ids:
        input_weight[cid] = 1.0

    set_cells(eye_ids, -1, -65.0, -60.0, 10.0, 10.0, 20.0, 30.0)
    for cid in eye_ids:
        input_weight[cid] = 2.5

    set_cells(motor_ids, 1, -65.0, -60.0, 5.0, 6.0, 15.0, 10.0)

    tonic_e = alloc(8)
    tonic_i = alloc(8)
    set_cells(tonic_e, 1, -65.0, -55.0, 10.0, 10.0, 20.0, 20.0)
    set_cells(tonic_i, -1, -65.0, -55.0, 10.0, 10.0, 20.0, 20.0)
    connect_all(vel_ids, tonic_e, 0.015)
    connect_all(vel_ids, tonic_i, 0.015)

    connect_all(tonic_e, motor_ids, 0.074 / (8.0 * 300.0 * 0.006))

    for j in range(42):
        pos_pool = [int(motor_cells[2 * j, 0]), int(motor_cells[2 * j, 1])]
        neg_pool = [int(motor_cells[2 * j + 1, 0]), int(motor_cells[2 * j + 1, 1])]
        connect_all([2 * j], neg_pool, 0.10)
        connect_all([2 * j + 1], pos_pool, 0.10)

    up_i = alloc(6)
    vp_i = alloc(6)
    um_i = alloc(6)
    vm_i = alloc(6)
    up_e = alloc(6)
    vp_e = alloc(6)
    um_e = alloc(6)
    vm_e = alloc(6)

    cpg_i_all = up_i + vp_i + um_i + vm_i
    cpg_e_all = up_e + vp_e + um_e + vm_e
    cpg_all = cpg_i_all + cpg_e_all
    set_cells(cpg_i_all, -1, -65.0, -55.0, 36.0, 10.0, 27.0, 20.0)
    set_cells(cpg_e_all, 1, -65.0, -55.0, 36.0, 10.0, 27.0, 20.0)
    for cid in vp_i + vp_e:
        rest[cid] = -62.0

    connect_all(tonic_e, cpg_all, 1.2 / (8.0 * 300.0 * 0.01))
    w_cpg = 8.0 / (6.0 * 300.0 * 0.027)
    connect_all(up_i, vm_i + vm_e + um_i + um_e, w_cpg)
    connect_all(vp_i, up_i + up_e + vm_i + vm_e, w_cpg)
    connect_all(um_i, vp_i + vp_e + up_i + up_e, w_cpg)
    connect_all(vm_i, um_i + um_e + vp_i + vp_e, w_cpg)
    connect_all(eye_ids, up_i + up_e + um_i + um_e + vm_i + vm_e, 8.0 / (8.0 * 300.0 * 0.027))
    connect_all(eye_ids, vp_i + vp_e, 6.0 / (8.0 * 300.0 * 0.027))

    swing_a = alloc(6)
    swing_b = alloc(6)
    swings_all = swing_a + swing_b
    set_cells(swings_all, 1, -65.0, -52.0, 10.0, 6.0, 8.0, 20.0)
    w_sw_e = 2.0 / (6.0 * 300.0 * 0.006)
    w_sw_i = 4.0 / (6.0 * 300.0 * 0.008)
    connect_all(up_e, swing_a, w_sw_e)
    connect_all(vp_i + um_i + vm_i, swing_a, w_sw_i)
    connect_all(um_e, swing_b, w_sw_e)
    connect_all(vm_i + up_i + vp_i, swing_b, w_sw_i)
    connect_all(eye_ids, swings_all, 8.0 / (8.0 * 300.0 * 0.008))

    drive_lp = alloc(6)
    drive_lm = alloc(6)
    drive_rp = alloc(6)
    drive_rm = alloc(6)
    drives_all = drive_lp + drive_lm + drive_rp + drive_rm
    set_cells(drives_all, 1, -65.0, -58.0, 14.0, 10.0, 14.0, 12.0)
    w_drv_e = 1.05 / (6.0 * 300.0 * 0.010)
    w_drv_i = 3.5 / (6.0 * 300.0 * 0.014)
    connect_all(up_e + vp_e, drive_lp + drive_rp, w_drv_e)
    connect_all(um_i + vm_i, drive_lp + drive_rp, w_drv_i)
    connect_all(um_e + vm_e, drive_lm + drive_rm, w_drv_e)
    connect_all(up_i + vp_i, drive_lm + drive_rm, w_drv_i)
    connect_all(eye_ids, drives_all, 8.0 / (8.0 * 300.0 * 0.014))

    k_eff = 26.0
    fz_ton = [2.8, 3.6, 4.0, 2.8, 3.6, 4.0]
    fz_st = [0.8, 2.2, 2.8, 0.8, 2.2, 2.8]
    fz_sw = [5.6, 6.8, 8.2, 5.6, 6.8, 8.2]
    dx_amp = 0.30
    tripod_a = [0, 4, 2]

    for leg_idx in range(6):
        base_j = 7 * leg_idx
        jz = [float(jac[leg_idx, 2, base_j + c]) for c in range(7)]
        dq_fwd = leg_pinv_dq(leg_idx, [dx_amp, 0.0, 0.0], 0.35)

        tau_ton = [-fz_ton[leg_idx] * jz[c] for c in range(7)]
        tau_st = [-fz_st[leg_idx] * jz[c] for c in range(7)]
        tau_sw = [fz_sw[leg_idx] * jz[c] for c in range(7)]
        tau_fwd = [k_eff * dq_fwd[c] for c in range(7)]
        tau_bwd = [-k_eff * dq_fwd[c] for c in range(7)]

        project_leg_torques(tonic_e, leg_idx, tau_ton, 300.0)

        if leg_idx in tripod_a:
            project_leg_torques(swing_a, leg_idx, tau_sw, 300.0)
            project_leg_torques(swing_b, leg_idx, tau_st, 300.0)
        else:
            project_leg_torques(swing_b, leg_idx, tau_sw, 300.0)
            project_leg_torques(swing_a, leg_idx, tau_st, 300.0)

        if leg_idx < 3:
            if leg_idx in tripod_a:
                project_leg_torques(drive_lp, leg_idx, tau_fwd, 300.0)
                project_leg_torques(drive_lm, leg_idx, tau_bwd, 300.0)
            else:
                project_leg_torques(drive_lp, leg_idx, tau_bwd, 300.0)
                project_leg_torques(drive_lm, leg_idx, tau_fwd, 300.0)
        else:
            if leg_idx in tripod_a:
                project_leg_torques(drive_rp, leg_idx, tau_fwd, 300.0)
                project_leg_torques(drive_rm, leg_idx, tau_bwd, 300.0)
            else:
                project_leg_torques(drive_rp, leg_idx, tau_bwd, 300.0)
                project_leg_torques(drive_rm, leg_idx, tau_fwd, 300.0)

    excl_a = [g for g in range(23) if pA[g] > 0.1 and pB[g] < 0.01 and p0[g] < 0.01 and p1[g] < 0.01]
    excl_b = [g for g in range(23) if pB[g] > 0.1 and pA[g] < 0.01 and p0[g] < 0.01 and p1[g] < 0.01]
    excl_c0 = [g for g in range(23) if p0[g] > 0.1 and pA[g] < 0.01 and pB[g] < 0.01 and p1[g] < 0.01]
    excl_c1 = [g for g in range(23) if p1[g] > 0.1 and pA[g] < 0.01 and pB[g] < 0.01 and p0[g] < 0.01]

    a_l = [180 + g for g in excl_a]
    a_r = [203 + g for g in excl_a]
    b_l = [180 + g for g in excl_b]
    b_r = [203 + g for g in excl_b]
    c0_all = [180 + g for g in excl_c0] + [203 + g for g in excl_c0]
    c1_all = [180 + g for g in excl_c1] + [203 + g for g in excl_c1]

    set_cells(c0_all + c1_all, 1, -65.0, -56.0, 40.0, 20.0, 20.0, 25.0)
    for cid in c0_all + c1_all:
        input_weight[cid] = 1.0

    src_odor = a_l + a_r + b_l + b_r
    set_cells(src_odor, 1, -63.0, -60.0, 80.0, 20.0, 20.0, 15.0)
    for cid in src_odor:
        input_weight[cid] = 0.25
    connect_all(tonic_e, src_odor, 0.12 / (8.0 * 300.0 * 0.02))

    c0_inh = alloc(6)
    c1_inh = alloc(6)
    c0_det = alloc(6)
    c1_det = alloc(6)
    set_cells(c0_inh + c1_inh, -1, -65.0, -60.0, 40.0, 20.0, 20.0, 20.0)
    set_cells(c0_det + c1_det, 1, -65.0, -45.0, 40.0, 20.0, 20.0, 20.0)
    connect_all(c0_all, c0_inh, 0.15)
    connect_all(c1_all, c1_inh, 0.15)
    w_cdet = 1.5 / (6.0 * 300.0 * 0.02)
    connect_all(c0_all, c0_det, w_cdet)
    connect_all(c1_inh, c0_det, w_cdet)
    connect_all(c1_all, c1_det, w_cdet)
    connect_all(c0_inh, c1_det, w_cdet)

    mem_a = alloc(16)
    mem_b = alloc(16)
    mem_a_inh = alloc(6)
    mem_b_inh = alloc(6)
    no_mem_a = alloc(6)
    no_mem_b = alloc(6)
    set_cells(mem_a + mem_b, 1, -65.0, -45.0, 80.0, 20.0, 20.0, 15.0)
    set_cells(mem_a_inh + mem_b_inh, -1, -65.0, -50.0, 40.0, 20.0, 20.0, 15.0)
    set_cells(no_mem_a + no_mem_b, -1, -65.0, -55.0, 20.0, 10.0, 20.0, 20.0)
    connect_all(mem_a, mem_a, 2.5 / (15.0 * 300.0 * 0.02))
    connect_all(mem_b, mem_b, 2.5 / (15.0 * 300.0 * 0.02))
    connect_all(c0_det, mem_a, 1.5 / (6.0 * 300.0 * 0.02))
    connect_all(c1_det, mem_b, 1.5 / (6.0 * 300.0 * 0.02))
    connect_all(mem_a, mem_a_inh, 1.5 / (16.0 * 300.0 * 0.02))
    connect_all(mem_b, mem_b_inh, 1.5 / (16.0 * 300.0 * 0.02))
    connect_all(mem_a_inh, mem_b, 6.0 / (6.0 * 300.0 * 0.02))
    connect_all(mem_b_inh, mem_a, 6.0 / (6.0 * 300.0 * 0.02))
    connect_all(tonic_e, no_mem_a + no_mem_b, 1.5 / (8.0 * 300.0 * 0.01))
    connect_all(mem_a_inh, no_mem_a, 6.0 / (6.0 * 300.0 * 0.02))
    connect_all(mem_b_inh, no_mem_b, 6.0 / (6.0 * 300.0 * 0.02))

    sm_al_e = alloc(8)
    sm_al_i = alloc(8)
    sm_ar_e = alloc(8)
    sm_ar_i = alloc(8)
    sm_bl_e = alloc(8)
    sm_bl_i = alloc(8)
    sm_br_e = alloc(8)
    sm_br_i = alloc(8)
    sm_e_all = sm_al_e + sm_ar_e + sm_bl_e + sm_br_e
    sm_i_all = sm_al_i + sm_ar_i + sm_bl_i + sm_br_i
    set_cells(sm_e_all, 1, -65.0, -59.0, 80.0, 20.0, 20.0, 25.0)
    set_cells(sm_i_all, -1, -65.0, -59.0, 80.0, 20.0, 20.0, 25.0)
    connect_all(tonic_i, sm_e_all + sm_i_all, 0.30 / (8.0 * 300.0 * 0.02))
    connect_all(a_l, sm_al_e + sm_al_i, 0.045)
    connect_all(a_r, sm_ar_e + sm_ar_i, 0.045)
    connect_all(b_l, sm_bl_e + sm_bl_i, 0.045)
    connect_all(b_r, sm_br_e + sm_br_i, 0.045)

    grad_a_l = alloc(8)
    grad_a_r = alloc(8)
    grad_b_l = alloc(8)
    grad_b_r = alloc(8)
    grads_all = grad_a_l + grad_a_r + grad_b_l + grad_b_r
    set_cells(grads_all, 1, -58.0, -55.0, 60.0, 20.0, 20.0, 50.0)
    w_ge = 0.100
    w_gi = 0.235
    connect_all(sm_al_e, grad_a_l, w_ge)
    connect_all(sm_ar_i, grad_a_l, w_gi)
    connect_all(sm_ar_e, grad_a_r, w_ge)
    connect_all(sm_al_i, grad_a_r, w_gi)
    connect_all(sm_bl_e, grad_b_l, w_ge)
    connect_all(sm_br_i, grad_b_l, w_gi)
    connect_all(sm_br_e, grad_b_r, w_ge)
    connect_all(sm_bl_i, grad_b_r, w_gi)

    gate_l_a = alloc(6)
    gate_r_a = alloc(6)
    gate_l_b = alloc(6)
    gate_r_b = alloc(6)
    gates_all = gate_l_a + gate_r_a + gate_l_b + gate_r_b
    set_cells(gates_all, -1, -65.0, -59.0, 30.0, 20.0, 20.0, 15.0)
    w_nomem = 8.0 / (6.0 * 300.0 * 0.02)
    connect_all(no_mem_a, gate_l_a + gate_r_a, w_nomem)
    connect_all(no_mem_b, gate_l_b + gate_r_b, w_nomem)
    w_attr = 1.5 / (8.0 * 120.0 * 0.02)
    w_rep = 0.8 / (8.0 * 120.0 * 0.02)
    connect_all(grad_a_l, gate_l_a, w_attr)
    connect_all(grad_b_r, gate_l_a, w_rep)
    connect_all(grad_a_r, gate_r_a, w_attr)
    connect_all(grad_b_l, gate_r_a, w_rep)
    connect_all(grad_b_l, gate_l_b, w_attr)
    connect_all(grad_a_r, gate_l_b, w_rep)
    connect_all(grad_b_r, gate_r_b, w_attr)
    connect_all(grad_a_l, gate_r_b, w_rep)

    w_turn = 1.4 / (6.0 * 300.0 * 0.014)
    connect_all(gate_l_a + gate_l_b, drive_lp + drive_lm, w_turn)
    connect_all(gate_r_a + gate_r_b, drive_rp + drive_rm, w_turn)

    high_a = alloc(6)
    high_b = alloc(6)
    set_cells(high_a + high_b, 1, -65.0, -50.0, 40.0, 20.0, 20.0, 100.0)
    connect_all(tonic_i, high_a + high_b, 3.0 / (8.0 * 300.0 * 0.02))
    w_high = 2.10 / (16.0 * 208.0 * 0.02)
    connect_all(sm_al_e + sm_ar_e, high_a, w_high)
    connect_all(sm_bl_e + sm_br_e, high_b, w_high)

    arrived_a = alloc(6)
    arrived_b = alloc(6)
    set_cells(arrived_a + arrived_b, -1, -65.0, -55.0, 40.0, 20.0, 20.0, 30.0)
    connect_all(no_mem_a, arrived_a, w_nomem)
    connect_all(no_mem_b, arrived_b, w_nomem)
    connect_all(high_a, arrived_a, 1.5 / (6.0 * 300.0 * 0.02))
    connect_all(high_b, arrived_b, 1.5 / (6.0 * 300.0 * 0.02))
    connect_all(arrived_a + arrived_b, cpg_all, 8.0 / (6.0 * 300.0 * 0.027))
    connect_all(arrived_a + arrived_b, swings_all, 8.0 / (6.0 * 300.0 * 0.008))
    connect_all(arrived_a + arrived_b, drives_all, 8.0 / (6.0 * 300.0 * 0.014))

    keys_sorted = sorted(syn.keys())
    sources = np.array([k[0] for k in keys_sorted], dtype=np.int32)
    destinations = np.array([k[1] for k in keys_sorted], dtype=np.int32)
    weights = np.clip(np.array([syn[k] for k in keys_sorted], dtype=np.float64), 1e-6, 10.0)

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
        'sources': sources,
        'destinations': destinations,
        'weights': weights,
    }
