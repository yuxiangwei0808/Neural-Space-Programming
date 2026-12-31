def build(context):
    n = int(context['n'])
    motor_pool_cells = context['motor_pool_cells']
    foot_jac = context['foot_jacobian_mm_per_rad']
    pA = context['odor_profile_A']
    pB = context['odor_profile_B']
    pC0 = context['odor_profile_cue0']
    pC1 = context['odor_profile_cue1']

    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)

    rest = np.full(n, -65.0, dtype=np.float64)
    reset = np.full(n, -70.0, dtype=np.float64)
    threshold = np.full(n, -55.0, dtype=np.float64)
    tau_m = np.full(n, 20.0, dtype=np.float64)
    tau_e = np.full(n, 10.0, dtype=np.float64)
    tau_i = np.full(n, 20.0, dtype=np.float64)
    tau_a = np.full(n, 100.0, dtype=np.float64)
    adapt_jump = np.zeros(n, dtype=np.float64)
    refractory = np.full(n, 2.0, dtype=np.float64)
    input_weight = np.zeros(n, dtype=np.float64)
    graded_gain = np.full(n, 10.0, dtype=np.float64)

    cursor = [402]
    syn = {}

    def alloc(count, sign_val, rest_v, thresh_v, gain_v, tm_v, te_v, ti_v):
        start = cursor[0]
        ids = list(range(start, start + count))
        cursor[0] = start + count
        for cid in ids:
            signs[cid] = sign_val
            rest[cid] = rest_v
            reset[cid] = max(-75.0, rest_v - 5.0)
            threshold[cid] = thresh_v
            graded_gain[cid] = gain_v
            tau_m[cid] = tm_v
            tau_e[cid] = te_v
            tau_i[cid] = ti_v
        return ids

    def add_conn(src_list, dst_list, total_g, ref_rate):
        if total_g <= 0.0 or len(src_list) == 0 or len(dst_list) == 0:
            return
        src_sign = int(signs[src_list[0]])
        for d in dst_list:
            tau_syn = float(tau_e[d]) if src_sign > 0 else float(tau_i[d])
            n_in = 0
            for s in src_list:
                if s != d:
                    n_in += 1
            if n_in == 0:
                continue
            w = total_g / (float(n_in) * float(ref_rate) * (tau_syn / 1000.0))
            if w <= 1e-7:
                continue
            for s in src_list:
                if s != d:
                    key = (int(s), int(d))
                    syn[key] = syn.get(key, 0.0) + w

    # 1. Configure sensory cells
    # Joint velocity sensors (84..167): constant sum 80 Hz/pair -> DC tonic power supply
    vel_ids = list(range(84, 168))
    for cid in vel_ids:
        signs[cid] = 1
        rest[cid] = -65.0
        reset[cid] = -70.0
        threshold[cid] = -60.0
        graded_gain[cid] = 20.0
        tau_m[cid] = 20.0
        tau_e[cid] = 10.0
        tau_i[cid] = 10.0
        input_weight[cid] = 1.5

    # Pure glomeruli for A, B, cue0, cue1
    pure_A_g = [g for g in range(23) if pA[g] > 0.1 and pB[g] < 0.01 and pC0[g] < 0.01 and pC1[g] < 0.01]
    pure_B_g = [g for g in range(23) if pB[g] > 0.1 and pA[g] < 0.01 and pC0[g] < 0.01 and pC1[g] < 0.01]
    pure_C0_g = [g for g in range(23) if pC0[g] > 0.12 and pA[g] < 0.01 and pB[g] < 0.01 and pC1[g] < 0.01]
    pure_C1_g = [g for g in range(23) if pC1[g] > 0.12 and pA[g] < 0.01 and pB[g] < 0.01 and pC0[g] < 0.01]

    rec_AL = [180 + g for g in pure_A_g]
    rec_AR = [203 + g for g in pure_A_g]
    rec_BL = [180 + g for g in pure_B_g]
    rec_BR = [203 + g for g in pure_B_g]
    rec_C0 = [180 + g for g in pure_C0_g] + [203 + g for g in pure_C0_g]
    rec_C1 = [180 + g for g in pure_C1_g] + [203 + g for g in pure_C1_g]

    for cid in rec_AL + rec_AR + rec_BL + rec_BR + rec_C0 + rec_C1:
        signs[cid] = 1
        rest[cid] = -65.0
        reset[cid] = -70.0
        threshold[cid] = -60.0
        graded_gain[cid] = 10.0
        tau_m[cid] = 80.0
        tau_e[cid] = 20.0
        tau_i[cid] = 20.0
        input_weight[cid] = 2.0

    # Eye looming sensors (226..233)
    eye_ids = list(range(226, 234))
    for cid in eye_ids:
        signs[cid] = 1
        rest[cid] = -65.0
        reset[cid] = -70.0
        threshold[cid] = -58.0
        graded_gain[cid] = 15.0
        tau_m[cid] = 20.0
        tau_e[cid] = 15.0
        tau_i[cid] = 15.0
        input_weight[cid] = 0.6

    # Configure motor cells (234..401): fast linear graded outputs
    for cid in range(234, 402):
        signs[cid] = 1
        rest[cid] = -60.0
        reset[cid] = -65.0
        threshold[cid] = -55.0
        graded_gain[cid] = 15.0
        tau_m[cid] = 10.0
        tau_e[cid] = 5.0
        tau_i[cid] = 5.0

    # 2. Tonic DC power bus
    tonic_e = alloc(8, 1, -65.0, -55.0, 100.0, 10.0, 10.0, 10.0)
    tonic_i = alloc(8, -1, -65.0, -55.0, 100.0, 10.0, 10.0, 10.0)
    add_conn(vel_ids, tonic_e, 2.0, 300.0)
    add_conn(vel_ids, tonic_i, 2.0, 300.0)

    # 3. Looming arrest & walking enable
    loom_inh = alloc(6, -1, -65.0, -55.0, 100.0, 20.0, 15.0, 20.0)
    walk_en = alloc(8, 1, -65.0, -55.0, 100.0, 20.0, 10.0, 20.0)
    add_conn(eye_ids, loom_inh, 1.2, 300.0)
    add_conn(tonic_e, walk_en, 1.0, 300.0)
    add_conn(loom_inh, walk_en, 3.0, 300.0)

    # 4. 4-stage symmetric quadrature CPG (0 -> 1 -> 2 -> 3 -> 0, ~2.3 Hz)
    cpg_e = []
    cpg_i = []
    for k in range(4):
        cpg_e.append(alloc(4, 1, -65.0, -55.0, 40.0, 80.0, 20.0, 50.0))
        cpg_i.append(alloc(4, -1, -65.0, -55.0, 40.0, 80.0, 20.0, 50.0))
    for k in range(4):
        drive_g = 0.612 if k == 0 else 0.600
        both_k = cpg_e[k] + cpg_i[k]
        add_conn(walk_en, both_k, drive_g, 300.0)
        add_conn(cpg_e[(k - 1) % 4], both_k, 0.45, 300.0)
        add_conn(cpg_i[(k + 1) % 4], both_k, 0.90, 300.0)
        add_conn(cpg_i[(k + 2) % 4], both_k, 1.00, 300.0)
        add_conn(loom_inh, both_k, 3.00, 300.0)

    # 5. Cue detection & tristable recurrent memory latch (OFF / MEM0 / MEM1)
    cue0_e = alloc(4, 1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    cue0_i = alloc(4, -1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    cue1_e = alloc(4, 1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    cue1_i = alloc(4, -1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    add_conn(rec_C0, cue0_e + cue0_i, 1.20, 300.0)
    add_conn(rec_C1, cue1_e + cue1_i, 1.20, 300.0)

    cue0_det = alloc(4, 1, -65.0, -55.0, 100.0, 40.0, 20.0, 20.0)
    cue1_det = alloc(4, 1, -65.0, -55.0, 100.0, 40.0, 20.0, 20.0)
    add_conn(cue0_e, cue0_det, 0.70, 300.0)
    add_conn(cue1_i, cue0_det, 1.50, 300.0)
    add_conn(cue1_e, cue1_det, 0.70, 300.0)
    add_conn(cue0_i, cue1_det, 1.50, 300.0)

    mem0_e = alloc(8, 1, -60.0, -55.0, 100.0, 80.0, 20.0, 50.0)
    mem0_i = alloc(4, -1, -60.0, -55.0, 100.0, 80.0, 20.0, 50.0)
    mem1_e = alloc(8, 1, -60.0, -55.0, 100.0, 80.0, 20.0, 50.0)
    mem1_i = alloc(4, -1, -60.0, -55.0, 100.0, 80.0, 20.0, 50.0)

    add_conn(cue0_det, mem0_e + mem0_i, 0.80, 300.0)
    add_conn(mem0_e, mem0_e + mem0_i, 1.20, 300.0)
    add_conn(mem1_i, mem0_e + mem0_i, 2.00, 300.0)

    add_conn(cue1_det, mem1_e + mem1_i, 0.80, 300.0)
    add_conn(mem1_e, mem1_e + mem1_i, 1.20, 300.0)
    add_conn(mem0_i, mem1_e + mem1_i, 2.00, 300.0)

    not_mem0 = alloc(4, -1, -65.0, -55.0, 100.0, 20.0, 10.0, 20.0)
    not_mem1 = alloc(4, -1, -65.0, -55.0, 100.0, 20.0, 10.0, 20.0)
    add_conn(tonic_e, not_mem0, 1.00, 300.0)
    add_conn(mem0_i, not_mem0, 3.00, 300.0)
    add_conn(tonic_e, not_mem1, 1.00, 300.0)
    add_conn(mem1_i, not_mem1, 3.00, 300.0)

    # 6. Olfactory plume readouts (4-pole smoothed) & memory-gated stereo comparators
    al_e = alloc(4, 1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    al_i = alloc(4, -1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    ar_e = alloc(4, 1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    ar_i = alloc(4, -1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    bl_e = alloc(4, 1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    bl_i = alloc(4, -1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    br_e = alloc(4, 1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)
    br_i = alloc(4, -1, -65.0, -60.0, 10.0, 80.0, 20.0, 20.0)

    add_conn(rec_AL, al_e + al_i, 1.20, 300.0)
    add_conn(rec_AR, ar_e + ar_i, 1.20, 300.0)
    add_conn(rec_BL, bl_e + bl_i, 1.20, 300.0)
    add_conn(rec_BR, br_e + br_i, 1.20, 300.0)

    gate_al = alloc(4, 1, -60.0, -55.0, 40.0, 40.0, 20.0, 20.0)
    gate_ar = alloc(4, 1, -60.0, -55.0, 40.0, 40.0, 20.0, 20.0)
    gate_bl = alloc(4, 1, -60.0, -55.0, 40.0, 40.0, 20.0, 20.0)
    gate_br = alloc(4, 1, -60.0, -55.0, 40.0, 40.0, 20.0, 20.0)

    # Balanced Weber-contrast comparators (ratio 2.25 balances E/I at -55 mV)
    add_conn(mem0_e, gate_al + gate_ar, 0.08, 300.0)
    add_conn(not_mem0, gate_al + gate_ar, 4.00, 300.0)
    add_conn(al_e, gate_al, 1.80, 300.0)
    add_conn(ar_i, gate_al, 4.05, 300.0)
    add_conn(ar_e, gate_ar, 1.80, 300.0)
    add_conn(al_i, gate_ar, 4.05, 300.0)

    add_conn(mem1_e, gate_bl + gate_br, 0.08, 300.0)
    add_conn(not_mem1, gate_bl + gate_br, 4.00, 300.0)
    add_conn(bl_e, gate_bl, 1.80, 300.0)
    add_conn(br_i, gate_bl, 4.05, 300.0)
    add_conn(br_e, gate_br, 1.80, 300.0)
    add_conn(bl_i, gate_br, 4.05, 300.0)

    # Source-core arrival arrest (prevents overshooting target source)
    arrive_a = alloc(4, -1, -60.0, -55.0, 100.0, 40.0, 20.0, 20.0)
    arrive_b = alloc(4, -1, -60.0, -55.0, 100.0, 40.0, 20.0, 20.0)

    add_conn(rec_AL + rec_AR, arrive_a, 0.74, 300.0)
    add_conn(tonic_i, arrive_a, 1.20, 300.0)
    add_conn(cue0_i, arrive_a, 0.50, 300.0)
    add_conn(cue1_i, arrive_a, 0.50, 300.0)
    add_conn(not_mem0, arrive_a, 4.00, 300.0)

    add_conn(rec_BL + rec_BR, arrive_b, 0.74, 300.0)
    add_conn(tonic_i, arrive_b, 1.20, 300.0)
    add_conn(cue0_i, arrive_b, 0.50, 300.0)
    add_conn(cue1_i, arrive_b, 0.50, 300.0)
    add_conn(not_mem1, arrive_b, 4.00, 300.0)

    add_conn(arrive_a, walk_en, 8.00, 300.0)
    add_conn(arrive_b, walk_en, 8.00, 300.0)
    for k in range(4):
        add_conn(arrive_a, cpg_e[k] + cpg_i[k], 8.00, 300.0)
        add_conn(arrive_b, cpg_e[k] + cpg_i[k], 8.00, 300.0)

    # 7. Differential steering modulator
    steer_l_e = alloc(4, 1, -65.0, -60.0, 10.0, 40.0, 20.0, 20.0)
    steer_l_i = alloc(4, -1, -65.0, -60.0, 10.0, 40.0, 20.0, 20.0)
    steer_r_e = alloc(4, 1, -65.0, -60.0, 10.0, 40.0, 20.0, 20.0)
    steer_r_i = alloc(4, -1, -65.0, -60.0, 10.0, 40.0, 20.0, 20.0)

    add_conn(gate_al, steer_l_e + steer_l_i, 1.00, 300.0)
    add_conn(gate_bl, steer_l_e + steer_l_i, 1.00, 300.0)
    add_conn(gate_ar, steer_r_e + steer_r_i, 1.00, 300.0)
    add_conn(gate_br, steer_r_e + steer_r_i, 1.00, 300.0)

    steer_inh_l = alloc(4, -1, -65.0, -60.0, 10.0, 20.0, 15.0, 15.0)
    steer_inh_r = alloc(4, -1, -65.0, -60.0, 10.0, 20.0, 15.0, 15.0)
    add_conn(tonic_e, steer_inh_l + steer_inh_r, 0.444, 300.0)
    add_conn(steer_l_e, steer_inh_l, 0.50, 300.0)
    add_conn(steer_l_i, steer_inh_r, 0.75, 300.0)
    add_conn(steer_r_e, steer_inh_r, 0.50, 300.0)
    add_conn(steer_r_i, steer_inh_l, 0.75, 300.0)

    x1_l = alloc(4, 1, -65.0, -55.0, 15.0, 10.0, 10.0, 10.0)
    x3_l = alloc(4, 1, -65.0, -55.0, 15.0, 10.0, 10.0, 10.0)
    x1_r = alloc(4, 1, -65.0, -55.0, 15.0, 10.0, 10.0, 10.0)
    x3_r = alloc(4, 1, -65.0, -55.0, 15.0, 10.0, 10.0, 10.0)

    add_conn(cpg_e[1], x1_l + x1_r, 0.80, 300.0)
    add_conn(cpg_e[3], x3_l + x3_r, 0.80, 300.0)
    add_conn(steer_inh_l, x1_l + x3_l, 1.00, 300.0)
    add_conn(steer_inh_r, x1_r + x3_r, 1.00, 300.0)

    # 8. Closed-form damped Jacobian pseudoinverse per leg -> motor pools
    # Baseline tonic co-activation on all 84 motor pools eliminates deadzone
    all_motors = list(range(234, 402))
    add_conn(tonic_e, all_motors, 0.12, 300.0)

    def add_motor_torque(src_list, leg_idx, tau_vec, ref_rate):
        for j_local in range(7):
            val = float(tau_vec[j_local])
            if abs(val) < 1e-4:
                continue
            joint_idx = 7 * leg_idx + j_local
            pool_idx = 2 * joint_idx if val > 0.0 else (2 * joint_idx + 1)
            dst_cells = [int(motor_pool_cells[pool_idx, 0]), int(motor_pool_cells[pool_idx, 1])]
            dg_e = abs(val) / 98.0
            add_conn(src_list, dst_cells, dg_e, ref_rate)

    lam = 0.5
    k_spring = 10.0
    post_z = [-1.20, -1.08, -0.96, -1.20, -1.08, -0.96]
    amp_z_up = 1.90
    amp_z_dn = 0.40
    amp_x = 0.55
    tripod_a = [0, 2, 4]
    left_legs = [0, 1, 2]

    for leg_idx in range(6):
        j_blk = foot_jac[leg_idx, :, 7 * leg_idx : 7 * leg_idx + 7]
        g00 = float(np.sum(j_blk[0] * j_blk[0])) + lam
        g01 = float(np.sum(j_blk[0] * j_blk[1]))
        g02 = float(np.sum(j_blk[0] * j_blk[2]))
        g11 = float(np.sum(j_blk[1] * j_blk[1])) + lam
        g12 = float(np.sum(j_blk[1] * j_blk[2]))
        g22 = float(np.sum(j_blk[2] * j_blk[2])) + lam

        c00 = g11 * g22 - g12 * g12
        c01 = g02 * g12 - g01 * g22
        c02 = g01 * g12 - g02 * g11
        c11 = g00 * g22 - g02 * g02
        c12 = g01 * g02 - g00 * g12
        c22 = g00 * g11 - g01 * g01
        det = g00 * c00 + g01 * c01 + g02 * c02

        u_x = (c00 * j_blk[0] + c01 * j_blk[1] + c02 * j_blk[2]) / det
        u_z = (c02 * j_blk[0] + c12 * j_blk[1] + c22 * j_blk[2]) / det

        # Constant downward posture torque (coplanar foot plane)
        add_motor_torque(tonic_e, leg_idx, k_spring * post_z[leg_idx] * u_z, 300.0)

        is_a = leg_idx in tripod_a
        is_left = leg_idx in left_legs
        lift_pool = cpg_e[0] if is_a else cpg_e[2]
        stance_pool = cpg_e[2] if is_a else cpg_e[0]
        pro_pool = (x1_l if is_left else x1_r) if is_a else (x3_l if is_left else x3_r)
        ret_pool = (x3_l if is_left else x3_r) if is_a else (x1_l if is_left else x1_r)

        add_motor_torque(lift_pool, leg_idx, k_spring * amp_z_up * u_z, 300.0)
        add_motor_torque(stance_pool, leg_idx, -k_spring * amp_z_dn * u_z, 300.0)
        add_motor_torque(pro_pool, leg_idx, k_spring * amp_x * u_x, 140.0)
        add_motor_torque(ret_pool, leg_idx, -k_spring * amp_x * u_x, 140.0)

    keys_sorted = sorted(syn.keys())
    m_syn = len(keys_sorted)
    sources = np.zeros(m_syn, dtype=np.int32)
    destinations = np.zeros(m_syn, dtype=np.int32)
    weights = np.zeros(m_syn, dtype=np.float64)
    for idx, pair in enumerate(keys_sorted):
        sources[idx] = pair[0]
        destinations[idx] = pair[1]
        w_val = syn[pair]
        if w_val > 10.0:
            w_val = 10.0
        weights[idx] = w_val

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
