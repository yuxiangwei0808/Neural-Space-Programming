def build(context):
    n = int(context['n'])
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)

    rest = np.full(n, -65.0, dtype=np.float64)
    threshold = np.full(n, -55.0, dtype=np.float64)
    tau_m = np.full(n, 20.0, dtype=np.float64)
    tau_e = np.full(n, 10.0, dtype=np.float64)
    tau_i = np.full(n, 10.0, dtype=np.float64)
    tau_a = np.full(n, 100.0, dtype=np.float64)
    adapt_jump = np.zeros(n, dtype=np.float64)
    refractory = np.full(n, 2.0, dtype=np.float64)
    input_weight = np.zeros(n, dtype=np.float64)
    graded_gain = np.full(n, 10.0, dtype=np.float64)

    syn_map = {}

    def set_group(indices, sign_val, v_rest, v_th, tm, te, ti, gain, w_in=0.0):
        for idx in indices:
            signs[idx] = sign_val
            rest[idx] = v_rest
            threshold[idx] = v_th
            tau_m[idx] = tm
            tau_e[idx] = te
            tau_i[idx] = ti
            graded_gain[idx] = gain
            if w_in > 0.0:
                input_weight[idx] = w_in

    def connect(srcs, dsts, weight):
        w = float(weight)
        if w <= 1e-7:
            return
        if w > 10.0:
            w = 10.0
        for s in srcs:
            si = int(s)
            for d in dsts:
                di = int(d)
                if si != di:
                    prev = syn_map.get((si, di), 0.0)
                    nw = prev + w
                    if nw > 10.0:
                        nw = 10.0
                    syn_map[(si, di)] = nw

    def inv3x3(m):
        a00, a01, a02 = m[0][0], m[0][1], m[0][2]
        a10, a11, a12 = m[1][0], m[1][1], m[1][2]
        a20, a21, a22 = m[2][0], m[2][1], m[2][2]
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

    def norm_damped_pinv(jmat, lam):
        gram = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for r in range(3):
            for c in range(3):
                s = 0.0
                for k in range(7):
                    s = s + float(jmat[r, k]) * float(jmat[c, k])
                if r == c:
                    s = s + lam
                gram[r][c] = s
        ginv = inv3x3(gram)
        pinv = []
        for k in range(7):
            row = [0.0, 0.0, 0.0]
            for c in range(3):
                s = 0.0
                for r in range(3):
                    s = s + float(jmat[r, k]) * ginv[r][c]
                row[c] = s
            pinv.append(row)
        for c in range(3):
            diag = 0.0
            for k in range(7):
                diag = diag + float(jmat[c, k]) * pinv[k][c]
            if diag > 1e-6:
                for k in range(7):
                    pinv[k][c] = pinv[k][c] / diag
        return pinv

    # 1. Identify pure olfactory glomeruli from context profiles
    pA = context['odor_profile_A']
    pB = context['odor_profile_B']
    pC0 = context['odor_profile_cue0']
    pC1 = context['odor_profile_cue1']
    pure_A = []
    pure_B = []
    pure_c0 = []
    pure_c1 = []
    for g in range(23):
        if pA[g] > 0.12 and pB[g] < 0.01 and pC0[g] < 0.01 and pC1[g] < 0.01:
            pure_A.append(g)
        if pB[g] > 0.12 and pA[g] < 0.01 and pC0[g] < 0.01 and pC1[g] < 0.01:
            pure_B.append(g)
        if pC0[g] > 0.12 and pA[g] < 0.01 and pB[g] < 0.01 and pC1[g] < 0.01:
            pure_c0.append(g)
        if pC1[g] > 0.12 and pA[g] < 0.01 and pB[g] < 0.01 and pC0[g] < 0.01:
            pure_c1.append(g)

    rec_AL = [180 + g for g in pure_A]
    rec_AR = [203 + g for g in pure_A]
    rec_BL = [180 + g for g in pure_B]
    rec_BR = [203 + g for g in pure_B]
    rec_c0 = [180 + g for g in pure_c0] + [203 + g for g in pure_c0]
    rec_c1 = [180 + g for g in pure_c1] + [203 + g for g in pure_c1]

    joint_angle_sensors = list(range(0, 84))
    eye_sensors = list(range(226, 234))
    motor_all = list(range(234, 402))

    # 2. Allocate 8-cell interneuron pools (indices 402..785)
    tonic = list(range(402, 410))
    i_tonic = list(range(410, 418))
    posture_pool = list(range(418, 426))
    i_arrest = list(range(426, 434))

    cue0_det = list(range(434, 442))
    cue1_det = list(range(442, 450))
    mem_A = list(range(450, 458))
    mem_B = list(range(458, 466))
    i_mem_A = list(range(466, 474))
    i_mem_B = list(range(474, 482))
    i_gate_A = list(range(482, 490))
    i_gate_B = list(range(490, 498))

    lp_AL = list(range(498, 506))
    lp_AR = list(range(506, 514))
    lp_BL = list(range(514, 522))
    lp_BR = list(range(522, 530))

    e_AL = list(range(530, 538))
    i_AL = list(range(538, 546))
    e_AR = list(range(546, 554))
    i_AR = list(range(554, 562))
    e_BL = list(range(562, 570))
    i_BL = list(range(570, 578))
    e_BR = list(range(578, 586))
    i_BR = list(range(586, 594))

    cmp_AL = list(range(594, 602))
    cmp_AR = list(range(602, 610))
    cmp_BL = list(range(610, 618))
    cmp_BR = list(range(618, 626))
    i_steer_L = list(range(626, 634))
    i_steer_R = list(range(634, 642))
    e_steer_L = list(range(642, 650))
    e_steer_R = list(range(650, 658))

    arrive_A = list(range(658, 666))
    arrive_B = list(range(666, 674))

    e_Q = [list(range(674 + 16 * k, 682 + 16 * k)) for k in range(4)]
    i_Q = [list(range(682 + 16 * k, 690 + 16 * k)) for k in range(4)]

    lift_A = list(range(738, 746))
    lift_B = list(range(746, 754))
    stride_LA = list(range(754, 762))
    stride_LB = list(range(762, 770))
    stride_RA = list(range(770, 778))
    stride_RB = list(range(778, 786))

    # 3. Configure cell parameters (low-ripple proprioception, low-noise motor pools, all graded)
    set_group(joint_angle_sensors, 1, -65.0, -60.0, 25.0, 20.0, 10.0, 8.0, 0.40)
    set_group(eye_sensors, 1, -68.0, -60.0, 15.0, 10.0, 10.0, 20.0, 1.20)
    set_group(rec_c0 + rec_c1, 1, -68.0, -56.0, 80.0, 20.0, 10.0, 20.0, 0.60)
    set_group(rec_AL + rec_AR + rec_BL + rec_BR, 1, -65.0, -60.0, 80.0, 20.0, 10.0, 12.0, 1.25)
    set_group(motor_all, 1, -65.0, -60.0, 5.0, 6.0, 8.0, 6.0)

    set_group(tonic, 1, -68.0, -55.0, 10.0, 10.0, 10.0, 25.0)
    set_group(i_tonic, -1, -68.0, -55.0, 10.0, 10.0, 10.0, 25.0)
    set_group(posture_pool, 1, -68.0, -55.0, 10.0, 10.0, 10.0, 25.0)
    set_group(i_arrest, -1, -68.0, -55.0, 15.0, 10.0, 10.0, 30.0)

    set_group(cue0_det + cue1_det, 1, -68.0, -52.0, 60.0, 20.0, 10.0, 30.0)
    set_group(mem_A + mem_B, 1, -68.0, -52.0, 60.0, 20.0, 20.0, 25.0)
    set_group(i_mem_A + i_mem_B, -1, -68.0, -52.0, 20.0, 10.0, 10.0, 25.0)
    set_group(i_gate_A + i_gate_B, -1, -68.0, -55.0, 15.0, 10.0, 10.0, 25.0)

    set_group(lp_AL + lp_AR + lp_BL + lp_BR, 1, -65.0, -60.0, 80.0, 20.0, 10.0, 12.0)
    set_group(e_AL + e_AR + e_BL + e_BR, 1, -65.0, -60.0, 80.0, 20.0, 10.0, 12.0)
    set_group(i_AL + i_AR + i_BL + i_BR, -1, -65.0, -60.0, 80.0, 20.0, 10.0, 12.0)
    set_group(cmp_AL + cmp_AR + cmp_BL + cmp_BR, 1, -63.0, -55.0, 80.0, 20.0, 20.0, 40.0)
    set_group(i_steer_L + i_steer_R, -1, -65.0, -59.0, 40.0, 20.0, 10.0, 15.0)
    set_group(e_steer_L + e_steer_R, 1, -65.0, -59.0, 40.0, 20.0, 10.0, 15.0)
    set_group(arrive_A + arrive_B, 1, -65.0, -50.0, 60.0, 20.0, 20.0, 100.0)

    for k in range(4):
        set_group(e_Q[k], 1, -62.0, -54.0, 60.0, 16.0, 38.0, 40.0)
        set_group(i_Q[k], -1, -62.0, -54.0, 60.0, 16.0, 38.0, 40.0)

    set_group(lift_A + lift_B, 1, -68.0, -52.0, 10.0, 8.0, 10.0, 22.0)
    set_group(stride_LA + stride_LB + stride_RA + stride_RB, 1, -68.0, -50.0, 12.0, 8.0, 12.0, 18.0)

    # 4. Wire tonic reference and arrest pathways
    connect(joint_angle_sensors, tonic, 0.035)
    connect(tonic, i_tonic, 2.00 / (8.0 * 300.0 * 0.010))
    connect(tonic, posture_pool, 2.00 / (8.0 * 300.0 * 0.010))
    connect(eye_sensors, i_arrest, 1.80 / (8.0 * 300.0 * 0.010))
    connect(arrive_A + arrive_B, i_arrest, 1.80 / (8.0 * 60.0 * 0.010))

    # 5. Wire carrier-immune cue decoding and tristable working memory
    connect(rec_c0, cue0_det, 1.20 / (float(len(rec_c0)) * 93.0 * 0.020))
    connect(rec_c1, cue1_det, 1.20 / (float(len(rec_c1)) * 93.0 * 0.020))
    connect(cue0_det, mem_A, 1.20 / (8.0 * 300.0 * 0.020))
    connect(cue1_det, mem_B, 1.20 / (8.0 * 300.0 * 0.020))
    connect(mem_A, mem_A, 1.40 / (7.0 * 300.0 * 0.020))
    connect(mem_B, mem_B, 1.40 / (7.0 * 300.0 * 0.020))
    connect(mem_A, i_mem_A, 1.40 / (8.0 * 300.0 * 0.010))
    connect(mem_B, i_mem_B, 1.40 / (8.0 * 300.0 * 0.010))
    connect(i_mem_A, mem_B, 3.00 / (8.0 * 300.0 * 0.020))
    connect(i_mem_B, mem_A, 3.00 / (8.0 * 300.0 * 0.020))

    connect(tonic, i_gate_A + i_gate_B, 1.50 / (8.0 * 300.0 * 0.010))
    connect(i_mem_A, i_gate_A, 5.00 / (8.0 * 300.0 * 0.010))
    connect(i_mem_B, i_gate_B, 5.00 / (8.0 * 300.0 * 0.010))

    # 6. Wire 3-stage low-pass bilateral odour relays, exact common-mode comparator, and hotspot arrival
    w_lp = 0.0030 / (float(len(rec_AL)) * 0.020)
    connect(rec_AL, lp_AL, w_lp)
    connect(rec_AR, lp_AR, w_lp)
    connect(rec_BL, lp_BL, w_lp)
    connect(rec_BR, lp_BR, w_lp)

    w_rel = 0.0032 / (8.0 * 0.020)
    connect(lp_AL, e_AL + i_AL, w_rel)
    connect(lp_AR, e_AR + i_AR, w_rel)
    connect(lp_BL, e_BL + i_BL, w_rel)
    connect(lp_BR, e_BR + i_BR, w_rel)

    v0_cmp = -56.6
    ge_mem_cmp = (-63.0 - v0_cmp) / v0_cmp
    ratio_cmp = (-v0_cmp) / (80.0 + v0_cmp)
    alpha_cmp = 0.0060
    w_cmp_m = ge_mem_cmp / (8.0 * 300.0 * 0.020)
    w_cmp_e = alpha_cmp / (8.0 * 0.020)
    w_cmp_i = (alpha_cmp * ratio_cmp) / (8.0 * 0.020)
    w_cmp_g = 15.0 / (8.0 * 300.0 * 0.020)

    connect(mem_A, cmp_AL + cmp_AR, w_cmp_m)
    connect(i_gate_A, cmp_AL + cmp_AR, w_cmp_g)
    connect(e_AL, cmp_AL, w_cmp_e)
    connect(i_AR, cmp_AL, w_cmp_i)
    connect(e_AR, cmp_AR, w_cmp_e)
    connect(i_AL, cmp_AR, w_cmp_i)

    connect(mem_B, cmp_BL + cmp_BR, w_cmp_m)
    connect(i_gate_B, cmp_BL + cmp_BR, w_cmp_g)
    connect(e_BL, cmp_BL, w_cmp_e)
    connect(i_BR, cmp_BL, w_cmp_i)
    connect(e_BR, cmp_BR, w_cmp_e)
    connect(i_BL, cmp_BR, w_cmp_i)

    w_steer = 0.50 / (8.0 * 300.0 * 0.020)
    connect(cmp_AL + cmp_BL, i_steer_L + e_steer_L, w_steer)
    connect(cmp_AR + cmp_BR, i_steer_R + e_steer_R, w_steer)

    w_arr_i = 2.00 / (8.0 * 300.0 * 0.020)
    w_arr_g = 10.0 / (8.0 * 300.0 * 0.020)
    w_arr_e = 0.005319 / (16.0 * 0.020)
    connect(i_tonic, arrive_A + arrive_B, w_arr_i)
    connect(i_gate_A, arrive_A, w_arr_g)
    connect(i_gate_B, arrive_B, w_arr_g)
    connect(e_AL + e_AR, arrive_A, w_arr_e)
    connect(e_BL + e_BR, arrive_B, w_arr_e)

    # 7. Wire 4-stage antiphase quadrature CPG (~2.7 Hz) and phase-aligned lift/stride gait pools
    for k in range(4):
        dst_k = e_Q[k] + i_Q[k]
        ge_ton_k = 0.248 if k == 0 else 0.240
        connect(tonic, dst_k, ge_ton_k / (8.0 * 300.0 * 0.016))
        connect(e_Q[(k - 1) % 4], dst_k, 0.30 / (8.0 * 300.0 * 0.016))
        connect(i_Q[(k + 1) % 4], dst_k, 1.40 / (8.0 * 300.0 * 0.038))
        connect(i_Q[(k + 2) % 4], dst_k, 1.50 / (8.0 * 300.0 * 0.038))
        connect(i_arrest, dst_k, 5.00 / (8.0 * 300.0 * 0.038))

    # Lift stays active through lift initiation (Q0/Q2) AND forward swing (Q1/Q3), with clean double-support handoff
    connect(e_Q[0], lift_A, 0.90 / (8.0 * 300.0 * 0.008))
    connect(e_Q[1], lift_A, 0.80 / (8.0 * 300.0 * 0.008))
    connect(i_Q[2], lift_A, 2.00 / (8.0 * 300.0 * 0.010))
    connect(i_Q[3], lift_A, 2.00 / (8.0 * 300.0 * 0.010))
    connect(i_arrest, lift_A, 5.00 / (8.0 * 300.0 * 0.010))

    connect(e_Q[2], lift_B, 0.90 / (8.0 * 300.0 * 0.008))
    connect(e_Q[3], lift_B, 0.80 / (8.0 * 300.0 * 0.008))
    connect(i_Q[0], lift_B, 2.00 / (8.0 * 300.0 * 0.010))
    connect(i_Q[1], lift_B, 2.00 / (8.0 * 300.0 * 0.010))
    connect(i_arrest, lift_B, 5.00 / (8.0 * 300.0 * 0.010))

    w_str_e = 0.80 / (8.0 * 300.0 * 0.008)
    w_str_opp = 1.40 / (8.0 * 300.0 * 0.012)
    w_str_inh = 0.42 / (8.0 * 235.0 * 0.012)
    w_str_bst = 0.16 / (8.0 * 235.0 * 0.008)
    w_str_arr = 5.00 / (8.0 * 300.0 * 0.012)

    connect(e_Q[1], stride_LA + stride_RA, w_str_e)
    connect(i_Q[3], stride_LA + stride_RA, w_str_opp)
    connect(e_Q[3], stride_LB + stride_RB, w_str_e)
    connect(i_Q[1], stride_LB + stride_RB, w_str_opp)
    connect(i_steer_L, stride_LA + stride_LB, w_str_inh)
    connect(e_steer_R, stride_LA + stride_LB, w_str_bst)
    connect(i_steer_R, stride_RA + stride_RB, w_str_inh)
    connect(e_steer_L, stride_RA + stride_RB, w_str_bst)
    connect(i_arrest, stride_LA + stride_LB + stride_RA + stride_RB, w_str_arr)

    # 8. Wire low-noise proprioceptive virtual springs (k_v = 12, k_eff = 22 nN*m/rad)
    #    plus COM-balanced posture, full tarsal-clearing lift, stance weight transfer, and stride
    connect(tonic, motor_all, 0.050 / (8.0 * 300.0 * 0.006))

    pool_cells = context['motor_pool_cells']
    pool_act = context['motor_pool_actuator']
    pool_sign = context['motor_pool_sign']
    pos_cells = [[] for idx in range(42)]
    neg_cells = [[] for idx in range(42)]
    for p in range(len(pool_act)):
        a = int(pool_act[p])
        c0 = int(pool_cells[p, 0])
        c1 = int(pool_cells[p, 1])
        if float(pool_sign[p]) > 0.0:
            pos_cells[a] = [c0, c1]
        else:
            neg_cells[a] = [c0, c1]

    w_kv = 0.1524
    for a in range(42):
        connect([2 * a], neg_cells[a], w_kv)
        connect([2 * a + 1], pos_cells[a], w_kv)

    def wire_torque(src_pool, joint_ids, tau_vec, r_ref):
        scale = 41.0 * float(len(src_pool)) * r_ref * 0.006
        for k in range(7):
            a = joint_ids[k]
            tval = tau_vec[k]
            if tval > 1e-4:
                connect(src_pool, pos_cells[a], tval / scale)
            elif tval < -1e-4:
                connect(src_pool, neg_cells[a], (-tval) / scale)

    j_all = context['foot_jacobian_mm_per_rad']
    foot_pos = context['neutral_foot_positions_body_mm']

    tripod_a_legs = set([0, 2, 4])
    left_legs = set([0, 1, 2])
    k_eff = 22.0
    z_floor = -1.25
    dz_lift_clear_cls = [0.46, 0.62, 0.62]
    ax_stride = 0.29
    fz_base_cls = [0.66, 2.08, 2.29]
    fz_extra_cls = [0.50, 1.56, 1.72]

    for leg in range(6):
        lcls = leg % 3
        j_ids = [7 * leg + k for k in range(7)]
        j_mat = j_all[leg, :, 7 * leg : 7 * leg + 7]
        pinv = norm_damped_pinv(j_mat, 0.20)
        z_neut = float(foot_pos[leg, 2])
        dz_post = z_floor - z_neut
        dz_swing = dz_post + dz_lift_clear_cls[lcls]
        fz_base = fz_base_cls[lcls]
        fz_extra = fz_extra_cls[lcls]

        tau_post = []
        tau_lift = []
        tau_extra = []
        tau_fwd = []
        tau_bwd = []
        for k in range(7):
            jz = float(j_mat[2, k])
            tp = k_eff * pinv[k][2] * dz_post - jz * fz_base
            tswing = k_eff * pinv[k][2] * dz_swing
            tl = tswing - tp
            te_val = -jz * fz_extra
            tf = k_eff * pinv[k][0] * ax_stride
            tau_post.append(tp)
            tau_lift.append(tl)
            tau_extra.append(te_val)
            tau_fwd.append(tf)
            tau_bwd.append(-tf)

        wire_torque(posture_pool, j_ids, tau_post, 300.0)
        if leg in tripod_a_legs:
            wire_torque(lift_A, j_ids, tau_lift, 300.0)
            wire_torque(lift_B, j_ids, tau_extra, 300.0)
            if leg in left_legs:
                wire_torque(stride_LA, j_ids, tau_fwd, 220.0)
                wire_torque(stride_LB, j_ids, tau_bwd, 220.0)
            else:
                wire_torque(stride_RA, j_ids, tau_fwd, 220.0)
                wire_torque(stride_RB, j_ids, tau_bwd, 220.0)
        else:
            wire_torque(lift_B, j_ids, tau_lift, 300.0)
            wire_torque(lift_A, j_ids, tau_extra, 300.0)
            if leg in left_legs:
                wire_torque(stride_LB, j_ids, tau_fwd, 220.0)
                wire_torque(stride_LA, j_ids, tau_bwd, 220.0)
            else:
                wire_torque(stride_RB, j_ids, tau_fwd, 220.0)
                wire_torque(stride_RA, j_ids, tau_bwd, 220.0)

    reset = np.clip(threshold - 5.0, -75.0, -45.0)
    input_weight[234:] = 0.0

    src_list = []
    dst_list = []
    w_list = []
    for pair in sorted(syn_map.keys()):
        src_list.append(pair[0])
        dst_list.append(pair[1])
        w_list.append(syn_map[pair])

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
        'sources': np.array(src_list, dtype=np.int32),
        'destinations': np.array(dst_list, dtype=np.int32),
        'weights': np.array(w_list, dtype=np.float64),
    }
