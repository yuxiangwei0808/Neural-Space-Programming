def build(context):
    n = int(context['n'])
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)

    rest = np.full(n, -65.0, dtype=np.float64)
    reset = np.full(n, -65.0, dtype=np.float64)
    threshold = np.full(n, -55.0, dtype=np.float64)
    tau_m = np.full(n, 20.0, dtype=np.float64)
    tau_e = np.full(n, 10.0, dtype=np.float64)
    tau_i = np.full(n, 10.0, dtype=np.float64)
    tau_a = np.full(n, 100.0, dtype=np.float64)
    adapt_jump = np.zeros(n, dtype=np.float64)
    refractory = np.full(n, 2.0, dtype=np.float64)
    input_weight = np.zeros(n, dtype=np.float64)
    graded_gain = np.zeros(n, dtype=np.float64)

    inter = context['idx_interneurons']
    cursor = [0]

    def alloc(count, sign_val, rest_v, th_v, tm_v, te_v, ti_v, gain_v):
        start = cursor[0]
        ids = [int(inter[start + k]) for k in range(count)]
        cursor[0] = start + count
        for c in ids:
            signs[c] = sign_val
            rest[c] = rest_v
            reset[c] = rest_v
            threshold[c] = th_v
            tau_m[c] = tm_v
            tau_e[c] = te_v
            tau_i[c] = ti_v
            graded_gain[c] = gain_v
        return ids

    syn = {}

    def add_syn(src_ids, dst_ids, g_target, r_ref):
        if len(src_ids) == 0 or len(dst_ids) == 0 or g_target <= 0.0:
            return
        n_src = float(len(src_ids))
        for d in dst_ids:
            for s in src_ids:
                if s == d:
                    continue
                t_syn = float(tau_e[d]) if int(signs[s]) > 0 else float(tau_i[d])
                w = g_target / (n_src * r_ref * (t_syn / 1000.0))
                if w > 0.0:
                    key = (s, d)
                    syn[key] = syn.get(key, 0.0) + w

    def add_rec(ids, g_target, r_ref):
        n_in = float(len(ids) - 1)
        if n_in <= 0.0 or g_target <= 0.0:
            return
        for d in ids:
            t_syn = float(tau_e[d]) if int(signs[ids[0]]) > 0 else float(tau_i[d])
            w = g_target / (n_in * r_ref * (t_syn / 1000.0))
            for s in ids:
                if s != d and w > 0.0:
                    key = (s, d)
                    syn[key] = syn.get(key, 0.0) + w

    vel_ids = list(range(84, 168))
    for c in vel_ids:
        signs[c] = 1
        rest[c] = -65.0
        reset[c] = -65.0
        threshold[c] = -60.0
        tau_m[c] = 30.0
        tau_e[c] = 20.0
        tau_i[c] = 10.0
        input_weight[c] = 1.5
        graded_gain[c] = 10.0

    olf_l_ids = list(range(180, 203))
    olf_r_ids = list(range(203, 226))
    olf_all_ids = olf_l_ids + olf_r_ids
    for c in olf_all_ids:
        signs[c] = 1
        rest[c] = -60.0
        reset[c] = -60.0
        threshold[c] = -55.0
        tau_m[c] = 80.0
        tau_e[c] = 20.0
        tau_i[c] = 20.0
        input_weight[c] = 1.5
        graded_gain[c] = 10.0

    eye_ids = list(range(226, 234))
    for c in eye_ids:
        signs[c] = 1
        rest[c] = -65.0
        reset[c] = -65.0
        threshold[c] = -60.0
        tau_m[c] = 20.0
        tau_e[c] = 10.0
        tau_i[c] = 10.0
        input_weight[c] = 1.5
        graded_gain[c] = 15.0

    motor_ids = list(range(234, 402))
    for c in motor_ids:
        signs[c] = 1
        rest[c] = -65.0
        reset[c] = -65.0
        threshold[c] = -60.0
        tau_m[c] = 10.0
        tau_e[c] = 10.0
        tau_i[c] = 10.0
        graded_gain[c] = 30.0

    pos_motor = {}
    neg_motor = {}
    pool_cells = context['motor_pool_cells']
    pool_act = context['motor_pool_actuator']
    pool_sign = context['motor_pool_sign']
    for p in range(len(pool_act)):
        a = int(pool_act[p])
        cells_p = [int(pool_cells[p, 0]), int(pool_cells[p, 1])]
        if float(pool_sign[p]) > 0.0:
            pos_motor[a] = cells_p
        else:
            neg_motor[a] = cells_p

    tonic = alloc(8, 1, -65.0, -60.0, 15.0, 10.0, 10.0, 20.0)
    add_syn(vel_ids, tonic, 6.0, 300.0)
    add_syn(tonic, olf_all_ids, 0.10, 300.0)
    add_syn(tonic, motor_ids, 5.0 / 60.0, 300.0)

    arrest = alloc(6, -1, -65.0, -57.0, 20.0, 10.0, 10.0, 30.0)
    add_syn(eye_ids, arrest, 2.5, 300.0)

    ring0 = alloc(4, -1, -65.0, -60.0, 80.0, 10.0, 50.0, 50.0)
    ring1 = alloc(4, -1, -65.0, -60.0, 80.0, 10.0, 50.0, 50.0)
    ring2 = alloc(4, -1, -65.0, -60.0, 80.0, 10.0, 50.0, 50.0)
    add_syn(tonic, ring0, 0.256, 300.0)
    add_syn(tonic, ring1, 0.250, 300.0)
    add_syn(tonic, ring2, 0.250, 300.0)
    add_syn(ring0, ring1, 2.0, 300.0)
    add_syn(ring1, ring2, 2.0, 300.0)
    add_syn(ring2, ring0, 2.0, 300.0)
    add_syn(arrest, ring0 + ring1 + ring2, 3.0, 300.0)

    inv_e = [alloc(4, 1, -65.0, -60.0, 15.0, 10.0, 15.0, 30.0) for k in range(3)]
    inv_q = [alloc(4, -1, -65.0, -60.0, 15.0, 10.0, 15.0, 30.0) for k in range(3)]
    rings = [ring0, ring1, ring2]
    for k in range(3):
        add_syn(tonic, inv_e[k] + inv_q[k], 0.35, 300.0)
        add_syn(rings[k], inv_e[k] + inv_q[k], 2.5, 300.0)

    zp = alloc(4, 1, -55.0, -50.0, 20.0, 15.0, 15.0, 22.0)
    zm = alloc(4, 1, -55.0, -50.0, 20.0, 15.0, 15.0, 22.0)
    xp = alloc(4, 1, -55.0, -50.0, 20.0, 15.0, 15.0, 22.0)
    xm = alloc(4, 1, -55.0, -50.0, 20.0, 15.0, 15.0, 22.0)
    quad_all = zp + zm + xp + xm
    add_syn(tonic, quad_all, 0.10, 300.0)
    add_syn(arrest, quad_all, 2.0, 300.0)

    gq = 0.60
    s32 = 0.8660254
    bal = 5.0 / 3.0
    add_syn(inv_e[1], zp, 0.5 * gq, 300.0)
    add_syn(inv_e[2], zp, 0.5 * gq, 300.0)
    add_syn(inv_q[0], zp, bal * gq, 300.0)

    add_syn(inv_e[0], zm, gq, 300.0)
    add_syn(inv_q[1], zm, bal * 0.5 * gq, 300.0)
    add_syn(inv_q[2], zm, bal * 0.5 * gq, 300.0)

    add_syn(inv_e[1], xp, s32 * gq, 300.0)
    add_syn(inv_q[2], xp, bal * s32 * gq, 300.0)

    add_syn(inv_e[2], xm, s32 * gq, 300.0)
    add_syn(inv_q[1], xm, bal * s32 * gq, 300.0)

    shunt_l = alloc(4, -1, -65.0, -60.0, 20.0, 10.0, 20.0, 20.0)
    shunt_r = alloc(4, -1, -65.0, -60.0, 20.0, 10.0, 20.0, 20.0)
    add_syn(tonic, shunt_l + shunt_r, 0.50, 300.0)

    xl_p = alloc(4, 1, -65.0, -60.0, 15.0, 15.0, 15.0, 12.0)
    xl_m = alloc(4, 1, -65.0, -60.0, 15.0, 15.0, 15.0, 12.0)
    xr_p = alloc(4, 1, -65.0, -60.0, 15.0, 15.0, 15.0, 12.0)
    xr_m = alloc(4, 1, -65.0, -60.0, 15.0, 15.0, 15.0, 12.0)
    add_syn(xp, xl_p + xr_p, 0.85, 300.0)
    add_syn(xm, xl_m + xr_m, 0.85, 300.0)
    add_syn(shunt_l, xl_p + xl_m, 0.35, 300.0)
    add_syn(shunt_r, xr_p + xr_m, 0.35, 300.0)
    add_syn(arrest, xl_p + xl_m + xr_p + xr_m, 3.0, 300.0)

    jac_all = context['foot_jacobian_mm_per_rad']
    dz_stand = [-0.85, -0.75, -0.65, -0.85, -0.75, -0.65]
    dz_lift = 1.35
    dz_press = -0.35
    dx_stride = 0.42
    r_stride_ref = 212.7
    k_spring = 10.0
    tau_per_g = 240.0
    tripod_a = [0, 2, 4]
    left_legs = [0, 1, 2]

    def project_torque(src_ids, leg_idx, tau_vec, r_ref):
        for j in range(7):
            a = 7 * leg_idx + j
            tv = float(tau_vec[j])
            if tv > 1e-4:
                add_syn(src_ids, pos_motor[a], tv / tau_per_g, r_ref)
            elif tv < -1e-4:
                add_syn(src_ids, neg_motor[a], (-tv) / tau_per_g, r_ref)

    for leg in range(6):
        jl = jac_all[leg, :, 7 * leg : 7 * leg + 7]
        jx = jl[0]
        jz = jl[2]
        g00 = float(np.sum(jx * jx))
        g01 = float(np.sum(jx * jz))
        g11 = float(np.sum(jz * jz))
        det = g00 * g11 - g01 * g01
        vx = (g11 * jx - g01 * jz) / det
        vz = (-g01 * jx + g00 * jz) / det

        tau_x = k_spring * dx_stride * vx
        tau_stand = k_spring * dz_stand[leg] * vz
        tau_lift = k_spring * dz_lift * vz
        tau_press = k_spring * dz_press * vz

        project_torque(tonic, leg, tau_stand, 300.0)
        is_a = leg in tripod_a
        is_left = leg in left_legs
        xp_side = xl_p if is_left else xr_p
        xm_side = xl_m if is_left else xr_m

        if is_a:
            project_torque(zp, leg, tau_lift, 300.0)
            project_torque(zm, leg, tau_press, 300.0)
            project_torque(xp_side, leg, tau_x, r_stride_ref)
            project_torque(xm_side, leg, -tau_x, r_stride_ref)
        else:
            project_torque(zm, leg, tau_lift, 300.0)
            project_torque(zp, leg, tau_press, 300.0)
            project_torque(xm_side, leg, tau_x, r_stride_ref)
            project_torque(xp_side, leg, -tau_x, r_stride_ref)

    g_cue0 = [6, 17, 20]
    g_cue1 = [10, 15, 21]
    g_ab_pure = [2, 3, 4, 7, 8, 11, 18, 19]
    cue0_recs = [180 + g for g in g_cue0] + [203 + g for g in g_cue0]
    cue1_recs = [180 + g for g in g_cue1] + [203 + g for g in g_cue1]
    ab_recs = [180 + g for g in g_ab_pure] + [203 + g for g in g_ab_pure]

    inh_cue0 = alloc(4, -1, -60.0, -55.0, 10.0, 10.0, 10.0, 15.0)
    inh_cue1 = alloc(4, -1, -60.0, -55.0, 10.0, 10.0, 10.0, 15.0)
    inh_ab = alloc(4, -1, -60.0, -55.0, 10.0, 10.0, 10.0, 15.0)
    add_syn(cue0_recs, inh_cue0, 0.50, 236.0)
    add_syn(cue1_recs, inh_cue1, 0.50, 236.0)
    add_syn(ab_recs, inh_ab, 0.50, 236.0)

    cue0_det = alloc(4, 1, -65.0, -50.0, 80.0, 20.0, 20.0, 30.0)
    cue1_det = alloc(4, 1, -65.0, -50.0, 80.0, 20.0, 20.0, 30.0)
    add_syn(cue0_recs, cue0_det, 0.60, 236.0)
    add_syn(inh_cue1, cue0_det, 1.50, 225.0)
    add_syn(inh_ab, cue0_det, 1.50, 225.0)

    add_syn(cue1_recs, cue1_det, 0.60, 236.0)
    add_syn(inh_cue0, cue1_det, 1.50, 225.0)
    add_syn(inh_ab, cue1_det, 1.50, 225.0)

    mem0 = alloc(12, 1, -65.0, -58.0, 80.0, 20.0, 20.0, 15.0)
    mem1 = alloc(12, 1, -65.0, -58.0, 80.0, 20.0, 20.0, 15.0)
    mem0_i = alloc(4, -1, -65.0, -58.0, 20.0, 10.0, 10.0, 20.0)
    mem1_i = alloc(4, -1, -65.0, -58.0, 20.0, 10.0, 10.0, 20.0)
    add_rec(mem0, 2.64, 300.0)
    add_rec(mem1, 2.64, 300.0)
    add_syn(cue0_det, mem0, 1.50, 280.0)
    add_syn(cue1_det, mem1, 1.50, 280.0)
    add_syn(mem0, mem0_i, 1.50, 300.0)
    add_syn(mem1, mem1_i, 1.50, 300.0)
    add_syn(mem0_i, mem1, 2.50, 300.0)
    add_syn(mem1_i, mem0, 2.50, 300.0)

    g_a = [1, 4, 5, 8, 11, 18]
    g_b = [0, 2, 3, 7, 9, 19]
    al_recs = [180 + g for g in g_a]
    ar_recs = [203 + g for g in g_a]
    bl_recs = [180 + g for g in g_b]
    br_recs = [203 + g for g in g_b]

    al_e = alloc(4, 1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)
    al_i = alloc(4, -1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)
    ar_e = alloc(4, 1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)
    ar_i = alloc(4, -1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)
    bl_e = alloc(4, 1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)
    bl_i = alloc(4, -1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)
    br_e = alloc(4, 1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)
    br_i = alloc(4, -1, -65.0, -55.0, 80.0, 20.0, 20.0, 10.0)

    add_syn(al_recs, al_e + al_i, 0.48, 100.0)
    add_syn(ar_recs, ar_e + ar_i, 0.48, 100.0)
    add_syn(bl_recs, bl_e + bl_i, 0.48, 100.0)
    add_syn(br_recs, br_e + br_i, 0.48, 100.0)

    gate_no_m0 = alloc(4, -1, -65.0, -60.0, 20.0, 10.0, 20.0, 20.0)
    gate_no_m1 = alloc(4, -1, -65.0, -60.0, 20.0, 10.0, 20.0, 20.0)
    add_syn(tonic, gate_no_m0 + gate_no_m1, 0.50, 300.0)
    add_syn(mem0_i, gate_no_m0, 3.0, 300.0)
    add_syn(mem1_i, gate_no_m1, 3.0, 300.0)

    steer_al = alloc(4, 1, -55.0, -49.3, 80.0, 20.0, 20.0, 60.0)
    steer_ar = alloc(4, 1, -55.0, -49.3, 80.0, 20.0, 20.0, 60.0)
    steer_bl = alloc(4, 1, -55.0, -49.3, 80.0, 20.0, 20.0, 60.0)
    steer_br = alloc(4, 1, -55.0, -49.3, 80.0, 20.0, 20.0, 60.0)

    add_syn(mem0, steer_al + steer_ar, 0.10, 300.0)
    add_syn(gate_no_m0, steer_al + steer_ar, 3.0, 300.0)
    add_syn(mem1, steer_bl + steer_br, 0.10, 300.0)
    add_syn(gate_no_m1, steer_bl + steer_br, 3.0, 300.0)

    us = 1.20
    ua = 0.60
    r_agg = 114.0

    add_syn(al_e, steer_al, us, r_agg)
    add_syn(br_e, steer_al, ua, r_agg)
    add_syn(ar_i, steer_al, bal * us, r_agg)
    add_syn(bl_i, steer_al, bal * ua, r_agg)

    add_syn(ar_e, steer_ar, us, r_agg)
    add_syn(bl_e, steer_ar, ua, r_agg)
    add_syn(al_i, steer_ar, bal * us, r_agg)
    add_syn(br_i, steer_ar, bal * ua, r_agg)

    add_syn(bl_e, steer_bl, us, r_agg)
    add_syn(ar_e, steer_bl, ua, r_agg)
    add_syn(br_i, steer_bl, bal * us, r_agg)
    add_syn(al_i, steer_bl, bal * ua, r_agg)

    add_syn(br_e, steer_br, us, r_agg)
    add_syn(al_e, steer_br, ua, r_agg)
    add_syn(bl_i, steer_br, bal * us, r_agg)
    add_syn(ar_i, steer_br, bal * ua, r_agg)

    turn_l = alloc(4, -1, -65.0, -60.0, 30.0, 15.0, 15.0, 15.0)
    turn_r = alloc(4, -1, -65.0, -60.0, 30.0, 15.0, 15.0, 15.0)
    add_syn(steer_al, turn_l, 0.80, 300.0)
    add_syn(steer_bl, turn_l, 0.80, 300.0)
    add_syn(steer_ar, turn_r, 0.80, 300.0)
    add_syn(steer_br, turn_r, 0.80, 300.0)

    add_syn(turn_l, shunt_r, 1.50, 300.0)
    add_syn(turn_l, xl_p + xl_m, 1.00, 300.0)
    add_syn(turn_r, shunt_l, 1.50, 300.0)
    add_syn(turn_r, xr_p + xr_m, 1.00, 300.0)

    keys = sorted(syn.keys())
    sources = np.array([k[0] for k in keys], dtype=np.int32)
    destinations = np.array([k[1] for k in keys], dtype=np.int32)
    weights = np.clip(np.array([syn[k] for k in keys], dtype=np.float64), 1e-6, 10.0)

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
