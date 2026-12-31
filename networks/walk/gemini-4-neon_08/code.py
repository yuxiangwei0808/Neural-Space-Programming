def build(context):
    n = int(context['n'])
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)
    params = {
        'rest': np.full(n, -70.0, dtype=np.float64),
        'reset': np.full(n, -70.0, dtype=np.float64),
        'threshold': np.full(n, -55.0, dtype=np.float64),
        'tau_m': np.full(n, 20.0, dtype=np.float64),
        'tau_e': np.full(n, 10.0, dtype=np.float64),
        'tau_i': np.full(n, 20.0, dtype=np.float64),
        'tau_a': np.full(n, 100.0, dtype=np.float64),
        'adapt_jump': np.zeros(n, dtype=np.float64),
        'refractory': np.full(n, 2.0, dtype=np.float64),
        'input_weight': np.zeros(n, dtype=np.float64),
        'graded_gain': np.zeros(n, dtype=np.float64),
    }

    def set_cells(idxs, sign=1, rest=-70.0, reset=-70.0, threshold=-55.0,
                  tau_m=20.0, tau_e=10.0, tau_i=20.0, input_weight=0.0, graded_gain=10.0):
        for idx in idxs:
            signs[idx] = sign
            params['rest'][idx] = rest
            params['reset'][idx] = reset
            params['threshold'][idx] = threshold
            params['tau_m'][idx] = tau_m
            params['tau_e'][idx] = tau_e
            params['tau_i'][idx] = tau_i
            params['input_weight'][idx] = input_weight
            params['graded_gain'][idx] = graded_gain

    edges = {}

    def add_all(srcs, dsts, weight):
        if weight <= 0.0:
            return
        w = float(weight)
        for s in srcs:
            si = int(s)
            for d in dsts:
                di = int(d)
                if si != di:
                    key = (si, di)
                    edges[key] = edges.get(key, 0.0) + w

    cursor = [402]

    def alloc(count, sign=1, rest=-70.0, reset=-70.0, threshold=-55.0,
              tau_m=20.0, tau_e=10.0, tau_i=20.0, graded_gain=10.0):
        start = cursor[0]
        idxs = list(range(start, start + count))
        cursor[0] = start + count
        set_cells(idxs, sign=sign, rest=rest, reset=reset, threshold=threshold,
                  tau_m=tau_m, tau_e=tau_e, tau_i=tau_i, input_weight=0.0,
                  graded_gain=graded_gain)
        return idxs

    angle_sens = list(range(0, 84))
    set_cells(angle_sens, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
              tau_m=10.0, tau_e=15.0, tau_i=10.0, input_weight=1.0, graded_gain=6.0)

    vel_sens = list(range(84, 168))
    set_cells(vel_sens, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
              tau_m=10.0, tau_e=20.0, tau_i=10.0, input_weight=4.0, graded_gain=10.0)

    cue0_gloms = [6, 17, 20]
    cue1_gloms = [10, 15, 21]
    cue0_recs = [180 + g for g in cue0_gloms] + [203 + g for g in cue0_gloms]
    cue1_recs = [180 + g for g in cue1_gloms] + [203 + g for g in cue1_gloms]
    set_cells(cue0_recs + cue1_recs, sign=1, rest=-65.0, reset=-65.0, threshold=-60.0,
              tau_m=60.0, tau_e=20.0, tau_i=20.0, input_weight=2.0, graded_gain=8.0)

    a_gloms = [4, 8, 11, 18]
    b_gloms = [2, 3, 7, 19]
    a_left = [180 + g for g in a_gloms]
    a_right = [203 + g for g in a_gloms]
    b_left = [180 + g for g in b_gloms]
    b_right = [203 + g for g in b_gloms]
    set_cells(a_left + a_right + b_left + b_right, sign=1, rest=-58.0, reset=-58.0, threshold=-55.0,
              tau_m=80.0, tau_e=20.0, tau_i=20.0, input_weight=0.6, graded_gain=15.0)

    eye_sens = list(range(226, 234))
    set_cells(eye_sens, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
              tau_m=10.0, tau_e=15.0, tau_i=10.0, input_weight=4.0, graded_gain=20.0)

    motor_cells = list(range(234, 402))
    set_cells(motor_cells, sign=1, rest=-58.0, reset=-58.0, threshold=-55.0,
              tau_m=10.0, tau_e=10.0, tau_i=10.0, input_weight=0.0, graded_gain=15.0)

    tonic_e = alloc(16, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
                    tau_m=5.0, tau_e=10.0, tau_i=10.0, graded_gain=100.0)
    add_all(vel_sens, tonic_e, 0.02)

    tonic_i = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-60.0,
                    tau_m=5.0, tau_e=10.0, tau_i=10.0, graded_gain=100.0)
    add_all(tonic_e, tonic_i, 0.03)

    add_all(tonic_e, a_left + a_right + b_left + b_right, 0.08 / 96.0)

    ge_mot0 = (58.0 / 52.0) - 1.0
    w_fb = 0.06
    ge_fb0 = 97.5 * 0.01 * w_fb
    ge_tonic_mot = ge_mot0 - ge_fb0
    add_all(tonic_e, motor_cells, ge_tonic_mot / 48.0)

    loom_i = alloc(16, sign=-1, rest=-70.0, reset=-70.0, threshold=-52.0,
                   tau_m=10.0, tau_e=15.0, tau_i=10.0, graded_gain=100.0)
    add_all(eye_sens, loom_i, 0.08)

    cue0_inh = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-60.0,
                     tau_m=10.0, tau_e=10.0, tau_i=10.0, graded_gain=12.0)
    cue1_inh = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-60.0,
                     tau_m=10.0, tau_e=10.0, tau_i=10.0, graded_gain=12.0)
    add_all(cue0_recs, cue0_inh, 0.08)
    add_all(cue1_recs, cue1_inh, 0.08)

    cue0_det = alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-45.0,
                     tau_m=40.0, tau_e=20.0, tau_i=20.0, graded_gain=50.0)
    cue1_det = alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-45.0,
                     tau_m=40.0, tau_e=20.0, tau_i=20.0, graded_gain=50.0)
    add_all(cue0_recs, cue0_det, 0.042)
    add_all(cue1_inh, cue0_det, 0.055)
    add_all(cue1_recs, cue1_det, 0.042)
    add_all(cue0_inh, cue1_det, 0.055)

    mem0 = alloc(16, sign=1, rest=-70.0, reset=-70.0, threshold=-50.0,
                 tau_m=40.0, tau_e=20.0, tau_i=20.0, graded_gain=50.0)
    mem1 = alloc(16, sign=1, rest=-70.0, reset=-70.0, threshold=-50.0,
                 tau_m=40.0, tau_e=20.0, tau_i=20.0, graded_gain=50.0)
    add_all(mem0, mem0, 0.05)
    add_all(mem1, mem1, 0.05)
    add_all(cue0_det, mem0, 0.04)
    add_all(cue1_det, mem1, 0.04)

    mem0_i = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-55.0,
                   tau_m=20.0, tau_e=20.0, tau_i=20.0, graded_gain=50.0)
    mem1_i = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-55.0,
                   tau_m=20.0, tau_e=20.0, tau_i=20.0, graded_gain=50.0)
    add_all(mem0, mem0_i, 0.015)
    add_all(mem1, mem1_i, 0.015)
    add_all(mem0_i, mem1, 0.10)
    add_all(mem1_i, mem0, 0.10)

    not_mem0_i = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-60.0,
                       tau_m=15.0, tau_e=10.0, tau_i=20.0, graded_gain=50.0)
    not_mem1_i = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-60.0,
                       tau_m=15.0, tau_e=10.0, tau_i=20.0, graded_gain=50.0)
    add_all(tonic_e, not_mem0_i, 0.015)
    add_all(tonic_e, not_mem1_i, 0.015)
    add_all(mem0_i, not_mem0_i, 0.12)
    add_all(mem1_i, not_mem1_i, 0.12)

    cpg_e = []
    cpg_i = []
    cpg_d1 = []
    cpg_d2 = []
    for stage in range(4):
        cpg_e.append(alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-58.0,
                           tau_m=10.0, tau_e=10.0, tau_i=10.0, graded_gain=50.0))
        cpg_i.append(alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-58.0,
                           tau_m=5.0, tau_e=5.0, tau_i=5.0, graded_gain=60.0))
        if stage == 0 or stage == 2:
            cpg_d1.append(alloc(6, sign=1, rest=-70.0, reset=-70.0, threshold=-48.0,
                                tau_m=45.0, tau_e=20.0, tau_i=10.0, graded_gain=60.0))
            cpg_d2.append(alloc(6, sign=1, rest=-70.0, reset=-70.0, threshold=-48.0,
                                tau_m=45.0, tau_e=20.0, tau_i=10.0, graded_gain=60.0))
        else:
            cpg_d1.append(alloc(6, sign=1, rest=-70.0, reset=-70.0, threshold=-54.0,
                                tau_m=18.0, tau_e=10.0, tau_i=10.0, graded_gain=60.0))
            cpg_d2.append(alloc(6, sign=1, rest=-70.0, reset=-70.0, threshold=-54.0,
                                tau_m=18.0, tau_e=10.0, tau_i=10.0, graded_gain=60.0))

    for k in range(4):
        ge_t = 0.48 if k == 1 else 0.26
        add_all(tonic_e, cpg_e[k], ge_t / 48.0)
        add_all(cpg_e[k], cpg_e[k], 0.40 / 21.0)
        add_all(cpg_e[k], cpg_i[k], 1.50 / 12.0)
        add_all(cpg_i[k], cpg_e[(k - 1) % 4], 4.00 / 24.0)
        add_all(cpg_i[k], cpg_e[(k + 2) % 4], 4.00 / 24.0)
        add_all(cpg_i[k], cpg_e[(k + 1) % 4], 2.00 / 24.0)
        if k == 0 or k == 2:
            add_all(cpg_e[k], cpg_d1[k], 0.85 / 48.0)
            add_all(cpg_d1[k], cpg_d2[k], 0.85 / 36.0)
        else:
            add_all(cpg_e[k], cpg_d1[k], 1.00 / 24.0)
            add_all(cpg_d1[k], cpg_d2[k], 1.00 / 18.0)
        add_all(cpg_d2[k], cpg_e[(k + 1) % 4], 2.40 / 18.0)
        add_all(cpg_i[(k + 1) % 4], cpg_d1[k], 6.0 / 24.0)
        add_all(cpg_i[(k + 1) % 4], cpg_d2[k], 6.0 / 24.0)
        add_all(cpg_i[(k + 2) % 4], cpg_d1[k], 6.0 / 24.0)
        add_all(cpg_i[(k + 2) % 4], cpg_d2[k], 6.0 / 24.0)
        add_all(loom_i, cpg_e[k], 8.0 / 48.0)
        add_all(loom_i, cpg_d1[k], 8.0 / 48.0)
        add_all(loom_i, cpg_d2[k], 8.0 / 48.0)

    sup_a = alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
                  tau_m=8.0, tau_e=8.0, tau_i=5.0, graded_gain=15.0)
    sup_b = alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
                  tau_m=8.0, tau_e=8.0, tau_i=5.0, graded_gain=15.0)
    w_tonic_sup = 0.34615 / 38.4
    w_boost_sup = 0.18894 / 19.2
    w_inh_sup = 2.50 / 12.0
    add_all(tonic_e, sup_a, w_tonic_sup)
    add_all(tonic_e, sup_b, w_tonic_sup)
    add_all(cpg_e[2], sup_a, w_boost_sup)
    add_all(cpg_i[0], sup_a, w_inh_sup)
    add_all(cpg_e[0], sup_b, w_boost_sup)
    add_all(cpg_i[2], sup_b, w_inh_sup)

    al_e = alloc(8, sign=1, rest=-58.0, reset=-58.0, threshold=-55.0,
                 tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    ar_e = alloc(8, sign=1, rest=-58.0, reset=-58.0, threshold=-55.0,
                 tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    bl_e = alloc(8, sign=1, rest=-58.0, reset=-58.0, threshold=-55.0,
                 tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    br_e = alloc(8, sign=1, rest=-58.0, reset=-58.0, threshold=-55.0,
                 tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    al_i = alloc(8, sign=-1, rest=-58.0, reset=-58.0, threshold=-55.0,
                 tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    ar_i = alloc(8, sign=-1, rest=-58.0, reset=-58.0, threshold=-55.0,
                 tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    bl_i = alloc(8, sign=-1, rest=-58.0, reset=-58.0, threshold=-55.0,
                 tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    br_i = alloc(8, sign=-1, rest=-58.0, reset=-58.0, threshold=-55.0,
                 tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)

    add_all(a_left, al_e, 0.015)
    add_all(a_left, al_i, 0.015)
    add_all(a_right, ar_e, 0.015)
    add_all(a_right, ar_i, 0.015)
    add_all(b_left, bl_e, 0.015)
    add_all(b_left, bl_i, 0.015)
    add_all(b_right, br_e, 0.015)
    add_all(b_right, br_i, 0.015)

    gate_al = alloc(8, sign=1, rest=-55.0, reset=-55.0, threshold=-49.0,
                    tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=40.0)
    gate_ar = alloc(8, sign=1, rest=-55.0, reset=-55.0, threshold=-49.0,
                    tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=40.0)
    gate_bl = alloc(8, sign=1, rest=-55.0, reset=-55.0, threshold=-49.0,
                    tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=40.0)
    gate_br = alloc(8, sign=1, rest=-55.0, reset=-55.0, threshold=-49.0,
                    tau_m=80.0, tau_e=20.0, tau_i=20.0, graded_gain=40.0)

    w_gate_mem = 0.10 / 96.0
    w_gate_e = 0.12
    w_gate_i = w_gate_e * (50.0 / 30.0)
    add_all(mem0, gate_al, w_gate_mem)
    add_all(mem0, gate_ar, w_gate_mem)
    add_all(not_mem0_i, gate_al, 0.40)
    add_all(not_mem0_i, gate_ar, 0.40)
    add_all(al_e, gate_al, w_gate_e)
    add_all(ar_i, gate_al, w_gate_i)
    add_all(ar_e, gate_ar, w_gate_e)
    add_all(al_i, gate_ar, w_gate_i)

    add_all(mem1, gate_bl, w_gate_mem)
    add_all(mem1, gate_br, w_gate_mem)
    add_all(not_mem1_i, gate_bl, 0.40)
    add_all(not_mem1_i, gate_br, 0.40)
    add_all(bl_e, gate_bl, w_gate_e)
    add_all(br_i, gate_bl, w_gate_i)
    add_all(br_e, gate_br, w_gate_e)
    add_all(bl_i, gate_br, w_gate_i)

    steer_l_i = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-60.0,
                      tau_m=40.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    steer_r_i = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-60.0,
                      tau_m=40.0, tau_e=20.0, tau_i=20.0, graded_gain=15.0)
    add_all(gate_al, steer_l_i, 0.025)
    add_all(gate_bl, steer_l_i, 0.025)
    add_all(gate_ar, steer_r_i, 0.025)
    add_all(gate_br, steer_r_i, 0.025)

    arr_a = alloc(8, sign=1, rest=-55.0, reset=-55.0, threshold=-48.0,
                  tau_m=60.0, tau_e=20.0, tau_i=20.0, graded_gain=60.0)
    arr_b = alloc(8, sign=1, rest=-55.0, reset=-55.0, threshold=-48.0,
                  tau_m=60.0, tau_e=20.0, tau_i=20.0, graded_gain=60.0)
    add_all(a_left + a_right, arr_a, 0.07664)
    add_all(tonic_i, arr_a, 3.0 / 48.0)
    add_all(not_mem0_i, arr_a, 8.0 / 48.0)
    add_all(b_left + b_right, arr_b, 0.07664)
    add_all(tonic_i, arr_b, 3.0 / 48.0)
    add_all(not_mem1_i, arr_b, 8.0 / 48.0)

    arrival_i = alloc(8, sign=-1, rest=-70.0, reset=-70.0, threshold=-58.0,
                      tau_m=20.0, tau_e=20.0, tau_i=20.0, graded_gain=50.0)
    add_all(arr_a, arrival_i, 0.06)
    add_all(arr_b, arrival_i, 0.06)
    for k in range(4):
        add_all(arrival_i, cpg_e[k], 8.0 / 24.0)
        add_all(arrival_i, cpg_d1[k], 8.0 / 24.0)
        add_all(arrival_i, cpg_d2[k], 8.0 / 24.0)

    stride_l_0 = alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
                       tau_m=10.0, tau_e=10.0, tau_i=15.0, graded_gain=15.0)
    stride_l_2 = alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
                       tau_m=10.0, tau_e=10.0, tau_i=15.0, graded_gain=15.0)
    stride_r_0 = alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
                       tau_m=10.0, tau_e=10.0, tau_i=15.0, graded_gain=15.0)
    stride_r_2 = alloc(8, sign=1, rest=-70.0, reset=-70.0, threshold=-60.0,
                       tau_m=10.0, tau_e=10.0, tau_i=15.0, graded_gain=15.0)
    w_cpg_stride = 0.5441 / 24.0
    add_all(cpg_e[0], stride_l_0, w_cpg_stride)
    add_all(cpg_e[2], stride_l_2, w_cpg_stride)
    add_all(cpg_e[0], stride_r_0, w_cpg_stride)
    add_all(cpg_e[2], stride_r_2, w_cpg_stride)
    w_steer_stride = 0.80 / 36.0
    add_all(steer_l_i, stride_l_0, w_steer_stride)
    add_all(steer_l_i, stride_l_2, w_steer_stride)
    add_all(steer_r_i, stride_r_0, w_steer_stride)
    add_all(steer_r_i, stride_r_2, w_steer_stride)
    for st_pop in [stride_l_0, stride_l_2, stride_r_0, stride_r_2]:
        add_all(loom_i, st_pop, 4.0 / 72.0)
        add_all(arrival_i, st_pop, 4.0 / 36.0)

    pos_cells = {}
    neg_cells = {}
    mp_cells = context['motor_pool_cells']
    mp_act = context['motor_pool_actuator']
    mp_sgn = context['motor_pool_sign']
    for p in range(len(mp_act)):
        act = int(mp_act[p])
        pair = [int(mp_cells[p, 0]), int(mp_cells[p, 1])]
        if mp_sgn[p] > 0:
            pos_cells[act] = pair
        else:
            neg_cells[act] = pair

    for act in range(42):
        add_all([2 * act], neg_cells[act], w_fb)
        add_all([2 * act + 1], pos_cells[act], w_fb)

    def apply_torque_vec(driver_cells, driver_peak_hz, leg_idx, tau_7):
        denom_rate = float(len(driver_cells)) * float(driver_peak_hz) * 0.01
        for j in range(7):
            val = float(tau_7[j])
            mag = abs(val)
            if mag > 1e-6:
                r_des = min(mag / 0.15, 250.0)
                v_des = min(-52.0 + r_des / 15.0, -5.0)
                ge_extra = (-58.0 / v_des) - (1.0 + ge_mot0)
                w = ge_extra / denom_rate
                act = leg_idx * 7 + j
                if val > 0.0:
                    add_all(driver_cells, pos_cells[act], w)
                else:
                    add_all(driver_cells, neg_cells[act], w)

    jac = context['foot_jacobian_mm_per_rad']
    k_total = 28.6
    f_stance_by_pos = [3.7, 4.1, 3.4]
    f_lift_by_pos = [2.5, 2.8, 3.2]
    s_fwd_by_pos = [0.38, 0.38, 0.38]
    s_bwd_by_pos = [0.38, 0.38, 0.38]

    for leg_idx in range(6):
        j_block = jac[leg_idx, :, leg_idx * 7:leg_idx * 7 + 7]
        jx = [float(j_block[0, j]) for j in range(7)]
        jz = [float(j_block[2, j]) for j in range(7)]

        m_xx = sum(jx[j] * jx[j] for j in range(7))
        m_zz = sum(jz[j] * jz[j] for j in range(7))
        m_xz = sum(jx[j] * jz[j] for j in range(7))
        det_xz = m_xx * m_zz - m_xz * m_xz
        ux = [(m_zz * jx[j] - m_xz * jz[j]) / det_xz for j in range(7)]

        pos_i = leg_idx % 3
        f_st = f_stance_by_pos[pos_i]
        f_lf = f_lift_by_pos[pos_i]
        s_fw = s_fwd_by_pos[pos_i]
        s_bw = s_bwd_by_pos[pos_i]

        tau_stance = [-f_st * jz[j] for j in range(7)]
        tau_lift = [f_lf * jz[j] for j in range(7)]
        tau_fwd = [k_total * s_fw * ux[j] for j in range(7)]
        tau_bwd = [-k_total * s_bw * ux[j] for j in range(7)]

        is_tripod_a = (leg_idx == 0) or (leg_idx == 2) or (leg_idx == 4)
        is_left = leg_idx < 3
        s0 = stride_l_0 if is_left else stride_r_0
        s2 = stride_l_2 if is_left else stride_r_2

        if is_tripod_a:
            apply_torque_vec(sup_a, 216.0, leg_idx, tau_stance)
            apply_torque_vec(cpg_e[0], 300.0, leg_idx, tau_lift)
            apply_torque_vec(s0, 220.0, leg_idx, tau_fwd)
            apply_torque_vec(s2, 220.0, leg_idx, tau_bwd)
        else:
            apply_torque_vec(sup_b, 216.0, leg_idx, tau_stance)
            apply_torque_vec(cpg_e[2], 300.0, leg_idx, tau_lift)
            apply_torque_vec(s0, 220.0, leg_idx, tau_bwd)
            apply_torque_vec(s2, 220.0, leg_idx, tau_fwd)

    sources = []
    destinations = []
    weights = []
    for key, w in sorted(edges.items()):
        if w > 0.0:
            sources.append(key[0])
            destinations.append(key[1])
            weights.append(min(max(w, 1e-6), 10.0))

    return {
        'kind': kind,
        'signs': signs,
        'parameters': params,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64),
    }
