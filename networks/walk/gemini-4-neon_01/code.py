def build(context):
    n = int(context['n'])
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)
    rest = np.full(n, -65.0, dtype=np.float64)
    reset = np.full(n, -70.0, dtype=np.float64)
    threshold = np.full(n, -60.0, dtype=np.float64)
    tau_m = np.full(n, 20.0, dtype=np.float64)
    tau_e = np.full(n, 10.0, dtype=np.float64)
    tau_i = np.full(n, 15.0, dtype=np.float64)
    tau_a = np.full(n, 100.0, dtype=np.float64)
    adapt_jump = np.zeros(n, dtype=np.float64)
    refractory = np.full(n, 2.0, dtype=np.float64)
    input_weight = np.zeros(n, dtype=np.float64)
    graded_gain = np.full(n, 10.0, dtype=np.float64)

    edges = {}
    cursor = [402]

    def alloc(count, sign_val, r=-65.0, th=-60.0, rs=-70.0, tm=20.0, te=10.0, ti=15.0, gain=10.0):
        start = cursor[0]
        ids = list(range(start, start + count))
        cursor[0] = start + count
        for idx in ids:
            signs[idx] = sign_val
            rest[idx] = r
            threshold[idx] = th
            reset[idx] = rs
            tau_m[idx] = tm
            tau_e[idx] = te
            tau_i[idx] = ti
            graded_gain[idx] = gain
        return ids

    def connect(srcs, dsts, weight):
        wval = float(weight)
        if wval <= 1e-9:
            return
        for s in srcs:
            for d in dsts:
                if s == d:
                    continue
                key = (int(s), int(d))
                edges[key] = edges.get(key, 0.0) + wval

    def inv3(mat):
        m00, m01, m02 = mat[0, 0], mat[0, 1], mat[0, 2]
        m10, m11, m12 = mat[1, 0], mat[1, 1], mat[1, 2]
        m20, m21, m22 = mat[2, 0], mat[2, 1], mat[2, 2]
        c00 = m11 * m22 - m12 * m21
        c01 = -(m10 * m22 - m12 * m20)
        c02 = m10 * m21 - m11 * m20
        c10 = -(m01 * m22 - m02 * m21)
        c11 = m00 * m22 - m02 * m20
        c12 = -(m00 * m21 - m01 * m20)
        c20 = m01 * m12 - m02 * m11
        c21 = -(m00 * m12 - m02 * m10)
        c22 = m00 * m11 - m01 * m10
        det = m00 * c00 + m01 * c01 + m02 * c02
        return np.array([
            [c00 / det, c10 / det, c20 / det],
            [c01 / det, c11 / det, c21 / det],
            [c02 / det, c12 / det, c22 / det],
        ], dtype=np.float64)

    def damped_pinv(jmat, lam):
        mm = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            for b in range(3):
                acc = 0.0
                for j in range(7):
                    acc += jmat[a, j] * jmat[b, j]
                if a == b:
                    acc += lam
                mm[a, b] = acc
        minv = inv3(mm)
        pinv = np.zeros((7, 3), dtype=np.float64)
        for j in range(7):
            for k in range(3):
                acc = 0.0
                for r in range(3):
                    acc += jmat[r, j] * minv[r, k]
                pinv[j, k] = acc
        return pinv

    def matvec_t(jmat, vec3):
        out = np.zeros(7, dtype=np.float64)
        for j in range(7):
            out[j] = jmat[0, j] * vec3[0] + jmat[1, j] * vec3[1] + jmat[2, j] * vec3[2]
        return out

    def matvec_pinv(pinv, vec3):
        out = np.zeros(7, dtype=np.float64)
        for j in range(7):
            out[j] = pinv[j, 0] * vec3[0] + pinv[j, 1] * vec3[1] + pinv[j, 2] * vec3[2]
        return out

    # 1. Configure sensors (all thresholds >= -60.0 mV)
    vel_sensors = list(range(84, 168))
    for idx in vel_sensors:
        rest[idx] = -65.0
        threshold[idx] = -60.0
        reset[idx] = -70.0
        tau_m[idx] = 20.0
        tau_e[idx] = 10.0
        tau_i[idx] = 10.0
        input_weight[idx] = 1.0
        graded_gain[idx] = 10.0

    odor_sensors = list(range(180, 226))
    for idx in odor_sensors:
        rest[idx] = -65.0
        threshold[idx] = -60.0
        reset[idx] = -70.0
        tau_m[idx] = 80.0
        tau_e[idx] = 20.0
        tau_i[idx] = 10.0
        input_weight[idx] = 2.0
        graded_gain[idx] = 8.0

    eye_sensors = list(range(226, 234))
    for idx in eye_sensors:
        rest[idx] = -65.0
        threshold[idx] = -60.0
        reset[idx] = -70.0
        tau_m[idx] = 15.0
        tau_e[idx] = 10.0
        tau_i[idx] = 10.0
        input_weight[idx] = 1.0
        graded_gain[idx] = 10.0

    motor_pool_cells = context['motor_pool_cells']
    for idx in range(234, 402):
        rest[idx] = -65.0
        threshold[idx] = -60.0
        reset[idx] = -70.0
        tau_m[idx] = 10.0
        tau_e[idx] = 10.0
        tau_i[idx] = 10.0
        graded_gain[idx] = 15.0

    # 2. Fast tonic power supply (self-boots in ~12 ms from velocity sensor baseline)
    tonic_e = alloc(8, 1, r=-65.0, th=-60.0, rs=-70.0, tm=8.0, te=4.0, ti=10.0, gain=10.0)
    tonic_i = alloc(8, -1, r=-65.0, th=-60.0, rs=-70.0, tm=8.0, te=4.0, ti=10.0, gain=10.0)
    connect(vel_sensors, tonic_e, 0.05)
    connect(tonic_e, tonic_i, 4.0 / (8.0 * 300.0 * 0.004))

    # Linearizing tonic bias on olfactory receptors (keeps v > -60 mV, eliminates rectification)
    connect(tonic_e, odor_sensors, 0.15 / (8.0 * 300.0 * 0.020))

    # Equal baseline bias E_bias = 0.15 on all motor pools (zero net torque, zero deadzone)
    all_motors = list(range(234, 402))
    connect(tonic_e, all_motors, 0.15 / (8.0 * 300.0 * 0.010))

    # 3. Provably Oscillatory 4-Stage E-I Ring CPG (unique forward traveling wave m=1, f ~ 2.6 Hz)
    cpg_e = []
    cpg_i = []
    for k in range(4):
        cpg_e.append(alloc(4, 1, r=-60.0, th=-55.0, rs=-65.0, tm=80.0, te=20.0, ti=50.0, gain=16.0))
        cpg_i.append(alloc(4, -1, r=-60.0, th=-55.0, rs=-65.0, tm=80.0, te=20.0, ti=10.0, gain=16.0))
    cpg_glob_i = alloc(4, -1, r=-60.0, th=-55.0, rs=-65.0, tm=8.0, te=3.0, ti=5.0, gain=10.0)

    for k in range(4):
        connect(tonic_e, cpg_e[k], 1.20 / (8.0 * 300.0 * 0.020))
        connect(cpg_e[(k - 1) % 4], cpg_e[k], 0.90 / (4.0 * 300.0 * 0.020))
        connect(cpg_e[k], cpg_i[k], 1.60 / (4.0 * 300.0 * 0.020))
        connect(cpg_i[k], cpg_e[k], 2.20 / (4.0 * 300.0 * 0.050))
        connect(cpg_i[(k + 1) % 4], cpg_e[k], 2.40 / (4.0 * 300.0 * 0.050))
        connect(cpg_e[k], cpg_glob_i, 0.50 / (4.0 * 300.0 * 0.003))
        connect(cpg_glob_i, cpg_e[k], 1.80 / (4.0 * 300.0 * 0.050))

    # Fast phase-gate inhibitors for turning strokes
    swing_a_i = alloc(4, -1, r=-65.0, th=-60.0, rs=-70.0, tm=10.0, te=5.0, ti=10.0, gain=15.0)
    stance_a_i = alloc(4, -1, r=-65.0, th=-60.0, rs=-70.0, tm=10.0, te=5.0, ti=10.0, gain=15.0)
    connect(cpg_e[0] + cpg_e[1], swing_a_i, 2.50 / (4.0 * 300.0 * 0.005))
    connect(cpg_e[2] + cpg_e[3], stance_a_i, 2.50 / (4.0 * 300.0 * 0.005))

    # 4. Cue Detection & Tristable Working Memory (OFF / M0 / M1)
    cue0_gloms = [6, 13, 17, 20]
    cue1_gloms = [10, 15, 21, 22]
    cue0_recs = [180 + g for g in cue0_gloms] + [203 + g for g in cue0_gloms]
    cue1_recs = [180 + g for g in cue1_gloms] + [203 + g for g in cue1_gloms]

    cue0_det = alloc(6, 1, r=-65.0, th=-60.0, rs=-70.0, tm=25.0, te=15.0, ti=15.0, gain=25.0)
    cue1_det = alloc(6, 1, r=-65.0, th=-60.0, rs=-70.0, tm=25.0, te=15.0, ti=15.0, gain=25.0)
    connect(cue0_recs, cue0_det, 1.80 / (1842.4 * 0.015))
    connect(cue1_recs, cue1_det, 1.80 / (1842.4 * 0.015))
    connect(tonic_i, cue0_det, 3.50 / (8.0 * 300.0 * 0.015))
    connect(tonic_i, cue1_det, 3.50 / (8.0 * 300.0 * 0.015))

    # Recurrent tristable memory latches (12 E + 6 I each; OFF=0 Hz, ON=300 Hz)
    m0_e = alloc(12, 1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=20.0, gain=15.0)
    m1_e = alloc(12, 1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=20.0, gain=15.0)
    m0_i = alloc(6, -1, r=-65.0, th=-60.0, rs=-70.0, tm=20.0, te=15.0, ti=10.0, gain=15.0)
    m1_i = alloc(6, -1, r=-65.0, th=-60.0, rs=-70.0, tm=20.0, te=15.0, ti=10.0, gain=15.0)

    connect(tonic_i, m0_e, 0.90 / (8.0 * 300.0 * 0.020))
    connect(tonic_i, m1_e, 0.90 / (8.0 * 300.0 * 0.020))
    connect(m0_e, m0_e, 2.50 / (11.0 * 300.0 * 0.020))
    connect(m1_e, m1_e, 2.50 / (11.0 * 300.0 * 0.020))
    connect(cue0_det, m0_e, 1.20 / (6.0 * 131.0 * 0.020))
    connect(cue1_det, m1_e, 1.20 / (6.0 * 131.0 * 0.020))
    connect(m0_e, m0_i, 2.00 / (12.0 * 300.0 * 0.015))
    connect(m1_e, m1_i, 2.00 / (12.0 * 300.0 * 0.015))
    connect(m0_i, m1_e, 10.0 / (6.0 * 300.0 * 0.020))
    connect(m1_i, m0_e, 10.0 / (6.0 * 300.0 * 0.020))

    # Memory gates (ON at 300 Hz by default; silenced when M0/M1 is ON)
    m0_gate_i = alloc(6, -1, r=-65.0, th=-60.0, rs=-70.0, tm=15.0, te=10.0, ti=15.0, gain=15.0)
    m1_gate_i = alloc(6, -1, r=-65.0, th=-60.0, rs=-70.0, tm=15.0, te=10.0, ti=15.0, gain=15.0)
    connect(tonic_e, m0_gate_i, 1.50 / (8.0 * 300.0 * 0.010))
    connect(tonic_e, m1_gate_i, 1.50 / (8.0 * 300.0 * 0.010))
    connect(m0_i, m0_gate_i, 10.0 / (6.0 * 300.0 * 0.015))
    connect(m1_i, m1_gate_i, 10.0 / (6.0 * 300.0 * 0.015))

    # 5. Smoothed Olfactory Relays, Memory-Gated Dual Steering & Source Arrival
    a_gloms = [4, 8, 11, 18]
    b_gloms = [2, 3, 7, 19]
    al_recs = [180 + g for g in a_gloms]
    ar_recs = [203 + g for g in a_gloms]
    bl_recs = [180 + g for g in b_gloms]
    br_recs = [203 + g for g in b_gloms]

    al_e = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=10.0, gain=8.0)
    ar_e = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=10.0, gain=8.0)
    bl_e = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=10.0, gain=8.0)
    br_e = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=10.0, gain=8.0)

    al_i = alloc(4, -1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=10.0, gain=8.0)
    ar_i = alloc(4, -1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=10.0, gain=8.0)
    bl_i = alloc(4, -1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=10.0, gain=8.0)
    br_i = alloc(4, -1, r=-65.0, th=-60.0, rs=-70.0, tm=60.0, te=20.0, ti=10.0, gain=8.0)

    w_relay = 0.45 / (455.2 * 0.020)
    connect(al_recs, al_e, w_relay)
    connect(al_recs, al_i, w_relay)
    connect(ar_recs, ar_e, w_relay)
    connect(ar_recs, ar_i, w_relay)
    connect(bl_recs, bl_e, w_relay)
    connect(bl_recs, bl_i, w_relay)
    connect(br_recs, br_e, w_relay)
    connect(br_recs, br_i, w_relay)

    # Balanced comparators (rest=-60, th=-55 => exact balance at I = 2.2 * E, ~3-sigma carrier deadzone)
    steer_l_m0 = alloc(6, 1, r=-60.0, th=-55.0, rs=-65.0, tm=25.0, te=15.0, ti=15.0, gain=80.0)
    steer_r_m0 = alloc(6, 1, r=-60.0, th=-55.0, rs=-65.0, tm=25.0, te=15.0, ti=15.0, gain=80.0)
    steer_l_m1 = alloc(6, 1, r=-60.0, th=-55.0, rs=-65.0, tm=25.0, te=15.0, ti=15.0, gain=80.0)
    steer_r_m1 = alloc(6, 1, r=-60.0, th=-55.0, rs=-65.0, tm=25.0, te=15.0, ti=15.0, gain=80.0)

    we_cmp = 1.60 / (4.0 * 121.4 * 0.015)
    wi_cmp = 3.52 / (4.0 * 121.4 * 0.015)
    w_gate = 14.0 / (6.0 * 300.0 * 0.015)

    # M0 (target A): turn L if A_L > A_R or B_R > B_L
    connect(al_e, steer_l_m0, we_cmp)
    connect(br_e, steer_l_m0, we_cmp)
    connect(ar_i, steer_l_m0, wi_cmp)
    connect(bl_i, steer_l_m0, wi_cmp)
    connect(m0_gate_i, steer_l_m0, w_gate)

    connect(ar_e, steer_r_m0, we_cmp)
    connect(bl_e, steer_r_m0, we_cmp)
    connect(al_i, steer_r_m0, wi_cmp)
    connect(br_i, steer_r_m0, wi_cmp)
    connect(m0_gate_i, steer_r_m0, w_gate)

    # M1 (target B): turn L if B_L > B_R or A_R > A_L
    connect(bl_e, steer_l_m1, we_cmp)
    connect(ar_e, steer_l_m1, we_cmp)
    connect(br_i, steer_l_m1, wi_cmp)
    connect(al_i, steer_l_m1, wi_cmp)
    connect(m1_gate_i, steer_l_m1, w_gate)

    connect(br_e, steer_r_m1, we_cmp)
    connect(al_e, steer_r_m1, we_cmp)
    connect(bl_i, steer_r_m1, wi_cmp)
    connect(ar_i, steer_r_m1, wi_cmp)
    connect(m1_gate_i, steer_r_m1, w_gate)

    # Target-source arrival detectors (trigger at hot-spot sum ~1750 Hz right on target source)
    arrive_a = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=40.0, te=20.0, ti=20.0, gain=100.0)
    arrive_b = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=40.0, te=20.0, ti=20.0, gain=100.0)
    connect(al_recs + ar_recs, arrive_a, 1.417 / (1750.0 * 0.020))
    connect(bl_recs + br_recs, arrive_b, 1.417 / (1750.0 * 0.020))
    connect(tonic_i, arrive_a, 4.00 / (8.0 * 300.0 * 0.020))
    connect(tonic_i, arrive_b, 4.00 / (8.0 * 300.0 * 0.020))
    connect(m0_gate_i, arrive_a, 10.0 / (6.0 * 300.0 * 0.020))
    connect(m1_gate_i, arrive_b, 10.0 / (6.0 * 300.0 * 0.020))

    # 6. Looming & Arrival Arrest Module (leaves working memory untouched)
    arrest_i = alloc(8, -1, r=-65.0, th=-60.0, rs=-70.0, tm=15.0, te=10.0, ti=10.0, gain=20.0)
    connect(tonic_i, arrest_i, 0.80 / (8.0 * 300.0 * 0.010))
    connect(eye_sensors, arrest_i, 0.08)
    connect(arrive_a, arrest_i, 0.34)
    connect(arrive_b, arrest_i, 0.34)

    for k in range(4):
        connect(arrest_i, cpg_e[k], 15.0 / (8.0 * 300.0 * 0.050))

    # 7. CPG-Gated Turning Populations (Left/Right x Phase0/Phase1)
    tl_p0 = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=15.0, te=10.0, ti=15.0, gain=12.0)
    tl_p1 = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=15.0, te=10.0, ti=15.0, gain=12.0)
    tr_p0 = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=15.0, te=10.0, ti=15.0, gain=12.0)
    tr_p1 = alloc(4, 1, r=-65.0, th=-60.0, rs=-70.0, tm=15.0, te=10.0, ti=15.0, gain=12.0)

    w_st_to_t = 1.20 / (6.0 * 300.0 * 0.010)
    w_ph_inh = 10.0 / (4.0 * 300.0 * 0.015)
    w_arr_t = 12.0 / (8.0 * 300.0 * 0.015)

    for pop in (tl_p0, tl_p1):
        connect(steer_l_m0, pop, w_st_to_t)
        connect(steer_l_m1, pop, w_st_to_t)
        connect(arrest_i, pop, w_arr_t)
    for pop in (tr_p0, tr_p1):
        connect(steer_r_m0, pop, w_st_to_t)
        connect(steer_r_m1, pop, w_st_to_t)
        connect(arrest_i, pop, w_arr_t)

    connect(swing_a_i, tl_p0, w_ph_inh)
    connect(stance_a_i, tl_p1, w_ph_inh)
    connect(swing_a_i, tr_p0, w_ph_inh)
    connect(stance_a_i, tr_p1, w_ph_inh)

    # 8. Damped-Jacobian Motor Wiring (Posture + 4-Corner Tripod Gait + Yaw Turning)
    jac_all = context['foot_jacobian_mm_per_rad']
    foot_pos = context['neutral_foot_positions_body_mm']
    tripod_a = (0, 2, 4)
    dtau_de = 95.0

    def add_leg_torque(src_cells, leg_idx, tau7, rate_hz=300.0):
        denom = dtau_de * float(len(src_cells)) * rate_hz * 0.010
        for j in range(7):
            tval = float(tau7[j])
            joint_a = 7 * leg_idx + j
            if tval > 1e-6:
                pool = motor_pool_cells[2 * joint_a]
                connect(src_cells, [int(pool[0]), int(pool[1])], tval / denom)
            elif tval < -1e-6:
                pool = motor_pool_cells[2 * joint_a + 1]
                connect(src_cells, [int(pool[0]), int(pool[1])], (-tval) / denom)

    fz_stand = 3.2
    fz_press = 2.6
    z_lift = 0.60
    x_amp = 0.55
    dpsi_max = 0.16
    stage_scale = 0.85

    for leg in range(6):
        jmat = jac_all[leg, :, 7 * leg : 7 * leg + 7]
        pinv = damped_pinv(jmat, 0.40)
        xl = float(foot_pos[leg, 0])
        yl = float(foot_pos[leg, 1])

        tau_stand = matvec_t(jmat, [0.0, 0.0, -fz_stand])
        tau_press = matvec_t(jmat, [0.0, 0.0, -fz_press])
        tau_lift = (-tau_stand / stage_scale) + 10.0 * matvec_pinv(pinv, [0.0, 0.0, z_lift])
        tau_fwd = 10.0 * matvec_pinv(pinv, [x_amp, 0.0, 0.0])
        tau_bwd = 10.0 * matvec_pinv(pinv, [-x_amp, 0.0, 0.0])
        tau_turn_l_st = 10.0 * matvec_pinv(pinv, [yl * dpsi_max, -xl * dpsi_max, 0.0])
        tau_turn_l_sw = -tau_turn_l_st

        s_vecs = [
            stage_scale * (tau_lift + tau_bwd),
            stage_scale * (tau_lift + tau_fwd),
            stage_scale * (tau_press + tau_fwd),
            stage_scale * (tau_press + tau_bwd),
        ]

        # Closed-form per-leg safety cap so every joint stays well within the 1.2 rad limit
        max_free = 0.0
        for sv in s_vecs:
            for j in range(7):
                val = abs(float(tau_stand[j] + sv[j])) + abs(float(tau_turn_l_st[j]))
                if val > max_free:
                    max_free = val
        if max_free > 9.0:
            cap = 9.0 / max_free
            s_vecs = [sv * cap for sv in s_vecs]
            tau_turn_l_st = tau_turn_l_st * cap
            tau_turn_l_sw = -tau_turn_l_st

        add_leg_torque(tonic_e, leg, tau_stand)

        if leg in tripod_a:
            s0, s1, s2, s3 = cpg_e[0], cpg_e[1], cpg_e[2], cpg_e[3]
            add_leg_torque(tl_p0, leg, tau_turn_l_st)
            add_leg_torque(tl_p1, leg, tau_turn_l_sw)
            add_leg_torque(tr_p0, leg, tau_turn_l_sw)
            add_leg_torque(tr_p1, leg, tau_turn_l_st)
        else:
            s0, s1, s2, s3 = cpg_e[2], cpg_e[3], cpg_e[0], cpg_e[1]
            add_leg_torque(tl_p0, leg, tau_turn_l_sw)
            add_leg_torque(tl_p1, leg, tau_turn_l_st)
            add_leg_torque(tr_p0, leg, tau_turn_l_st)
            add_leg_torque(tr_p1, leg, tau_turn_l_sw)

        add_leg_torque(s0, leg, s_vecs[0])
        add_leg_torque(s1, leg, s_vecs[1])
        add_leg_torque(s2, leg, s_vecs[2])
        add_leg_torque(s3, leg, s_vecs[3])

    keys = sorted(edges.keys())
    src_list = []
    dst_list = []
    w_list = []
    for pair in keys:
        wval = float(edges[pair])
        if wval > 1e-7:
            src_list.append(pair[0])
            dst_list.append(pair[1])
            w_list.append(min(wval, 10.0))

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
        'sources': np.array(src_list, dtype=np.int32),
        'destinations': np.array(dst_list, dtype=np.int32),
        'weights': np.array(w_list, dtype=np.float64),
    }