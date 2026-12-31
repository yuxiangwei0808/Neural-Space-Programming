def build(context):
    n = int(context['n'])
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)
    params = {
        'rest': np.full(n, -65.0, dtype=np.float64),
        'reset': np.full(n, -70.0, dtype=np.float64),
        'threshold': np.full(n, -60.0, dtype=np.float64),
        'tau_m': np.full(n, 20.0, dtype=np.float64),
        'tau_e': np.full(n, 15.0, dtype=np.float64),
        'tau_i': np.full(n, 20.0, dtype=np.float64),
        'tau_a': np.full(n, 100.0, dtype=np.float64),
        'adapt_jump': np.zeros(n, dtype=np.float64),
        'refractory': np.full(n, 2.0, dtype=np.float64),
        'input_weight': np.zeros(n, dtype=np.float64),
        'graded_gain': np.full(n, 15.0, dtype=np.float64),
    }

    syn_map = {}

    def set_cells(ids, sign, rest, threshold, tau_m, tau_e, tau_i, gain, input_w=0.0):
        for idx in ids:
            signs[idx] = sign
            params['rest'][idx] = rest
            params['threshold'][idx] = threshold
            params['reset'][idx] = max(-75.0, min(threshold - 5.0, rest - 5.0))
            params['tau_m'][idx] = tau_m
            params['tau_e'][idx] = tau_e
            params['tau_i'][idx] = tau_i
            params['graded_gain'][idx] = gain
            params['input_weight'][idx] = input_w

    inter_cursor = [int(context['idx_interneurons'][0])]

    def alloc(count, sign, rest, threshold, tau_m, tau_e, tau_i, gain):
        start = inter_cursor[0]
        ids = list(range(start, start + count))
        inter_cursor[0] = start + count
        set_cells(ids, sign, rest, threshold, tau_m, tau_e, tau_i, gain, 0.0)
        return ids

    def add_syn(src, dst, weight):
        if src == dst or weight <= 0.0:
            return
        key = (int(src), int(dst))
        syn_map[key] = syn_map.get(key, 0.0) + float(weight)

    def connect_g(src_ids, dst_ids, total_g, ref_hz=300.0):
        if total_g <= 0.0 or len(src_ids) == 0 or len(dst_ids) == 0:
            return
        src_sign = int(signs[src_ids[0]])
        tau_key = 'tau_e' if src_sign > 0 else 'tau_i'
        for d in dst_ids:
            n_in = len(src_ids) - (1 if d in src_ids else 0)
            if n_in <= 0:
                continue
            tau_s = float(params[tau_key][d])
            w = total_g / (n_in * (ref_hz / 1000.0) * tau_s)
            for s in src_ids:
                if s != d:
                    add_syn(s, d, w)

    # 1. Sensory cells
    # Smooth low-noise joint angle relays (0-83)
    angle_ids = list(range(0, 84))
    set_cells(angle_ids, 1, -65.0, -60.0, 16.0, 20.0, 10.0, 5.0, 1.25)

    # Symmetric joint velocity encoders (84-167) for rapid, phase-averaged tonic drive
    vel_tonic_ids = list(range(84, 168))
    set_cells(vel_tonic_ids, 1, -65.0, -60.0, 8.0, 20.0, 10.0, 100.0, 3.0)

    # Eye looming sensors (left 226-229, right 230-233)
    eye_ids = list(range(226, 234))
    set_cells(eye_ids, 1, -65.0, -58.0, 10.0, 15.0, 10.0, 100.0, 2.0)

    # Exclusive antenna glomeruli
    glom_a = [4, 8, 11, 18]
    glom_b = [2, 3, 7, 19]
    glom_c0 = [6, 17, 20]
    glom_c1 = [10, 15, 21]

    la_rec = [180 + g for g in glom_a]
    ra_rec = [203 + g for g in glom_a]
    lb_rec = [180 + g for g in glom_b]
    rb_rec = [203 + g for g in glom_b]
    c0_rec = [180 + g for g in glom_c0] + [203 + g for g in glom_c0]
    c1_rec = [180 + g for g in glom_c1] + [203 + g for g in glom_c1]

    # Smooth linear odour receptors: active at carrier (~62 Hz), unsaturated at hotspot (~199 Hz)
    set_cells(la_rec + ra_rec + lb_rec + rb_rec, 1, -65.0, -60.0, 80.0, 20.0, 10.0, 7.0, 2.0)
    set_cells(c0_rec + c1_rec, 1, -65.0, -60.0, 80.0, 20.0, 10.0, 10.0, 1.0)

    # 2. Motor pools (84 pools x 2 cells = 168 cells: 234..401)
    motor_pools = context['motor_pool_cells']
    all_motor_ids = list(range(234, 402))
    set_cells(all_motor_ids, 1, -65.0, -60.0, 12.0, 12.0, 10.0, 6.5, 0.0)

    # 3. Fast tonic reference populations (saturated at 300 Hz within ~15 ms)
    tonic_ref = alloc(16, 1, -65.0, -60.0, 5.0, 10.0, 10.0, 100.0)
    tonic_inh = alloc(16, -1, -65.0, -60.0, 5.0, 10.0, 10.0, 100.0)
    connect_g(vel_tonic_ids, tonic_ref, 6.0)
    connect_g(tonic_ref, tonic_inh, 6.0)

    # Stiff, low-noise monosynaptic stretch reflex (K_fb~18 -> K_tot~28 nN*m/rad)
    for j_idx in range(42):
        pos_pool = [int(motor_pools[2 * j_idx, 0]), int(motor_pools[2 * j_idx, 1])]
        neg_pool = [int(motor_pools[2 * j_idx + 1, 0]), int(motor_pools[2 * j_idx + 1, 1])]
        connect_g([2 * j_idx], neg_pool, 0.55)
        connect_g([2 * j_idx + 1], pos_pool, 0.55)

    # 4. Looming arrest & hotspot parking -> master WALK_GO gate
    loom_stop = alloc(8, -1, -65.0, -56.0, 10.0, 10.0, 10.0, 100.0)
    connect_g(eye_ids, loom_stop, 6.0)

    park_a = alloc(6, -1, -60.0, -55.0, 80.0, 20.0, 20.0, 100.0)
    park_b = alloc(6, -1, -60.0, -55.0, 80.0, 20.0, 20.0, 100.0)

    walk_go = alloc(12, 1, -65.0, -60.0, 12.0, 10.0, 12.0, 100.0)
    connect_g(tonic_ref, walk_go, 0.80)
    connect_g(loom_stop, walk_go, 6.00)
    connect_g(park_a, walk_go, 6.00)
    connect_g(park_b, walk_go, 6.00)

    # 5. Balanced 4-stage E-I ring oscillator (~2.8 Hz, minimal symmetry-breaking bias)
    cpg_e = []
    cpg_i = []
    for k in range(4):
        epop = alloc(10, 1, -65.0, -58.0, 56.0, 15.0, 36.0, 40.0)
        ipop = alloc(6, -1, -60.0, -57.0, 5.0, 5.0, 10.0, 25.0)
        cpg_e.append(epop)
        cpg_i.append(ipop)
        drive_g = 0.4615 if k == 0 else 0.460
        connect_g(walk_go, epop, drive_g)
        connect_g(loom_stop, epop, 3.00)
        connect_g(park_a, epop, 3.00)
        connect_g(park_b, epop, 3.00)
        connect_g(epop, ipop, 0.60)

    for k in range(4):
        connect_g(cpg_e[(k - 1) % 4], cpg_e[k], 0.40)
        connect_g(cpg_i[(k + 1) % 4], cpg_e[k], 2.20)
        connect_g(cpg_i[(k + 2) % 4], cpg_e[k], 3.00)

    # Quadrature 75%-stance double-support gait:
    # P0: 6-leg support; P1: T1 stance/push, T2 swing/reach
    # P2: 6-leg support; P3: T2 stance/push, T1 swing/reach
    t1_stance = alloc(10, 1, -65.0, -60.0, 6.0, 8.0, 8.0, 30.0)
    t2_stance = alloc(10, 1, -65.0, -60.0, 6.0, 8.0, 8.0, 30.0)
    t2_swing = alloc(10, 1, -65.0, -57.5, 9.0, 8.0, 8.0, 26.0)
    t1_swing = alloc(10, 1, -65.0, -57.5, 9.0, 8.0, 8.0, 26.0)

    for pop in (t1_stance, t2_swing):
        connect_g(cpg_e[1], pop, 0.95)
        connect_g(cpg_i[0], pop, 2.50)
        connect_g(cpg_i[2], pop, 3.00)
        connect_g(cpg_i[3], pop, 3.00)
        connect_g(loom_stop, pop, 4.00)
        connect_g(park_a, pop, 4.00)
        connect_g(park_b, pop, 4.00)

    for pop in (t2_stance, t1_swing):
        connect_g(cpg_e[3], pop, 0.95)
        connect_g(cpg_i[2], pop, 2.50)
        connect_g(cpg_i[0], pop, 3.00)
        connect_g(cpg_i[1], pop, 3.00)
        connect_g(loom_stop, pop, 4.00)
        connect_g(park_a, pop, 4.00)
        connect_g(park_b, pop, 4.00)

    # 50%-duty quadrature horizontal stroke holds reach through touchdown
    stroke_p12 = alloc(10, 1, -65.0, -56.5, 14.0, 10.0, 10.0, 24.0)
    stroke_p30 = alloc(10, 1, -65.0, -56.5, 14.0, 10.0, 10.0, 24.0)

    connect_g(cpg_e[1], stroke_p12, 0.85)
    connect_g(cpg_e[2], stroke_p12, 0.85)
    connect_g(cpg_i[3], stroke_p12, 2.50)
    connect_g(cpg_i[0], stroke_p12, 2.50)
    connect_g(loom_stop, stroke_p12, 4.00)
    connect_g(park_a, stroke_p12, 4.00)
    connect_g(park_b, stroke_p12, 4.00)

    connect_g(cpg_e[3], stroke_p30, 0.85)
    connect_g(cpg_e[0], stroke_p30, 0.85)
    connect_g(cpg_i[1], stroke_p30, 2.50)
    connect_g(cpg_i[2], stroke_p30, 2.50)
    connect_g(loom_stop, stroke_p30, 4.00)
    connect_g(park_a, stroke_p30, 4.00)
    connect_g(park_b, stroke_p30, 4.00)

    # 6. Cue detectors & 3-state recurrent working memory (OFF / MEM_A / MEM_B), immune to looming
    cue0_det = alloc(8, 1, -65.0, -55.0, 50.0, 20.0, 20.0, 50.0)
    cue1_det = alloc(8, 1, -65.0, -55.0, 50.0, 20.0, 20.0, 50.0)
    connect_g(tonic_inh, cue0_det, 1.00)
    connect_g(tonic_inh, cue1_det, 1.00)
    connect_g(c0_rec, cue0_det, 2.00)
    connect_g(c1_rec, cue1_det, 2.00)

    mem_a = alloc(16, 1, -65.0, -55.0, 80.0, 20.0, 50.0, 60.0)
    mem_b = alloc(16, 1, -65.0, -55.0, 80.0, 20.0, 50.0, 60.0)
    mem_a_inh = alloc(8, -1, -65.0, -55.0, 20.0, 15.0, 20.0, 60.0)
    mem_b_inh = alloc(8, -1, -65.0, -55.0, 20.0, 15.0, 20.0, 60.0)

    connect_g(tonic_inh, mem_a, 0.60)
    connect_g(tonic_inh, mem_b, 0.60)
    connect_g(mem_a, mem_a, 1.60)
    connect_g(mem_b, mem_b, 1.60)
    connect_g(cue0_det, mem_a, 1.60)
    connect_g(cue1_det, mem_b, 1.60)
    connect_g(mem_a, mem_a_inh, 1.20)
    connect_g(mem_b, mem_b_inh, 1.20)
    connect_g(mem_a_inh, mem_b, 2.50)
    connect_g(mem_b_inh, mem_a, 2.50)

    # 7. Second-stage smoothed bilateral odour relays (4-pole low-pass suppresses phase-lock ripple)
    la_e = alloc(6, 1, -65.0, -60.0, 35.0, 20.0, 10.0, 10.0)
    la_i = alloc(6, -1, -65.0, -60.0, 35.0, 20.0, 10.0, 10.0)
    ra_e = alloc(6, 1, -65.0, -60.0, 35.0, 20.0, 10.0, 10.0)
    ra_i = alloc(6, -1, -65.0, -60.0, 35.0, 20.0, 10.0, 10.0)
    lb_e = alloc(6, 1, -65.0, -60.0, 35.0, 20.0, 10.0, 10.0)
    lb_i = alloc(6, -1, -65.0, -60.0, 35.0, 20.0, 10.0, 10.0)
    rb_e = alloc(6, 1, -65.0, -60.0, 35.0, 20.0, 10.0, 10.0)
    rb_i = alloc(6, -1, -65.0, -60.0, 35.0, 20.0, 10.0, 10.0)

    for rec, ep, ip in [(la_rec, la_e, la_i), (ra_rec, ra_e, ra_i), (lb_rec, lb_e, lb_i), (rb_rec, rb_e, rb_i)]:
        connect_g(rec, ep, 1.20)
        connect_g(rec, ip, 1.20)

    # Hotspot parking: triggers only inside remembered target hotspot (receptor rate > ~182 Hz)
    connect_g(tonic_inh, park_a, 4.00)
    connect_g(tonic_inh, park_b, 4.00)
    connect_g(mem_a, park_a, 0.785)
    connect_g(mem_b, park_b, 0.785)
    connect_g(la_rec + ra_rec, park_a, 1.85)
    connect_g(lb_rec + rb_rec, park_b, 1.85)

    # 8. Strictly memory-gated proportional bilateral tropotaxis comparators
    # Clean deadzone at pure carrier (-55.75 mV vs -55.0 mV) + smooth proportional gain
    turn_l_a = alloc(8, -1, -60.0, -55.0, 30.0, 20.0, 20.0, 90.0)
    turn_r_a = alloc(8, -1, -60.0, -55.0, 30.0, 20.0, 20.0, 90.0)
    turn_l_b = alloc(8, -1, -60.0, -55.0, 30.0, 20.0, 20.0, 90.0)
    turn_r_b = alloc(8, -1, -60.0, -55.0, 30.0, 20.0, 20.0, 90.0)

    g_diff_e = 10.00
    g_diff_i = 2.20 * g_diff_e
    g_rep_e = 2.00
    g_rep_i = 2.20 * g_rep_e

    for tpop, mpop, pe, ni, re, ri in [
        (turn_l_a, mem_a, la_e, ra_i, rb_e, lb_i),
        (turn_r_a, mem_a, ra_e, la_i, lb_e, rb_i),
        (turn_l_b, mem_b, lb_e, rb_i, ra_e, la_i),
        (turn_r_b, mem_b, rb_e, lb_i, la_e, ra_i),
    ]:
        connect_g(tonic_inh, tpop, 4.00)
        connect_g(mpop, tpop, 1.68)
        connect_g(pe, tpop, g_diff_e)
        connect_g(ni, tpop, g_diff_i)
        connect_g(re, tpop, g_rep_e)
        connect_g(ri, tpop, g_rep_i)

    # Proportional disinhibitory steering gates (0 Hz at carrier, smooth 0-292 Hz proportional turn)
    turn_l_inv = alloc(8, -1, -65.0, -60.0, 15.0, 10.0, 15.0, 18.0)
    turn_r_inv = alloc(8, -1, -65.0, -60.0, 15.0, 10.0, 15.0, 18.0)
    connect_g(tonic_ref, turn_l_inv, 0.45)
    connect_g(tonic_ref, turn_r_inv, 0.45)
    connect_g(turn_l_a, turn_l_inv, 1.45)
    connect_g(turn_l_b, turn_l_inv, 1.45)
    connect_g(turn_r_a, turn_r_inv, 1.45)
    connect_g(turn_r_b, turn_r_inv, 1.45)

    tl_p12 = alloc(8, 1, -65.0, -56.0, 14.0, 10.0, 10.0, 14.0)
    tl_p30 = alloc(8, 1, -65.0, -56.0, 14.0, 10.0, 10.0, 14.0)
    tr_p12 = alloc(8, 1, -65.0, -56.0, 14.0, 10.0, 10.0, 14.0)
    tr_p30 = alloc(8, 1, -65.0, -56.0, 14.0, 10.0, 10.0, 14.0)

    connect_g(stroke_p12, tl_p12, 0.85)
    connect_g(stroke_p30, tl_p30, 0.85)
    connect_g(turn_l_inv, tl_p12, 2.20)
    connect_g(turn_l_inv, tl_p30, 2.20)

    connect_g(stroke_p12, tr_p12, 0.85)
    connect_g(stroke_p30, tr_p30, 0.85)
    connect_g(turn_r_inv, tr_p12, 2.20)
    connect_g(turn_r_inv, tr_p30, 2.20)

    # 9. Exact 3x3 damped pseudoinverse kinematics + level high-margin posture & yaw-balanced gait
    jac = context['foot_jacobian_mm_per_rad']
    foot_pos = context['neutral_foot_positions_body_mm']
    k_torque = 35.0
    k_tot = 28.0
    lam3 = 0.25

    def wire_joint_torques(src_pop, leg_idx, tau_vec):
        j0 = 7 * leg_idx
        for loc in range(7):
            tau = float(tau_vec[loc])
            if abs(tau) < 1e-4:
                continue
            j_idx = j0 + loc
            pool_idx = 2 * j_idx if tau > 0.0 else 2 * j_idx + 1
            dst_cells = [int(motor_pools[pool_idx, 0]), int(motor_pools[pool_idx, 1])]
            connect_g(src_pop, dst_cells, abs(tau) / k_torque)

    leg_kin = []
    for leg_idx in range(6):
        j0 = 7 * leg_idx
        jl = jac[leg_idx, :, j0:j0 + 7]
        jx = jl[0]
        jy = jl[1]
        jz = jl[2]

        g00 = float(np.sum(jx * jx)) + lam3
        g01 = float(np.sum(jx * jy))
        g02 = float(np.sum(jx * jz))
        g11 = float(np.sum(jy * jy)) + lam3
        g12 = float(np.sum(jy * jz))
        g22 = float(np.sum(jz * jz)) + lam3

        c00 = g11 * g22 - g12 * g12
        c01 = g12 * g02 - g01 * g22
        c02 = g01 * g12 - g11 * g02
        c11 = g00 * g22 - g02 * g02
        c12 = g01 * g02 - g00 * g12
        c22 = g00 * g11 - g01 * g01
        det3 = g00 * c00 + g01 * c01 + g02 * c02

        inv00 = c00 / det3
        inv01 = c01 / det3
        inv02 = c02 / det3
        inv11 = c11 / det3
        inv12 = c12 / det3
        inv22 = c22 / det3

        dq_x_raw = inv00 * jx + inv01 * jy + inv02 * jz
        dq_y_raw = inv01 * jx + inv11 * jy + inv12 * jz
        dq_z_raw = inv02 * jx + inv12 * jy + inv22 * jz

        dq_x_unit = dq_x_raw / float(np.sum(jx * dq_x_raw))
        dq_y_unit = dq_y_raw / float(np.sum(jy * dq_y_raw))
        dq_z_unit = dq_z_raw / float(np.sum(jz * dq_z_raw))
        leg_kin.append((jz, dq_x_unit, dq_y_unit, dq_z_unit))

    # Level high-clearance posture (h ~ 1.47 mm, +0.47 mm margin above 1.0 mm floor)
    # Exact barycentric 3-leg forces for COM at x=-0.88 mm: [1.25, 4.27, 4.53] uN (6-leg = half)
    # Yaw-moment-balanced tripod forward stride (y_M*dx_M ~ y_F*dx_F + y_H*dx_H, vf ~ 2.2 mm/s)
    tripod1 = [0, 2, 4]
    fz_6leg = [0.63, 2.14, 2.27]
    dx_stand = [0.0, -0.05, 0.0]
    dy_stand_mag = [0.10, 0.08, 0.10]
    dz_stand = [-0.36, -0.25, -0.15]
    dz_clear = [0.27, 0.26, 0.25]
    dx_walk = [0.14, 0.20, 0.14]
    k_yaw = 0.085
    x_center = -0.88

    for leg_idx in range(6):
        row = leg_idx % 3
        side_sign = 1.0 if leg_idx < 3 else -1.0
        is_t1 = leg_idx in tripod1
        stance_pop = t1_stance if is_t1 else t2_stance
        swing_pop = t1_swing if is_t1 else t2_swing
        reach_pop = stroke_p30 if is_t1 else stroke_p12
        push_pop = stroke_p12 if is_t1 else stroke_p30
        tl_reach = tl_p30 if is_t1 else tl_p12
        tl_push = tl_p12 if is_t1 else tl_p30
        tr_reach = tr_p30 if is_t1 else tr_p12
        tr_push = tr_p12 if is_t1 else tr_p30

        jz, dq_x_unit, dq_y_unit, dq_z_unit = leg_kin[leg_idx]

        # 1) Tonic level 6-leg gravity support & wide-base stance at h ~ 1.47 mm
        tau_tonic = jz * (-fz_6leg[row]) + k_tot * (
            dx_stand[row] * dq_x_unit
            + (side_sign * dy_stand_mag[row]) * dq_y_unit
            + dz_stand[row] * dq_z_unit
        )
        wire_joint_torques(tonic_ref, leg_idx, tau_tonic)

        # 2) Exact 3-leg stance reinforcement (active during contralateral swing)
        wire_joint_torques(stance_pop, leg_idx, jz * (-fz_6leg[row]))

        # 3) Clean pure-vertical swing lift (~0.25 mm above floor)
        tau_swing = jz * fz_6leg[row] + (k_tot * dz_clear[row]) * dq_z_unit
        wire_joint_torques(swing_pop, leg_idx, tau_swing)

        # 4) Yaw-balanced 50%-duty quadrature forward stride
        tau_walk = (k_tot * dx_walk[row]) * dq_x_unit
        wire_joint_torques(reach_pop, leg_idx, tau_walk)
        wire_joint_torques(push_pop, leg_idx, -tau_walk)

        # 5) Proportional rigid-body yaw steering around COM x=-0.88 mm
        xl = float(foot_pos[leg_idx, 0]) + dx_stand[row] - x_center
        yl = float(foot_pos[leg_idx, 1]) + side_sign * dy_stand_mag[row]
        dx_l = -k_yaw * yl
        dy_l = k_yaw * xl
        tau_turn_l = k_tot * (dx_l * dq_x_unit + dy_l * dq_y_unit)
        wire_joint_torques(tl_reach, leg_idx, tau_turn_l)
        wire_joint_torques(tl_push, leg_idx, -tau_turn_l)
        wire_joint_torques(tr_reach, leg_idx, -tau_turn_l)
        wire_joint_torques(tr_push, leg_idx, tau_turn_l)

    items = sorted(syn_map.items())
    sources = np.array([k[0] for k, v in items], dtype=np.int32)
    destinations = np.array([k[1] for k, v in items], dtype=np.int32)
    weights = np.clip(np.array([v for k, v in items], dtype=np.float64), 1e-6, 10.0)

    return {
        'kind': kind,
        'signs': signs,
        'parameters': params,
        'sources': sources,
        'destinations': destinations,
        'weights': weights,
    }