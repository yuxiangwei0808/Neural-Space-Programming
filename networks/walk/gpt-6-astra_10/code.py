def build(context):
    n = 1024
    kind = ['spike'] * n
    signs = np.ones(n, dtype=np.int8)
    parameters = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -55.0),
        'tau_m': np.full(n, 5.0),
        'tau_e': np.full(n, 1.0),
        'tau_i': np.full(n, 10.0),
        'tau_a': np.full(n, 100.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 2.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    parameters['input_weight'][:234] = 3.0
    signs[226:234] = -1
    edges = {}

    def connect(source, destination, magnitude):
        if source != destination and magnitude > 0.0:
            pair = (int(source), int(destination))
            edges[pair] = edges.get(pair, 0.0) + float(magnitude)

    def project(sources, destinations, magnitude):
        for source in sources:
            for destination in destinations:
                connect(source, destination, magnitude)

    def graded(ids, sign, rest, threshold, membrane, excitation, inhibition, gain):
        for cell in ids:
            kind[cell] = 'graded'
            signs[cell] = sign
            parameters['rest'][cell] = rest
            parameters['reset'][cell] = rest - 2.0
            parameters['threshold'][cell] = threshold
            parameters['tau_m'][cell] = membrane
            parameters['tau_e'][cell] = excitation
            parameters['tau_i'][cell] = inhibition
            parameters['graded_gain'][cell] = gain

    tonic = list(range(402, 418))
    oscillator = [list(range(418 + 16*k, 434 + 16*k)) for k in range(3)]
    phase_e = [list(range(466 + 16*k, 474 + 16*k)) for k in range(3)]
    phase_i = [list(range(474 + 16*k, 482 + 16*k)) for k in range(3)]
    cue = [list(range(514 + 12*k, 526 + 12*k)) for k in range(2)]
    memory = [list(range(538 + 24*k, 562 + 24*k)) for k in range(2)]
    memory_i = [list(range(586 + 12*k, 598 + 12*k)) for k in range(2)]
    odor_e = [list(range(610 + 32*k, 626 + 32*k)) for k in range(4)]
    odor_i = [list(range(626 + 32*k, 642 + 32*k)) for k in range(4)]
    turn_e = [list(range(738 + 16*k, 746 + 16*k)) for k in range(4)]
    turn_i = [list(range(746 + 16*k, 754 + 16*k)) for k in range(4)]
    steer_e = [list(range(802 + 12*k, 808 + 12*k)) for k in range(12)]
    steer_i = [list(range(808 + 12*k, 814 + 12*k)) for k in range(12)]
    approach = [list(range(946 + 12*k, 958 + 12*k)) for k in range(2)]
    contact_i = [list(range(970 + 6*k, 976 + 6*k)) for k in range(6)]
    support_guard = list(range(1006, 1022))

    graded(tonic, 1, -65.0, -60.0, 5.0, 20.0, 10.0, 20.0)
    project(range(84), tonic, 0.03)

    # A delayed inhibitory ring generates the locomotor rhythm.
    for k in range(3):
        graded(oscillator[k], -1, -60.0, -50.0, 80.0, 20.0, 50.0, 100.0)
        project(tonic, oscillator[k], 0.50 / (16.0 * 300.0 * 0.020))
        project(oscillator[k], oscillator[(k + 1) % 3],
                2.40 / (16.0 * 300.0 * 0.050))
        graded(phase_e[k], 1, -60.0, -50.0, 5.0, 20.0, 10.0, 60.0)
        graded(phase_i[k], -1, -60.0, -50.0, 5.0, 20.0, 10.0, 60.0)
        relays = phase_e[k] + phase_i[k]
        project(tonic, relays, 0.50 / (16.0 * 300.0 * 0.020))
        project(oscillator[k], relays, 1.44 / (16.0 * 300.0 * 0.010))
        project(range(226, 234), relays, 0.24)

    for leg in range(6):
        graded(contact_i[leg], -1, -65.0, -55.0, 10.0, 20.0, 10.0, 35.0)
        project([168 + 2*leg, 169 + 2*leg], contact_i[leg], 0.30)
    graded(support_guard, -1, -65.0, -55.0, 20.0, 20.0, 20.0, 80.0)
    project(tonic, support_guard, 0.40 / (16.0 * 300.0 * 0.020))
    for leg in range(6):
        project(contact_i[leg], support_guard, 0.28 / (6.0 * 300.0 * 0.020))
    for k in range(3):
        project(support_guard, phase_e[k] + phase_i[k],
                1.0 / (16.0 * 300.0 * 0.010))

    # Carrier-rejecting cue detectors write mutually exclusive recurrent memories.
    cue_glomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for k in range(2):
        graded(cue[k], 1, -65.0, -50.0, 80.0, 20.0, 20.0, 50.0)
        for antenna in range(2):
            for glomerulus in cue_glomeruli[k]:
                project([180 + 23*antenna + glomerulus], cue[k], 0.12)
        graded(memory[k], 1, -65.0, -50.0, 80.0, 20.0, 50.0, 50.0)
        project(cue[k], memory[k], 0.020)
        project(memory[k], memory[k], 1.10 / (23.0 * 300.0 * 0.020))
        graded(memory_i[k], -1, -65.0, -50.0, 10.0, 20.0, 20.0, 30.0)
        project(memory[k], memory_i[k], 0.80 / (24.0 * 300.0 * 0.020))
        project(memory_i[k], memory[1-k], 3.0 / (12.0 * 300.0 * 0.050))

    # Smaller receptor conductance excursions reduce nonlinear phase-dependent bias.
    # The graded gain restores sensitivity while preserving the carrier operating rate.
    source_glomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    for identity in range(2):
        for antenna in range(2):
            block = 2*identity + antenna
            graded(odor_e[block], 1, -65.0, -52.5, 80.0, 20.0, 20.0, 32.0)
            graded(odor_i[block], -1, -65.0, -52.5, 80.0, 20.0, 20.0, 32.0)
            relays = odor_e[block] + odor_i[block]
            project(tonic, relays, 0.30 / (16.0 * 300.0 * 0.020))
            for glomerulus in source_glomeruli[identity]:
                project([180 + 23*antenna + glomerulus], relays, 0.03)

    # Steering averages target attraction with distractor avoidance across antennae.
    # At the decision threshold, equal odor rates cancel conductance-for-conductance.
    for identity in range(2):
        for antenna in range(2):
            block = 2*identity + antenna
            other = 2*identity + 1 - antenna
            distractor_same = 2*(1-identity) + antenna
            distractor_other = 2*(1-identity) + 1 - antenna
            graded(turn_e[block], 1, -65.0, -50.0, 80.0, 20.0, 20.0, 80.0)
            graded(turn_i[block], -1, -65.0, -50.0, 80.0, 20.0, 20.0, 80.0)
            relays = turn_e[block] + turn_i[block]
            project(memory[identity], relays, 0.30 / (24.0 * 300.0 * 0.020))
            project(odor_e[block], relays, 0.006)
            project(odor_e[distractor_other], relays, 0.006)
            project(odor_i[other], relays, 0.010)
            project(odor_i[distractor_same], relays, 0.010)
            project(range(226, 234), relays, 0.24)
            project(support_guard, relays, 1.0 / (16.0 * 300.0 * 0.020))
            for k in range(3):
                gate = 3*block + k
                graded(steer_e[gate], 1, -65.0, -50.0, 10.0, 20.0, 10.0, 60.0)
                graded(steer_i[gate], -1, -65.0, -50.0, 10.0, 20.0, 10.0, 60.0)
                gated = steer_e[gate] + steer_i[gate]
                project(tonic, gated, 0.29 / (16.0 * 300.0 * 0.020))
                project(turn_e[block], gated, 0.45 / (8.0 * 300.0 * 0.020))
                project(oscillator[k], gated, 1.40 / (16.0 * 300.0 * 0.010))
                project(range(226, 234), gated, 0.24)
                project(support_guard, gated, 1.0 / (16.0 * 300.0 * 0.010))

    # Target proximity suppresses movement but leaves standing support and memory intact.
    for identity in range(2):
        graded(approach[identity], -1, -65.0, -40.0, 80.0, 20.0, 20.0, 100.0)
        project(memory[identity], approach[identity],
                0.20 / (24.0 * 300.0 * 0.020))
        project(odor_e[2*identity] + odor_e[2*identity + 1],
                approach[identity], 0.00285 / (32.0 * 0.020))
        for k in range(3):
            project(approach[identity], phase_e[k] + phase_i[k], 0.15)
        for block in range(4):
            project(approach[identity], turn_e[block] + turn_i[block], 0.075)
            for k in range(3):
                gate = 3*block + k
                project(approach[identity], steer_e[gate] + steer_i[gate], 0.10)

    motors = context['motor_pool_cells']
    jacobian = context['foot_jacobian_mm_per_rad']
    feet = context['neutral_foot_positions_body_mm']
    posture = np.zeros(42)
    sweep = np.zeros(42)
    lift = np.zeros(42)

    # Closed-form regularized Cartesian inverse of each supplied leg Jacobian.
    for leg in range(6):
        start = 7 * leg
        x = jacobian[leg, 0, start:start+7]
        y = jacobian[leg, 1, start:start+7]
        z = jacobian[leg, 2, start:start+7]
        a = float(np.sum(x*x)) + 0.15
        b = float(np.sum(x*y))
        c = float(np.sum(x*z))
        d = float(np.sum(y*y)) + 0.15
        e = float(np.sum(y*z))
        f = float(np.sum(z*z)) + 0.15
        determinant = a*(d*f-e*e) - b*(b*f-c*e) + c*(b*e-c*d)
        invxx = (d*f-e*e) / determinant
        invxy = (c*e-b*f) / determinant
        invxz = (b*e-c*d) / determinant
        invyz = (b*c-a*e) / determinant
        invzz = (a*d-b*b) / determinant
        inverse_x = x*invxx + y*invxy + z*invxz
        inverse_z = x*invxz + y*invyz + z*invzz
        standing = inverse_z * (-1.20 - float(feet[leg, 2]))
        standing_scale = min(1.0, 0.18 / max(0.001, float(np.max(np.abs(standing)))))
        horizontal = 0.62 * inverse_x
        vertical = (0.58 if leg % 3 == 2 else 0.40) * inverse_z
        largest = float(np.max(np.sqrt(horizontal*horizontal + vertical*vertical)))
        movement_scale = min(1.0, 0.42 / max(0.001, largest))
        for local in range(7):
            joint = start + local
            posture[joint] = standing_scale * standing[local]
            sweep[joint] = movement_scale * horizontal[local]
            lift[joint] = movement_scale * vertical[local]

    tripod = [0, 1, 0, 1, 0, 1]
    tripod_sign = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    stance_load = np.zeros(6)
    support_x = -0.85
    for group in range(2):
        stance = [leg for leg in range(6) if tripod[leg] == group]
        sx = sum(float(feet[leg, 0]) for leg in stance)
        sy = sum(float(feet[leg, 1]) for leg in stance)
        sxx = sum(float(feet[leg, 0])**2 for leg in stance)
        syy = sum(float(feet[leg, 1])**2 for leg in stance)
        sxy = sum(float(feet[leg, 0])*float(feet[leg, 1]) for leg in stance)
        count = float(len(stance))
        determinant = count*(sxx*syy-sxy*sxy) - sx*(sx*syy-sy*sxy) + sy*(sx*sxy-sy*sxx)
        c00 = sxx*syy-sxy*sxy
        c01 = sy*sxy-sx*syy
        c02 = sx*sxy-sy*sxx
        c11 = count*syy-sy*sy
        c12 = sx*sy-count*sxy
        lambda0 = (c00+c01*support_x) / determinant
        lambdax = (c01+c11*support_x) / determinant
        lambday = (c02+c12*support_x) / determinant
        for leg in stance:
            stance_load[leg] = max(0.0, lambda0+lambdax*float(feet[leg, 0])+lambday*float(feet[leg, 1]))
        load_sum = sum(float(stance_load[leg]) for leg in stance)
        for leg in stance:
            stance_load[leg] = stance_load[leg] / load_sum
    load_fraction = 0.5 * stance_load

    cosine = [1.0, -0.5, -0.5]
    sine = [0.0, -0.8660254037844386, 0.8660254037844386]
    stiffness = 22.0
    damping = 0.60
    total_stiffness = 10.0 + stiffness
    motor_synapse_s = 0.020
    body_weight = float(context['body_weight_uN'])
    motor_gain = 12.0

    for joint in range(42):
        leg = joint // 7
        jx = float(jacobian[leg, 0, joint])
        jy = float(jacobian[leg, 1, joint])
        jz = float(jacobian[leg, 2, joint])
        leg_load = body_weight * float(load_fraction[leg])
        support_torque = total_stiffness * float(posture[joint]) - leg_load*jz
        support_torque = max(-16.0, min(16.0, support_torque))
        side = 1.0 if leg < 3 else -1.0
        phase_sign = tripod_sign[leg]
        steering_geometry = float(feet[leg, 1])*jx - float(feet[leg, 0])*jy

        for direction_index in range(2):
            direction = 1.0 if direction_index == 0 else -1.0
            pool = [int(cell) for cell in motors[2*joint + direction_index]]
            graded(pool, 1, -65.0, -60.0, 10.0, 20.0, 10.0, motor_gain)
            resting_rate = 140.0 + direction*support_torque/0.30
            voltage = -60.0 + resting_rate/motor_gain
            excitation = -65.0/voltage - 1.0
            excitatory_slope = motor_gain*(-voltage)/(1.0+excitation)
            inhibitory_slope = motor_gain*(80.0+voltage)/(1.0+excitation)
            angle_weight = stiffness/(0.30*excitatory_slope*motor_synapse_s*60.0)
            velocity_weight = damping/(0.30*excitatory_slope*motor_synapse_s*2.0)
            antagonist_sensor = 1 if direction_index == 0 else 0
            project([2*joint + antagonist_sensor], pool, angle_weight)
            project([84 + 2*joint + antagonist_sensor], pool, velocity_weight)
            feedback_baseline = 40.0*motor_synapse_s*(angle_weight+velocity_weight)
            tonic_excitation = max(0.0, excitation-feedback_baseline)
            project(tonic, pool, tonic_excitation/(16.0*300.0*motor_synapse_s))

            for k in range(3):
                vertical_phase = phase_sign*cosine[k]
                horizontal_phase = phase_sign*sine[k]
                motion = total_stiffness*(float(lift[joint])*vertical_phase + float(sweep[joint])*horizontal_phase)
                redistribution = leg_load*jz*vertical_phase
                requested = direction*(motion + redistribution)
                if requested > 0.0:
                    project(phase_e[k], pool, requested/(0.30*300.0*excitatory_slope*8.0*motor_synapse_s))
                elif requested < 0.0:
                    project(phase_i[k], pool, (-requested)/(0.30*300.0*inhibitory_slope*8.0*motor_synapse_s))

            for identity in range(2):
                for antenna in range(2):
                    block = 2*identity + antenna
                    antenna_sign = 1.0 if antenna == 0 else -1.0
                    requested = direction*antenna_sign*0.003*steering_geometry
                    if requested > 0.0:
                        project(turn_e[block], pool, requested/(0.30*excitatory_slope*8.0*motor_synapse_s))
                    elif requested < 0.0:
                        project(turn_i[block], pool, (-requested)/(0.30*inhibitory_slope*8.0*motor_synapse_s))
                    for k in range(3):
                        gate = 3*block+k
                        horizontal_phase = phase_sign*sine[k]
                        requested = direction*(-antenna_sign*side)*0.70*total_stiffness*float(sweep[joint])*horizontal_phase
                        if requested > 0.0:
                            project(steer_e[gate], pool, requested/(0.30*300.0*excitatory_slope*6.0*motor_synapse_s))
                        elif requested < 0.0:
                            project(steer_i[gate], pool, (-requested)/(0.30*300.0*inhibitory_slope*6.0*motor_synapse_s))

    sources = []
    destinations = []
    weights = []
    for pair, magnitude in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(magnitude)
    return {
        'kind': kind,
        'signs': signs,
        'parameters': parameters,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
