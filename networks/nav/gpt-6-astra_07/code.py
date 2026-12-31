def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    fwd = [int(i) for i in context['idx_motor_fwd']]
    bwd = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]
    motors = sorted(set(fwd + bwd + dorsal + ventral))
    used = [i for i in range(n) if bool(mask[i]) or i in motors]
    parameters = {
        'tau_m': np.full(n, 50.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -35.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    edges = {}

    def allocate(sign):
        for requirement in (sign, 0):
            for i in range(n):
                if i not in used and int(fixed[i]) == requirement:
                    used.append(i)
                    signs[i] = sign
                    return i

    def configure(i, leak=-65.0, threshold=-35.0, slope=0.8, tau=50.0, bias=0.0):
        parameters['e_leak'][i] = leak
        parameters['theta'][i] = threshold
        parameters['beta'][i] = slope
        parameters['tau_m'][i] = tau
        parameters['bias'][i] = bias

    def wire(source, destination, weight):
        source = int(source)
        destination = int(destination)
        if source != destination and weight > 0.0:
            key = (source, destination)
            edges[key] = edges.get(key, 0.0) + float(weight)

    tonic = allocate(1)
    configure(tonic, -35.0, -60.0, 0.8, 20.0, 15.0)

    def intrinsic_inverse(source, sign):
        destination = allocate(sign)
        configure(destination, -35.0, -45.0, 0.8, 20.0, 15.0)
        wire(source, destination, 8.0)
        return destination

    def relay(source, sign, tau=30.0):
        destination = allocate(sign)
        configure(destination, tau=tau)
        wire(source, destination, 2.5)
        return destination

    def digital_input(i):
        i = int(i)
        configure(i, -65.0, -35.0, 0.5, 50.0)
        parameters['input_gain'][i] = 60.0
        if int(fixed[i]) == 0:
            signs[i] = 1
        if int(signs[i]) == 1:
            return i
        inverse = intrinsic_inverse(i, -1)
        destination = allocate(1)
        configure(destination, -65.0, -40.0, 0.8, 20.0)
        wire(tonic, destination, 2.5)
        wire(inverse, destination, 10.0)
        return destination

    anterior = [digital_input(i) for i in context['idx_ant_touch']]
    posterior = [digital_input(i) for i in context['idx_post_touch']]
    cue = [digital_input(i) for i in context['idx_cue']]
    cue_b = [digital_input(i) for i in context['idx_cue_b']]

    salt_raw = [int(i) for i in context['idx_salt']]
    salt_inhibitory = []
    salt_adapted = []
    for side, i in enumerate(salt_raw):
        configure(i, -60.0, -54.0, 0.18, 180.0)
        parameters['input_gain'][i] = 60.0
        if int(fixed[i]) == 0:
            signs[i] = -1 if side == 0 else 1
        if int(signs[i]) == -1:
            salt_inhibitory.append(i)
            salt_adapted.append(False)
        else:
            destination = allocate(-1)
            configure(destination, -65.0, -40.0, 0.18, 40.0)
            wire(i, destination, 1.3)
            salt_inhibitory.append(destination)
            salt_adapted.append(True)

    def salt_reference(side, sensory_current):
        value = 1.0 / (1.0 + np.exp(-0.18 * (60.0 * sensory_current - 6.0)))
        if salt_adapted[side]:
            voltage = -65.0 / (1.0 + 1.3 * value)
            value = 1.0 / (1.0 + np.exp(-0.18 * (voltage + 40.0)))
        return float(value)

    def memory(setter, tau=100.0):
        first = allocate(1)
        second = allocate(1)
        configure(first, tau=tau)
        configure(second, tau=tau)
        wire(first, second, 2.5)
        wire(second, first, 2.5)
        if setter is not None:
            wire(setter, first, 2.0)
        return (first, second)

    high = memory(cue[0])
    low = memory(cue[1])
    swap = memory(cue_b[1])
    burst = memory(None)
    high_inhibition = relay(high[0], -1)
    low_inhibition = relay(low[0], -1)
    swap_inhibition = relay(swap[0], -1)
    burst_inhibition = relay(burst[0], -1)
    keep_reset = relay(cue_b[0], -1)
    for destination in swap:
        wire(keep_reset, destination, 10.0)

    not_high = intrinsic_inverse(high_inhibition, -1)
    not_low = intrinsic_inverse(low_inhibition, -1)
    wire(burst_inhibition, not_low, 8.0)

    default_mode = allocate(1)
    configure(default_mode, -35.0, -45.0, 0.8, 20.0, 15.0)
    for source in (high_inhibition, low_inhibition, burst_inhibition):
        wire(source, default_mode, 8.0)

    def low_sensor_detector(side, threshold_current):
        destination = allocate(1)
        configure(destination, -65.0, -40.0, 0.8, 50.0)
        reference = salt_reference(side, threshold_current)
        wire(tonic, destination, 0.625 + 20.0 * reference)
        wire(salt_inhibitory[side], destination, 20.0)
        return destination

    high_detectors = [low_sensor_detector(0, 0.164), low_sensor_detector(1, 0.036)]
    low_detectors = [low_sensor_detector(0, 0.04), low_sensor_detector(1, 0.16)]
    for destination in high_detectors:
        wire(not_high, destination, 35.0)
        wire(low_inhibition, destination, 35.0)
        wire(burst_inhibition, destination, 35.0)
    for destination in low_detectors:
        wire(not_low, destination, 35.0)

    # Without a remembered cue, recenter both salt cells to keep
    # rectified sensory noise from saturating their graded release.
    default_inhibition = relay(default_mode, -1, 30.0)
    for destination in salt_raw:
        wire(default_inhibition, destination, 0.4)

    # Opponent salt comparison cancels much of the common response
    # to rectified derivative noise. Falling concentration favors turns.
    default_detector = allocate(1)
    configure(default_detector, -65.0, -40.0, 0.8, 100.0)
    wire(tonic, default_detector, 1.505)
    wire(salt_inhibitory[0], default_detector, 4.0)
    if int(signs[salt_raw[1]]) == 1:
        wire(salt_raw[1], default_detector, 4.0)
    else:
        salt_complement = allocate(-1)
        configure(salt_complement, -35.0, -45.0, 0.18, 100.0, 15.0)
        wire(salt_raw[1], salt_complement, 1.3)
        wire(tonic, default_detector, 4.0)
        wire(salt_complement, default_detector, 4.0)
    for source in (high_inhibition, low_inhibition, burst_inhibition):
        wire(source, default_detector, 35.0)

    turning = allocate(1)
    configure(turning, -65.0, -40.0, 0.8, 80.0)
    for source in high_detectors + low_detectors + [default_detector]:
        wire(source, turning, 1.25)

    def pooled_touch(sources):
        destination = allocate(1)
        configure(destination, -65.0, -30.0, 0.8, 30.0)
        for source in sources:
            wire(source, destination, 2.0 / len(sources))
        return destination

    ant_on = pooled_touch(anterior)
    post_on = pooled_touch(posterior)
    ant_inhibition = allocate(-1)
    configure(ant_inhibition, tau=20.0)
    for source in anterior:
        wire(source, ant_inhibition, 2.5 / len(anterior))
    ant_off = intrinsic_inverse(ant_inhibition, 1)
    post_reset = relay(post_on, -1, 20.0)

    def conjunction(first, second):
        destination = allocate(1)
        configure(destination, -65.0, -30.0, 0.8, 20.0)
        wire(first, destination, 0.75)
        wire(second, destination, 0.75)
        return destination

    def keep_gate(source):
        destination = allocate(1)
        configure(destination, tau=20.0)
        wire(source, destination, 2.0)
        wire(swap_inhibition, destination, 10.0)
        return destination

    ant_keep = keep_gate(ant_on)
    post_keep = keep_gate(post_on)
    ant_swap = conjunction(ant_on, swap[0])
    post_swap = conjunction(post_on, swap[0])
    reversal = allocate(1)
    acceleration = allocate(1)
    configure(reversal, tau=30.0)
    configure(acceleration, tau=30.0)
    wire(ant_keep, reversal, 2.0)
    wire(post_swap, reversal, 2.0)
    wire(post_keep, acceleration, 2.0)
    wire(ant_swap, acceleration, 2.0)
    reversal_inhibition = relay(reversal, -1, 20.0)
    acceleration_inhibition = relay(acceleration, -1, 20.0)
    wire(reversal_inhibition, turning, 6.0)

    first_tap = memory(ant_on, 180.0)
    arm_first_gate = conjunction(first_tap[0], ant_off)
    armed_first = memory(arm_first_gate, 180.0)
    second_tap_gate = conjunction(armed_first[0], ant_on)
    second_tap = memory(second_tap_gate, 180.0)
    arm_second_gate = conjunction(second_tap[0], ant_off)
    armed_second = memory(arm_second_gate, 180.0)
    third_tap_gate = conjunction(armed_second[0], ant_on)
    wire(third_tap_gate, burst[0], 2.0)
    for pair in (first_tap, armed_first, second_tap, armed_second, burst):
        for destination in pair:
            wire(post_reset, destination, 10.0)

    turning_inhibition = relay(turning, -1, 20.0)
    default_drive = allocate(1)
    configure(default_drive, tau=30.0)
    wire(default_mode, default_drive, 2.5)
    wire(turning_inhibition, default_drive, 8.0)

    def motor_voltage(probability):
        return -45.0 + float(np.log(probability / (1.0 - probability))) / 0.35

    def motor_command(destination, baseline, target, positive, negative):
        if target > baseline:
            weight = motor_voltage(baseline) / motor_voltage(target) - 1.0
            wire(positive, destination, weight)
        elif target < baseline:
            voltage = motor_voltage(target)
            weight = (motor_voltage(baseline) - voltage) / (voltage + 80.0)
            wire(negative, destination, weight)

    for i in motors:
        is_forward = i in fwd
        is_backward = i in bwd
        is_dorsal = i in dorsal
        is_ventral = i in ventral
        if is_forward and is_backward:
            baseline = 0.39
        elif is_forward:
            baseline = 0.70
        elif is_backward:
            baseline = 0.08
        else:
            baseline = 0.03
        configure(i, motor_voltage(baseline), -45.0, 0.35, 40.0)
        if is_forward and not is_backward:
            motor_command(i, baseline, 0.015, reversal, reversal_inhibition)
            motor_command(i, baseline, 0.99, acceleration, acceleration_inhibition)
            motor_command(i, baseline, 0.88, default_drive, reversal_inhibition)
        elif is_backward and not is_forward:
            motor_command(i, baseline, 0.97, reversal, reversal_inhibition)
            motor_command(i, baseline, 0.01, acceleration, acceleration_inhibition)
        turn_target = baseline
        if is_dorsal and not is_ventral:
            if is_forward:
                turn_target = 0.95
            elif is_backward:
                turn_target = 0.45
            else:
                turn_target = 0.96
        elif is_ventral and not is_dorsal:
            if is_forward:
                turn_target = 0.40
            elif is_backward:
                turn_target = 0.01
            else:
                turn_target = 0.02
        motor_command(i, baseline, turn_target, turning, turning_inhibition)

    sources = []
    destinations = []
    weights = []
    for key, value in sorted(edges.items()):
        sources.append(key[0])
        destinations.append(key[1])
        weights.append(min(50.0, value))
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64)
    }
