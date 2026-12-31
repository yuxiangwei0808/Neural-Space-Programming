def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 20.0),
        'e_leak': np.full(n, -60.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    inputs = [int(i) for i in np.flatnonzero(np.asarray(context['input_mask'], dtype=np.bool_))]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]
    motors = sorted(set(forward + backward + dorsal + ventral))
    reserved = set(inputs + motors)
    positive = [i for i in range(n) if i not in reserved and fixed[i] == 1]
    negative = [i for i in range(n) if i not in reserved and fixed[i] == -1]
    flexible = [i for i in range(n) if i not in reserved and fixed[i] != 1 and fixed[i] != -1]
    pools = [positive, negative]
    used = [0, 0, 0]
    chemical = dict()
    gaps = dict()

    def neuron(sign=1, tau=20.0, leak=-60.0, theta=-40.0, beta=0.8, bias=0.0):
        pool = 0 if sign == 1 else 1
        if used[pool] < len(pools[pool]):
            cell = pools[pool][used[pool]]
            used[pool] = used[pool] + 1
        else:
            cell = flexible[used[2]]
            used[2] = used[2] + 1
        signs[cell] = sign
        parameters['tau_m'][cell] = tau
        parameters['e_leak'][cell] = leak
        parameters['theta'][cell] = theta
        parameters['beta'][cell] = beta
        parameters['bias'][cell] = bias
        return cell

    def connect(source, destination, weight):
        if weight > 0.0 and source != destination:
            key = (int(source), int(destination))
            chemical[key] = chemical.get(key, 0.0) + float(weight)

    def distribute(sources, destination, weight):
        for source in sources:
            connect(source, destination, weight / len(sources))

    def couple(cells, weight):
        for a in range(len(cells)):
            for b in range(a + 1, len(cells)):
                key = (min(cells[a], cells[b]), max(cells[a], cells[b]))
                gaps[key] = gaps.get(key, 0.0) + weight

    def memory():
        a = neuron(tau=60.0)
        b = neuron(tau=60.0)
        connect(a, b, 1.2)
        connect(b, a, 1.2)
        return [a, b]

    def set_memory(pair, sources, weight=1.0):
        for destination in pair:
            distribute(sources, destination, weight)

    salt = [int(i) for i in context['idx_salt']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    cue_b = [int(i) for i in context['idx_cue_b']]
    for cell in salt:
        parameters['tau_m'][cell] = 30.0
        parameters['theta'][cell] = -54.0
        parameters['beta'][cell] = 0.05
        parameters['input_gain'][cell] = 60.0
    for cell in anterior + posterior + cue + cue_b:
        parameters['theta'][cell] = -35.0
        parameters['input_gain'][cell] = 60.0

    available = len(positive) + len(negative) + len(flexible)
    width = min(18, max(3, int((available - 68) / 8)))
    relay_theta = -60.0 / 1.0625
    salt_positive = []
    salt_negative = []
    for sensory in salt:
        previous = [sensory]
        for stage in range(2):
            current = []
            for j in range(width):
                cell = neuron(tau=200.0, theta=relay_theta, beta=0.6)
                distribute(previous, cell, 0.125)
                current.append(cell)
            couple(current, 0.08)
            previous = current
        final_positive = []
        final_negative = []
        for sign in [1, -1]:
            for j in range(width):
                cell = neuron(sign=sign, tau=200.0, theta=relay_theta, beta=0.6)
                distribute(previous, cell, 0.125)
                if sign == 1:
                    final_positive.append(cell)
                else:
                    final_negative.append(cell)
        couple(final_positive + final_negative, 0.08)
        salt_positive.append(final_positive)
        salt_negative.append(final_negative)

    target_memory = memory()
    set_memory(target_memory, [cue[0]])
    set_memory(target_memory, [cue[1]])
    low_memory = memory()
    swap_memory = memory()
    set_memory(low_memory, [cue[1]])
    set_memory(swap_memory, [cue_b[1]])

    target_negative = neuron(sign=-1)
    connect(target_memory[0], target_negative, 1.0)
    default_positive = neuron(leak=-35.0, bias=15.0)
    default_negative = neuron(sign=-1, leak=-35.0, bias=15.0)
    connect(target_negative, default_positive, 2.0)
    connect(target_negative, default_negative, 2.0)

    swap_negative = neuron(sign=-1)
    connect(swap_memory[0], swap_negative, 1.0)
    keep = neuron(leak=-35.0, bias=15.0)
    connect(swap_negative, keep, 2.0)

    first = memory()
    armed_second = memory()
    second = memory()
    armed_third = memory()
    third = memory()
    set_memory(first, anterior)
    arm_second_gate = neuron()
    arm_third_gate = neuron()
    connect(first[0], arm_second_gate, 0.9)
    connect(second[0], arm_third_gate, 0.9)
    ant_negative = neuron(sign=-1)
    distribute(anterior, ant_negative, 1.0)
    connect(ant_negative, arm_second_gate, 2.0)
    connect(ant_negative, arm_third_gate, 2.0)
    set_memory(armed_second, [arm_second_gate])
    set_memory(armed_third, [arm_third_gate])
    second_gate = neuron()
    third_gate = neuron()
    connect(armed_second[0], second_gate, 0.33)
    distribute(anterior, second_gate, 0.33)
    connect(armed_third[0], third_gate, 0.33)
    distribute(anterior, third_gate, 0.33)
    set_memory(second, [second_gate])
    set_memory(third, [third_gate])
    post_negative = neuron(sign=-1)
    distribute(posterior, post_negative, 1.0)
    for pair in [first, armed_second, second, armed_third, third]:
        for cell in pair:
            connect(post_negative, cell, 3.0)

    low_positive = neuron()
    low_negative = neuron(sign=-1)
    for cell in [low_positive, low_negative]:
        connect(low_memory[0], cell, 1.0)
        connect(third[0], cell, 1.0)

    f = []
    d = []
    for cell in motors:
        f.append((1.0 / len(forward) if cell in forward else 0.0) - (1.0 / len(backward) if cell in backward else 0.0))
        d.append((1.0 / len(dorsal) if cell in dorsal else 0.0) - (1.0 / len(ventral) if cell in ventral else 0.0))
    ff = sum(value * value for value in f)
    dd = sum(value * value for value in d)
    fd = sum(a * b for a, b in zip(f, d))
    determinant = ff * dd - fd * fd

    def clip_rate(rate):
        return min(0.97, max(0.03, rate))

    def rate_voltage(rate):
        return -45.0 + float(np.log(rate / (1.0 - rate))) / 0.16

    motor_specs = []
    head_slope = 0.0
    head_quadratic = 0.0
    for position, cell in enumerate(motors):
        if determinant > 0.000000000001:
            speed_axis = (dd * f[position] - fd * d[position]) / determinant
            turn_axis = (ff * d[position] - fd * f[position]) / determinant
        else:
            speed_axis = f[position] / max(ff, 0.000000001)
            turn_axis = d[position] / max(dd, 0.000000001)
        base_rate = clip_rate(0.5 + 0.64 * speed_axis)
        turn_rate = clip_rate(0.5 + 0.64 * speed_axis + 0.88 * turn_axis)
        reverse_rate = clip_rate(0.5 - 0.78 * speed_axis)
        accelerate_rate = clip_rate(0.5 + 0.90 * speed_axis)
        base_voltage = rate_voltage(base_rate)
        turn_voltage = rate_voltage(turn_rate)
        turn_exc = 0.0
        turn_inh = 0.0
        if turn_voltage > base_voltage:
            turn_exc = (turn_voltage - base_voltage) / (-turn_voltage)
        elif turn_voltage < base_voltage:
            turn_inh = (base_voltage - turn_voltage) / (turn_voltage + 80.0)
        conductance = turn_exc + turn_inh
        voltage_slope = -base_voltage * turn_exc - (80.0 + base_voltage) * turn_inh
        release_slope = 0.16 * base_rate * (1.0 - base_rate) * voltage_slope
        release_second = 0.16 * base_rate * (1.0 - base_rate) * (-2.0 * conductance * voltage_slope + 0.16 * (1.0 - 2.0 * base_rate) * voltage_slope * voltage_slope)
        head_slope = head_slope + 0.9 * d[position] * release_slope
        head_quadratic = head_quadratic + 0.45 * d[position] * release_second
        motor_specs.append((cell, base_voltage, turn_exc, turn_inh, rate_voltage(reverse_rate), rate_voltage(accelerate_rate)))

    # Closed-form feedforward and steady-state calibration only.
    def relay_release(rate):
        voltage = -60.0 / (1.0 + 0.125 * rate)
        return 1.0 / (1.0 + float(np.exp(-0.6 * (voltage - relay_theta))))

    def static_salt(concentration):
        rate = 1.0 / (1.0 + float(np.exp(-0.6 * (concentration - 0.5))))
        return relay_release(relay_release(relay_release(rate)))

    def target_algebra(concentration):
        radius_squared = -50.0 * float(np.log(concentration))
        head = 1.0 / (7.2 * float(np.sqrt(radius_squared - 0.0488888889)))
        slope = max(0.0001, head_slope)
        discriminant = max(0.1 * slope * slope, slope * slope + 4.0 * head_quadratic * head)
        release = 2.0 * head / (slope + float(np.sqrt(discriminant)))
        release = min(0.25, max(0.00001, release))
        voltage = -60.0 / 1.97 + float(np.log(release / (1.0 - release))) / 0.8
        negative_comparison = min(0.98, max(0.02, -60.0 / voltage - 1.0))
        positive_comparison = 1.0 - negative_comparison
        displacement = float(np.log(positive_comparison / negative_comparison)) / 0.8
        difference = static_salt(concentration) - static_salt(1.0 - concentration)
        return difference, displacement

    high_difference, high_displacement = target_algebra(0.80)
    low_difference, low_displacement = target_algebra(0.17)
    burst_difference, burst_displacement = target_algebra(0.10)
    high_weight = (320.0 * high_difference - 9.0 * high_displacement) / (40.0 + high_displacement)
    high_weight = min(3.0, max(0.05, high_weight))
    low_weight = (low_displacement * (9.0 + high_weight) - 320.0 * low_difference + 40.0 * high_weight) / (40.0 - low_displacement)
    low_weight = min(5.0, max(0.05, low_weight))
    burst_total = (burst_displacement * (9.0 + high_weight) - 320.0 * burst_difference + 40.0 * high_weight) / (40.0 - burst_displacement)
    burst_weight = min(2.0, max(0.0, burst_total - low_weight))

    comparison_positive = []
    comparison_negative = []
    for direction in [1, -1]:
        group = []
        for j in range(4):
            cell = neuron(leak=-40.0, theta=-40.0)
            if direction == 1:
                distribute(salt_positive[0], cell, 8.0)
                distribute(salt_negative[1], cell, 8.0)
                connect(target_negative, cell, high_weight)
                connect(default_negative, cell, 1.32)
                connect(low_positive, cell, low_weight)
            else:
                distribute(salt_positive[1], cell, 8.0)
                distribute(salt_negative[0], cell, 8.0)
                connect(target_memory[0], cell, high_weight)
                connect(default_positive, cell, 1.32)
                connect(low_negative, cell, low_weight)
            group.append(cell)
        couple(group, 0.1)
        if direction == 1:
            comparison_positive = group
        else:
            comparison_negative = group

    turn_positive = []
    turn_negative = []
    for branch, comparison in enumerate([comparison_positive, comparison_negative]):
        threshold = 0.90 if branch == 0 else 0.97
        rectifiers = []
        for sign in [1, -1]:
            group = []
            for j in range(4):
                cell = neuron(sign=sign, tau=100.0, theta=-60.0 / (1.0 + threshold))
                distribute(comparison, cell, 1.0)
                if branch == 0:
                    connect(default_negative, cell, 1.0)
                group.append(cell)
                rectifiers.append(cell)
            if sign == 1:
                turn_positive.append(group)
            else:
                turn_negative.append(group)
        couple(rectifiers, 0.2)

    def touch_gate(control, sensory):
        cell = neuron()
        connect(control, cell, 0.33)
        distribute(sensory, cell, 0.33)
        return cell

    reverse_gates = [touch_gate(keep, anterior), touch_gate(swap_memory[0], posterior)]
    accelerate_gates = [touch_gate(keep, posterior), touch_gate(swap_memory[0], anterior)]
    reverse_positive = neuron()
    reverse_negative = neuron(sign=-1)
    accelerate_positive = neuron()
    accelerate_negative = neuron(sign=-1)
    for source in reverse_gates:
        connect(source, reverse_positive, 0.8)
        connect(source, reverse_negative, 0.8)
    for source in accelerate_gates:
        connect(source, accelerate_positive, 0.8)
        connect(source, accelerate_negative, 0.8)

    # The third-tap latch adds an independently resettable outward bias.
    # Allocate its relay last to preserve the preceding circuit allocation.
    burst_negative = neuron(sign=-1)
    connect(third[0], burst_negative, 1.0)
    for cell in comparison_positive:
        connect(third[0], cell, burst_weight)
    for cell in comparison_negative:
        connect(burst_negative, cell, burst_weight)

    for cell, base_voltage, turn_exc, turn_inh, reverse_voltage, accelerate_voltage in motor_specs:
        parameters['tau_m'][cell] = 20.0
        parameters['theta'][cell] = -45.0
        parameters['beta'][cell] = 0.16
        parameters['e_leak'][cell] = min(-35.0, max(-75.0, base_voltage))
        parameters['bias'][cell] = base_voltage - parameters['e_leak'][cell]
        for group in turn_positive:
            distribute(group, cell, turn_exc)
        for group in turn_negative:
            distribute(group, cell, turn_inh)
        reverse_inhibition = (base_voltage - 9.0 * reverse_voltage) / 80.0
        connect(reverse_positive, cell, 8.0 - reverse_inhibition)
        connect(reverse_negative, cell, reverse_inhibition)
        accelerate_inhibition = (base_voltage - 9.0 * accelerate_voltage) / 80.0
        connect(accelerate_positive, cell, 8.0 - accelerate_inhibition)
        connect(accelerate_negative, cell, accelerate_inhibition)

    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.array([pair[0] for pair in chemical.keys()], dtype=np.int32),
        'chem_destinations': np.array([pair[1] for pair in chemical.keys()], dtype=np.int32),
        'chem_weights': np.array(list(chemical.values()), dtype=np.float64),
        'gap_u': np.array([pair[0] for pair in gaps.keys()], dtype=np.int32),
        'gap_v': np.array([pair[1] for pair in gaps.keys()], dtype=np.int32),
        'gap_weights': np.array(list(gaps.values()), dtype=np.float64)
    }
