def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    available = [int(c) for c in context['idx_interneurons']]
    allocated = np.zeros(n, dtype=np.bool_)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -65.0),
        'theta': np.full(n, -40.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []

    def positive(count):
        result = []
        for preference in [1, 0]:
            for cell in available:
                if len(result) < count and not allocated[cell] and fixed[cell] == preference:
                    allocated[cell] = True
                    signs[cell] = 1
                    result.append(cell)
        return result

    def negative(count):
        result = []
        for preference in [-1, 0]:
            for cell in available:
                if len(result) < count and not allocated[cell] and fixed[cell] == preference:
                    allocated[cell] = True
                    signs[cell] = -1
                    result.append(cell)
        return result

    def unit(cell, leak=-65.0, threshold=-40.0, slope=0.8, tau=20.0, bias=0.0):
        parameters['e_leak'][cell] = leak
        parameters['theta'][cell] = threshold
        parameters['beta'][cell] = slope
        parameters['tau_m'][cell] = tau
        parameters['bias'][cell] = bias

    def edge(source, destination, weight):
        sources.append(int(source))
        destinations.append(int(destination))
        weights.append(float(weight))

    def chain(cells):
        for cell in cells:
            unit(cell)
        for source, destination in zip(cells[:-1], cells[1:]):
            edge(source, destination, 1.25)

    def relay(driver, inhibitory=False):
        cells = negative(1) if inhibitory else positive(1)
        cell = cells[0]
        unit(cell)
        edge(driver, cell, 1.25)
        return cell

    def memory(driver, size=3):
        cells = positive(size)
        chain(cells)
        edge(driver, cells[0], 1.25)
        edge(cells[-1], cells[0], 1.25)
        return cells[-1]

    def conjunction(first, second):
        cell = positive(1)[0]
        unit(cell, threshold=-30.0)
        edge(first, cell, 0.8)
        edge(second, cell, 0.8)
        return cell

    def qualified_memory(state, touch_inhibition):
        gate = positive(1)[0]
        unit(gate)
        edge(state, gate, 2.0)
        edge(touch_inhibition, gate, 4.0)
        return memory(gate)

    def quiet_threshold(fraction):
        release = 1.0 / (1.0 + np.exp(-0.2 * (-60.0 + 12.0 * fraction + 45.0)))
        proxy_voltage = -60.0 / (1.0 + release)
        proxy_release = 1.0 / (1.0 + np.exp(-0.1 * (proxy_voltage + 50.0)))
        return 25.0 / (35.0 * proxy_release)

    labels = ['F1', 'F4', 'F2', 'F5', 'F4', 'F3', 'F6', 'F5']
    modules = [positive(8) for family in labels]
    groups = [{'family': family, 'cells': cells.copy()} for family, cells in zip(labels, modules)]
    for cells in modules:
        chain(cells)
    high_turn = modules[0]
    anterior_escape = modules[1]
    high_orbit = modules[2]
    burst_memory = modules[3]
    posterior_acceleration = modules[4]
    low_memory = modules[5]
    low_orbit = modules[6]
    posterior_reset = modules[7]

    salt = [int(c) for c in context['idx_salt']]
    anterior = [int(c) for c in context['idx_ant_touch']]
    posterior = [int(c) for c in context['idx_post_touch']]
    cues = [int(c) for c in context['idx_cue']]
    for cell in salt:
        unit(cell, leak=-60.0, threshold=-45.0, slope=0.2, tau=250.0)
        parameters['input_gain'][cell] = 60.0
    for cell in anterior + posterior + cues:
        unit(cell)
        parameters['input_gain'][cell] = 60.0

    high_memory = memory(cues[0])
    edge(cues[1], low_memory[0], 1.25)
    edge(low_memory[-1], low_memory[0], 1.25)
    high_inhibition = relay(high_memory, True)

    touch_anterior = positive(1)[0]
    touch_posterior = positive(1)[0]
    unit(touch_anterior)
    unit(touch_posterior)
    for cell in anterior:
        edge(cell, touch_anterior, 1.25 / len(anterior))
    for cell in posterior:
        edge(cell, touch_posterior, 1.25 / len(posterior))
    edge(touch_anterior, anterior_escape[0], 1.25)
    edge(touch_posterior, posterior_acceleration[0], 1.25)
    edge(touch_posterior, posterior_reset[0], 1.25)
    anterior_inhibition = relay(anterior_escape[-1], True)
    reset_inhibition = relay(posterior_reset[-1], True)

    edge(posterior_acceleration[-1], posterior_acceleration[0], 1.25)
    posterior_duration = positive(30)
    chain(posterior_duration)
    for cell in posterior_duration:
        parameters['tau_m'][cell] = 250.0
    edge(posterior_acceleration[-1], posterior_duration[0], 1.25)
    posterior_stop = relay(posterior_duration[-1], True)
    for cell in posterior_acceleration:
        edge(posterior_stop, cell, 5.0)

    touch_inhibition = relay(touch_anterior, True)
    first_event = memory(touch_anterior)
    first_completed = qualified_memory(first_event, touch_inhibition)
    second_event_gate = conjunction(touch_anterior, first_completed)
    second_event = memory(second_event_gate)
    second_completed = qualified_memory(second_event, touch_inhibition)
    third_event_gate = conjunction(touch_anterior, second_completed)
    edge(third_event_gate, burst_memory[0], 1.25)
    edge(burst_memory[-1], burst_memory[0], 1.25)
    for cell in burst_memory:
        edge(reset_inhibition, cell, 5.0)

    low_goal = positive(1)[0]
    unit(low_goal)
    edge(low_memory[-1], low_goal, 1.25)
    edge(burst_memory[-1], low_goal, 1.25)
    low_inhibition = relay(low_goal, True)

    not_high = negative(1)[0]
    not_low = negative(1)[0]
    unit(not_high, leak=-35.0, bias=10.0)
    unit(not_low, leak=-35.0, bias=10.0)
    edge(high_inhibition, not_high, 3.0)
    edge(low_inhibition, not_low, 3.0)

    linear_proxies = negative(2)
    target_proxies = negative(2)
    for sensor, proxy in zip(salt, linear_proxies):
        unit(proxy, leak=-75.0, threshold=-65.0, slope=0.05, tau=20.0)
        edge(sensor, proxy, 0.2)
    for sensor, proxy in zip(salt, target_proxies):
        unit(proxy, leak=-45.0, threshold=-50.0, slope=0.1, tau=250.0, bias=-15.0)
        edge(sensor, proxy, 1.0)

    low_turn = positive(3)
    chain(low_turn)
    proxy_zero = 1.0 / (1.0 + np.exp(0.5))
    proxy_span = 1.0 / (1.0 + np.exp(-0.125)) - proxy_zero
    relative_gain = 0.8
    turn_offset = 0.03
    inhibitory_weight = 4.5
    excitatory_weight = 20.0 * inhibitory_weight * proxy_span / (60.0 * relative_gain)
    comparator_constant = 20.0 * inhibitory_weight * (proxy_zero + proxy_span * turn_offset / relative_gain)
    comparator_bias = comparator_constant - 25.0
    for cell in [high_turn[0], low_turn[0]]:
        unit(cell, leak=-35.0, threshold=-60.0, slope=0.8, tau=100.0, bias=comparator_bias)
    edge(salt[1], high_turn[0], excitatory_weight)
    edge(linear_proxies[0], high_turn[0], inhibitory_weight)
    edge(low_inhibition, high_turn[0], 4.0)
    edge(salt[0], low_turn[0], excitatory_weight)
    edge(linear_proxies[1], low_turn[0], inhibitory_weight)
    edge(not_low, low_turn[0], 4.0)

    unit(high_orbit[0], leak=-65.0, threshold=-45.0, slope=0.8, tau=250.0, bias=-15.0)
    unit(high_orbit[1], tau=80.0)
    unit(low_orbit[0], leak=-35.0, threshold=-45.0, slope=0.8, tau=250.0, bias=15.0)
    edge(target_proxies[0], low_orbit[0], quiet_threshold(0.165))
    edge(high_orbit[-1], high_orbit[0], 24.0)
    edge(low_orbit[-1], low_orbit[0], 2.0)
    for cell in high_orbit:
        gate_weight = 20.0 if cell == high_orbit[0] else 5.0
        edge(not_high, cell, gate_weight)
        edge(low_inhibition, cell, gate_weight)
    for cell in low_orbit:
        edge(not_low, cell, 5.0)

    peak_orbit = positive(4)
    chain(peak_orbit)
    peak_tonic = positive(1)[0]
    unit(peak_tonic, leak=-35.0, threshold=-40.0, slope=0.8, tau=20.0, bias=15.0)
    unit(peak_orbit[0], leak=-60.0, threshold=-45.0, slope=0.8, tau=250.0, bias=15.0)
    tonic_release = 1.0 / (1.0 + np.exp(-16.0))
    edge(peak_tonic, high_orbit[0], 7.0 / tonic_release)
    edge(peak_tonic, peak_orbit[0], 25.0 / (45.0 * tonic_release))
    edge(target_proxies[1], peak_orbit[0], quiet_threshold(0.03))
    edge(peak_orbit[-1], peak_orbit[0], 2.0)
    for cell in peak_orbit:
        edge(high_inhibition, cell, 5.0)
        edge(low_inhibition, cell, 5.0)

    high_target_proxies = negative(4)
    high_target_weight = 11.2 * quiet_threshold(0.160)
    for cell in high_target_proxies:
        unit(cell, leak=-45.0, threshold=-50.0, slope=0.1, tau=100.0, bias=-15.0)
        edge(salt[1], cell, 1.0)
        edge(cell, high_orbit[0], high_target_weight / len(high_target_proxies))

    forward_bias = np.log(0.70 / 0.30) / 0.2
    backward_threshold = -60.0 - np.log(0.06 / 0.94) / 0.2
    for value in context['idx_motor_fwd']:
        cell = int(value)
        unit(cell, leak=-50.0, threshold=-50.0, slope=0.2, tau=20.0, bias=forward_bias)
        edge(anterior_inhibition, cell, 3.0)
        edge(posterior_acceleration[-1], cell, 1.0)
    for value in context['idx_motor_bwd']:
        cell = int(value)
        unit(cell, leak=-60.0, threshold=backward_threshold, slope=0.2, tau=20.0)
        edge(anterior_escape[-1], cell, 1.25)
    steering = [high_turn[-1], low_turn[-1], high_orbit[-1], low_orbit[-1], peak_orbit[-1]]
    for value in context['idx_motor_dorsal']:
        cell = int(value)
        unit(cell, leak=-60.0, threshold=-50.0, slope=0.3, tau=20.0)
        for driver in steering:
            edge(driver, cell, 2.0)
    for value in context['idx_motor_ventral']:
        cell = int(value)
        unit(cell, leak=-60.0, threshold=-48.4, slope=0.3, tau=20.0)

    parameters['input_gain'] = np.where(np.asarray(context['input_mask']), parameters['input_gain'], 0.0)
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.array([], dtype=np.int32),
        'gap_v': np.array([], dtype=np.int32),
        'gap_weights': np.array([], dtype=np.float64),
        'groups': groups
    }
