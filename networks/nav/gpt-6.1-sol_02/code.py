def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    mask = np.asarray(context['input_mask'], dtype=np.bool_)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    parameters = {
        'tau_m': np.full(n, 100.0),
        'e_leak': np.full(n, -60.0),
        'theta': np.full(n, -25.0),
        'beta': np.full(n, 0.8),
        'input_gain': np.zeros(n),
        'bias': np.zeros(n)
    }
    forward = set(int(x) for x in context['idx_motor_fwd'])
    backward = set(int(x) for x in context['idx_motor_bwd'])
    dorsal = set(int(x) for x in context['idx_motor_dorsal'])
    ventral = set(int(x) for x in context['idx_motor_ventral'])
    motors = sorted(forward | backward | dorsal | ventral)
    reserved = set(int(x) for x in np.flatnonzero(mask)) | set(motors)
    positive = [i for i in range(n) if i not in reserved and fixed[i] == 1]
    negative = [i for i in range(n) if i not in reserved and fixed[i] == -1]
    flexible = [i for i in range(n) if i not in reserved and fixed[i] == 0]
    positions = [0, 0, 0]
    edges = {}
    gapfirst = []
    gapsecond = []
    gapweight = []

    def cell(polarity, tau=20.0, leak=-60.0, threshold=-25.0, slope=0.8, bias=0.0):
        if polarity == 1 and positions[0] < len(positive):
            result = positive[positions[0]]
            positions[0] += 1
        elif polarity == -1 and positions[1] < len(negative):
            result = negative[positions[1]]
            positions[1] += 1
        else:
            result = flexible[positions[2]]
            positions[2] += 1
        signs[result] = polarity
        parameters['tau_m'][result] = tau
        parameters['e_leak'][result] = leak
        parameters['theta'][result] = threshold
        parameters['beta'][result] = slope
        parameters['bias'][result] = bias
        return result

    def connect(source, destination, weight):
        source = int(source)
        destination = int(destination)
        weight = float(weight)
        if source != destination and weight > 0.000000001:
            key = (source, destination)
            edges[key] = min(50.0, edges.get(key, 0.0) + weight)

    def sigmoid(value):
        return float(1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0))))

    def logit(value):
        return float(np.log(value / (1.0 - value)))

    def positive_input(source):
        source = int(source)
        if signs[source] == 1:
            return source
        inverter = cell(-1, leak=-35.0, threshold=-45.0)
        connect(source, inverter, 4.0)
        result = cell(1, threshold=-52.0, bias=15.0)
        connect(inverter, result, 4.0)
        return result

    def memory(setters, resetters):
        first = cell(1, tau=40.0)
        second = cell(1, tau=40.0)
        inverted = cell(-1)
        connect(first, second, 3.0)
        connect(second, first, 3.0)
        connect(first, inverted, 4.0)
        for source in setters:
            connect(source, first, 4.0)
            connect(source, second, 4.0)
        for source in resetters:
            connect(source, first, 8.0)
            connect(source, second, 8.0)
        gapfirst.append(first)
        gapsecond.append(second)
        gapweight.append(0.15)
        return (first, second, inverted)

    anterior = [int(x) for x in context['idx_ant_touch']]
    posterior = [int(x) for x in context['idx_post_touch']]
    cuea = [int(x) for x in context['idx_cue']]
    cueb = [int(x) for x in context['idx_cue_b']]
    for source in anterior + posterior + cuea + cueb:
        if fixed[source] == 0:
            signs[source] = 1
        parameters['tau_m'][source] = 20.0
        parameters['e_leak'][source] = -60.0
        parameters['theta'][source] = -30.0
        parameters['beta'][source] = 0.8
        parameters['input_gain'][source] = 60.0
    anteriorinputs = [positive_input(x) for x in anterior]
    posteriorinputs = [positive_input(x) for x in posterior]
    cueainputs = [positive_input(x) for x in cuea]
    cuebinputs = [positive_input(x) for x in cueb]

    salt = [int(x) for x in context['idx_salt']]
    saltoutputs = []
    saltrelay = []
    for source in salt:
        parameters['tau_m'][source] = 60.0
        parameters['e_leak'][source] = -60.0
        parameters['theta'][source] = -54.0
        parameters['beta'][source] = 0.05
        parameters['input_gain'][source] = 60.0
        if fixed[source] == 0:
            signs[source] = -1
        if signs[source] == -1:
            saltoutputs.append(source)
            saltrelay.append(False)
        else:
            relay = cell(-1, threshold=-30.0, slope=0.15)
            connect(source, relay, 2.0)
            saltoutputs.append(relay)
            saltrelay.append(True)

    def salt_feature(concentration, side):
        fraction = concentration if side == 0 else 1.0 - concentration
        release = sigmoid(0.05 * (12.0 * fraction - 6.0))
        if saltrelay[side]:
            voltage = -60.0 / (1.0 + 2.0 * release)
            release = sigmoid(0.15 * (voltage + 30.0))
        return release

    antpositive = cell(1)
    antnegative = cell(-1)
    postpositive = cell(1)
    postnegative = cell(-1)
    for source in anteriorinputs:
        connect(source, antpositive, 4.0 / max(1, len(anteriorinputs)))
        connect(source, antnegative, 4.0 / max(1, len(anteriorinputs)))
    for source in posteriorinputs:
        connect(source, postpositive, 4.0 / max(1, len(posteriorinputs)))
        connect(source, postnegative, 4.0 / max(1, len(posteriorinputs)))

    presence = memory(cueainputs, [])
    rememberedlow = memory([cueainputs[1]], [])
    keepreset = cell(-1)
    connect(cuebinputs[0], keepreset, 4.0)
    swap = memory([cuebinputs[1]], [keepreset])

    prime = cell(1, tau=250.0, threshold=-45.0, slope=0.6)
    connect(antpositive, prime, 4.0)
    ready = cell(1, tau=250.0)
    connect(prime, ready, 4.0)
    connect(antnegative, ready, 2.0)
    repeated = cell(1)
    connect(antpositive, repeated, 1.0)
    connect(ready, repeated, 1.0)
    burst = memory([repeated], [postnegative])
    lowpositive = cell(1)
    lownegative = cell(-1)
    for source in [rememberedlow[0], burst[0]]:
        connect(source, lowpositive, 4.0)
        connect(source, lownegative, 4.0)

    antkeep = cell(1)
    postkeep = cell(1)
    antswap = cell(1)
    postswap = cell(1)
    connect(antpositive, antkeep, 4.0)
    connect(postpositive, postkeep, 4.0)
    connect(swap[2], antkeep, 4.0)
    connect(swap[2], postkeep, 4.0)
    connect(antpositive, antswap, 1.0)
    connect(swap[0], antswap, 1.0)
    connect(postpositive, postswap, 1.0)
    connect(swap[0], postswap, 1.0)
    reversepositive = cell(1)
    reversenegative = cell(-1)
    acceleratepositive = cell(1)
    acceleratenegative = cell(-1)
    for source in [antkeep, postswap]:
        connect(source, reversepositive, 4.0)
        connect(source, reversenegative, 4.0)
    for source in [postkeep, antswap]:
        connect(source, acceleratepositive, 4.0)
        connect(source, acceleratenegative, 4.0)

    # Static readout calibration: three equilibria, with no trajectory simulation.
    dorsalcount = max(1, len(dorsal))
    ventralcount = max(1, len(ventral))
    base = {}
    orientation = {}
    contribution = {}
    for motor in motors:
        if motor in forward and motor not in backward:
            base[motor] = 0.82
        elif motor in backward and motor not in forward:
            base[motor] = 0.18
        else:
            base[motor] = 0.5
        if motor in dorsal and motor not in ventral:
            orientation[motor] = 1
        elif motor in ventral and motor not in dorsal:
            orientation[motor] = -1
        else:
            orientation[motor] = 0
        contribution[motor] = (1.0 / dorsalcount if motor in dorsal else 0.0) - (1.0 / ventralcount if motor in ventral else 0.0)
    baseline_difference = sum(contribution[motor] * base[motor] for motor in motors)
    steering_normalizer = sum(contribution[motor] * orientation[motor] for motor in motors)
    steering_normalizer = max(0.000001, steering_normalizer)
    highradius = float(np.sqrt(-50.0 * np.log(0.80)))
    lowradius = float(np.sqrt(-50.0 * np.log(0.13)))
    differences = [0.17, 1.0 / (6.48 * highradius), 1.0 / (6.48 * lowradius)]
    concentrations = [1.0, 0.80, 0.13]
    features = [[salt_feature(concentration, side) for side in range(2)] for concentration in concentrations]

    for motor in motors:
        direction = orientation[motor]
        probabilities = [float(np.clip(base[motor] + direction * (difference - baseline_difference) / steering_normalizer, 0.03, 0.97)) for difference in differences]
        parameters['tau_m'][motor] = 50.0
        parameters['e_leak'][motor] = -45.0
        parameters['bias'][motor] = 0.0
        parameters['beta'][motor] = 0.8
        parameters['input_gain'][motor] = 0.0
        if direction == 0:
            threshold = -45.0 - logit(probabilities[0]) / 0.8
            parameters['theta'][motor] = float(np.clip(threshold, -65.0, -15.0))
        else:
            side = 0 if direction == 1 else 1
            saltweight = 1.0
            connect(saltoutputs[side], motor, saltweight)
            initial_inhibition = saltweight * features[0][side]
            initial_voltage = (-45.0 - 80.0 * initial_inhibition) / (1.0 + initial_inhibition)
            threshold = initial_voltage - logit(probabilities[0]) / 0.8
            threshold = float(np.clip(threshold, -65.0, -15.0))
            parameters['theta'][motor] = threshold
            high_voltage = threshold + logit(probabilities[1]) / 0.8
            high_inhibition = saltweight * features[1][side]
            high_numerator = -45.0 - 80.0 * high_inhibition
            high_denominator = 1.0 + high_inhibition
            if direction == 1:
                presence_weight = max(0.0, (high_numerator - high_voltage * high_denominator) / (high_voltage + 80.0))
                connect(presence[2], motor, presence_weight)
            else:
                presence_weight = max(0.0, high_numerator / high_voltage - high_denominator)
                connect(presence[0], motor, presence_weight)
            low_voltage = threshold + logit(probabilities[2]) / 0.8
            low_inhibition = saltweight * features[2][side]
            low_numerator = -45.0 - 80.0 * low_inhibition
            low_denominator = 1.0 + low_inhibition + presence_weight
            if direction == 1:
                low_numerator -= 80.0 * presence_weight
                low_weight = max(0.0, (low_numerator - low_voltage * low_denominator) / (low_voltage + 80.0))
                connect(lownegative, motor, low_weight)
            else:
                low_weight = max(0.0, low_numerator / low_voltage - low_denominator)
                connect(lowpositive, motor, low_weight)
        if motor in forward and motor not in backward:
            connect(reversenegative, motor, 8.0)
            connect(acceleratepositive, motor, 4.0)
        elif motor in backward and motor not in forward:
            connect(reversepositive, motor, 4.0)
            connect(acceleratenegative, motor, 8.0)

    parameters['input_gain'] = np.where(mask, parameters['input_gain'], 0.0)
    sources = []
    destinations = []
    weights = []
    for pair, weight in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(weight)
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapfirst, dtype=np.int32),
        'gap_v': np.asarray(gapsecond, dtype=np.int32),
        'gap_weights': np.asarray(gapweight, dtype=np.float64)
    }
