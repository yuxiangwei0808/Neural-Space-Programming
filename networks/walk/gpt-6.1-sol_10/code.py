def build(context):
    n = context['n']
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)
    defaults = {'rest': -65.0, 'reset': -65.0, 'threshold': -60.0, 'tau_m': 20.0, 'tau_e': 20.0, 'tau_i': 50.0, 'tau_a': 30.0, 'adapt_jump': 0.0, 'refractory': 3.0, 'input_weight': 0.0, 'graded_gain': 30.0}
    parameters = {}
    for name, value in defaults.items():
        parameters[name] = np.full(n, value, dtype=np.float64)
    connections = {}
    nextcell = [402]

    def group(size):
        cells = list(range(nextcell[0], nextcell[0] + size))
        nextcell[0] += size
        return cells

    def tune(cells, values):
        for name, value in values.items():
            parameters[name][cells] = value

    def wire(origins, targets, total):
        if total > 0.0:
            weight = total / len(origins)
            for origin in origins:
                source = int(origin)
                for target in targets:
                    destination = int(target)
                    if source != destination:
                        pair = (source, destination)
                        connections[pair] = connections.get(pair, 0.0) + weight

    tonic = group(8)
    oscillator = [group(16) for value in range(4)]
    mirror = [group(8) for value in range(2)]
    basis = [group(12) for value in range(4)]
    horizontal = [group(12) for value in range(4)]
    looming = group(10)
    cue = [group(8) for value in range(2)]
    memory = [group(16) for value in range(2)]
    memoryinh = [group(6) for value in range(2)]
    odor = [group(12), group(12), group(70), group(70)] + [group(22) for value in range(4)]
    turning = [group(12) for value in range(4)]
    targetdetector = [group(8) for value in range(2)]
    goal = group(12)
    goalinh = group(8)
    startup = [group(6) for value in range(4)]
    startupinh = group(8)

    sensory = list(range(234))
    for cell in sensory:
        kind[cell] = 'spike'
    tune(sensory, {'threshold': -55.0, 'tau_m': 5.0, 'tau_e': 1.0, 'tau_i': 2.0, 'input_weight': 3.0, 'graded_gain': 0.0})

    tune(tonic, {'tau_m': 5.0, 'graded_gain': 100.0})
    wire(list(range(84)), tonic, 84.0 * 0.003)
    tonicrate = 300.0

    def bias(targets, conductance):
        wire(tonic, targets, conductance / (0.020 * tonicrate))

    for cells in oscillator + mirror:
        tune(cells, {'tau_m': 25.0, 'tau_e': 20.0, 'tau_i': 50.0, 'graded_gain': 100.0})
    signs[oscillator[3]] = -1
    signs[mirror[0]] = -1
    signs[mirror[1]] = -1
    firstdrive = (65.0 + 80.0 * 0.3) / 58.5 - 1.0 - 0.3
    forwardweight = (65.0 / 58.5 - 1.0 - 0.020) / (0.020 * 150.0)
    bias(oscillator[0] + mirror[0], firstdrive)
    bias(oscillator[1] + oscillator[2] + oscillator[3] + mirror[1], 0.020)
    wire(oscillator[0], oscillator[1], forwardweight)
    wire(oscillator[1], oscillator[2] + mirror[1], forwardweight)
    wire(oscillator[2], oscillator[3], forwardweight)
    wire(oscillator[3], oscillator[0] + mirror[0], 0.3 / (0.050 * 150.0))

    gaitcells = []
    for cells in basis + horizontal:
        gaitcells = gaitcells + cells
        tune(cells, {'tau_m': 5.0, 'graded_gain': 50.0})
    for targets in [basis[0], horizontal[0], horizontal[2]]:
        bias(targets, 0.030)
        wire(oscillator[0], targets, 0.200 / (0.020 * 300.0))
    for targets in [basis[1], horizontal[1], horizontal[3]]:
        bias(targets, 0.200)
        wire(mirror[0], targets, 0.350 / (0.050 * 300.0))
    bias(basis[2], 0.030)
    wire(oscillator[2], basis[2], 0.200 / (0.020 * 300.0))
    bias(basis[3], 0.200)
    wire(mirror[1], basis[3], 0.350 / (0.050 * 300.0))

    for cells in startup:
        tune(cells, {'threshold': -55.0, 'tau_m': 80.0, 'graded_gain': 100.0})
    bias(startup[0], 0.300)
    for stage in range(3):
        wire(startup[stage], startup[stage + 1], 0.300 / (0.020 * 300.0))
    signs[startup[3]] = -1
    signs[startupinh] = -1
    tune(startupinh, {'tau_m': 5.0, 'graded_gain': 100.0})
    bias(startupinh, 0.250)
    wire(startup[3], startupinh, 0.075)
    wire(startupinh, gaitcells, 0.100)

    signs[looming] = -1
    tune(looming, {'threshold': -55.0, 'tau_m': 10.0, 'graded_gain': 50.0})
    wire(list(range(226, 234)), looming, 8.0 * 0.020)
    wire(looming, gaitcells, 0.120)

    cuefeatures = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for choice in range(2):
        receptors = [180 + index for index in cuefeatures[choice]] + [203 + index for index in cuefeatures[choice]]
        tune(cue[choice], {'threshold': -55.0, 'tau_m': 80.0, 'graded_gain': 50.0})
        wire(receptors, cue[choice], len(receptors) * 0.075)
        tune(memory[choice], {'threshold': -55.0, 'tau_m': 80.0, 'graded_gain': 50.0})
        wire(cue[choice], memory[choice], 0.120)
        wire(memory[choice], memory[choice], 0.075 * len(memory[choice]) / (len(memory[choice]) - 1.0))
        signs[memoryinh[choice]] = -1
        tune(memoryinh[choice], {'tau_m': 10.0, 'tau_e': 5.0, 'graded_gain': 50.0})
        wire(memory[choice], memoryinh[choice], 0.150)
        wire(memoryinh[choice], memory[1 - choice], 0.080)

    afeatures = [4, 8, 11, 18]
    bfeatures = [2, 3, 7, 19]
    aleft = [180 + index for index in afeatures]
    aright = [203 + index for index in afeatures]
    bleft = [180 + index for index in bfeatures]
    bright = [203 + index for index in bfeatures]
    contrastA = [1, 4, 5, 8, 11, 18]
    contrastB = [0, 2, 3, 7, 9, 19]
    contrastplus = [180 + index for index in contrastA] + [203 + index for index in contrastB]
    contrastminus = [203 + index for index in contrastA] + [180 + index for index in contrastB]
    carrier = context['odor_profile_carrier']
    carrierEvents = 150.0 * (float(np.sum(carrier[contrastA])) + float(np.sum(carrier[contrastB])))

    relayWeight = 0.020
    relayGain = 30.0
    relayRate = 100.0
    relayVoltage = 60.0 - relayRate / relayGain
    relaySlope = relayGain * relayVoltage * relayVoltage / 65.0
    relayLoop = 0.550
    relayRecurrence = relayLoop / (0.020 * relaySlope)
    relayBias = 65.0 / relayVoltage - 1.0 - 0.020 * relayWeight * carrierEvents - 0.020 * relayRecurrence * relayRate
    filterWeight = 1.0 / (0.020 * relaySlope)
    filterBias = 65.0 / relayVoltage - 1.0 - 0.020 * filterWeight * relayRate
    slowLoop = 0.750
    for cells in odor:
        tune(cells, {'tau_m': 80.0, 'graded_gain': relayGain})
    for cells in odor[4:8]:
        tune(cells, {'tau_m': 5.0})
    for index in range(2):
        bias(odor[index], relayBias)
        inputs = contrastplus if index == 0 else contrastminus
        wire(inputs, odor[index], len(inputs) * relayWeight)
        wire(odor[index], odor[index], relayRecurrence * len(odor[index]) / (len(odor[index]) - 1.0))
        bias(odor[index + 2], filterBias)
        wire(odor[index], odor[index + 2], filterWeight * (1.0 - slowLoop))
        wire(odor[index + 2], odor[index + 2], filterWeight * slowLoop * len(odor[index + 2]) / (len(odor[index + 2]) - 1.0))
        bias(odor[index + 4], filterBias)
        bias(odor[index + 6], filterBias)
        wire(odor[index], odor[index + 4], filterWeight)
        wire(odor[index + 2], odor[index + 6], filterWeight)
    signs[odor[6]] = -1
    signs[odor[7]] = -1

    steeringVoltage = 60.0
    steeringWeight = 0.320
    ownSlowFraction = 0.960
    for index in range(4):
        signs[turning[index]] = -1
        tune(turning[index], {'threshold': -steeringVoltage, 'tau_m': 5.0, 'tau_i': 20.0, 'graded_gain': 100.0})
        choice = index // 2
        positiveContrast = index in [0, 3]
        excitation = odor[4] if positiveContrast else odor[5]
        ownInhibition = odor[6] if positiveContrast else odor[7]
        otherInhibition = odor[7] if positiveContrast else odor[6]
        inhibitoryWeight = steeringWeight * steeringVoltage / (80.0 - steeringVoltage)
        wire(excitation, turning[index], steeringWeight)
        wire(ownInhibition, turning[index], ownSlowFraction * inhibitoryWeight)
        wire(otherInhibition, turning[index], (1.0 - ownSlowFraction) * inhibitoryWeight)
        wire(memory[choice], turning[index], (65.0 / steeringVoltage - 1.0) / (0.020 * 300.0))
        wire(memoryinh[1 - choice], turning[index], 0.060)
        side = 0 if index % 2 == 0 else 2
        wire(turning[index], horizontal[side] + horizontal[side + 1], 0.036)

    for choice in range(2):
        tune(targetdetector[choice], {'threshold': -52.7, 'tau_m': 80.0, 'graded_gain': 100.0})
        receptors = aleft + aright if choice == 0 else bleft + bright
        wire(receptors, targetdetector[choice], len(receptors) * 0.068)
        wire(memory[choice], targetdetector[choice], 0.045 / (0.020 * 300.0))
        wire(memoryinh[1 - choice], targetdetector[choice], 0.060)
        wire(targetdetector[choice], goal, 0.100)
    tune(goal, {'threshold': -55.0, 'tau_m': 60.0, 'graded_gain': 50.0})
    wire(goal, goal, 0.075 * len(goal) / (len(goal) - 1.0))
    signs[goalinh] = -1
    tune(goalinh, {'threshold': -55.0, 'tau_m': 10.0, 'graded_gain': 100.0})
    wire(goal, goalinh, 0.120)
    wire(goalinh, gaitcells, 0.160)

    motors = list(range(234, 402))
    motorGain = 12.0
    tune(motors, {'rest': -63.0, 'tau_m': 10.0, 'graded_gain': motorGain})
    poolcells = context['motor_pool_cells']
    stiffness = 26.0
    neuralStiffness = 16.0
    neuralDamping = 0.600
    verticalAmplitude = 0.280
    horizontalAmplitude = 0.300
    velocityLead = 16.0
    standingHeight = 1.320
    outwardExtension = 0.120

    positions = context['neutral_foot_positions_body_mm']
    bodyWeight = float(context['body_weight_uN'])
    centreX = -0.800
    stanceLoads = np.zeros(6, dtype=np.float64)
    for tripod in [[0, 2, 4], [3, 5, 1]]:
        first = tripod[0]
        second = tripod[1]
        third = tripod[2]
        ax = float(positions[first, 0] - positions[third, 0])
        bx = float(positions[second, 0] - positions[third, 0])
        ay = float(positions[first, 1] - positions[third, 1])
        by = float(positions[second, 1] - positions[third, 1])
        determinant = ax * by - bx * ay
        tx = centreX - float(positions[third, 0])
        ty = -float(positions[third, 1])
        firstLoad = bodyWeight * (tx * by - bx * ty) / determinant
        secondLoad = bodyWeight * (ax * ty - tx * ay) / determinant
        stanceLoads[first] = firstLoad
        stanceLoads[second] = secondLoad
        stanceLoads[third] = bodyWeight - firstLoad - secondLoad

    for leg in range(6):
        block = context['foot_jacobian_mm_per_rad'][leg, :, 7 * leg:7 * leg + 7]
        x = block[0]
        y = block[1]
        z = block[2]
        xx = float(np.sum(x * x)) + 0.080
        yy = float(np.sum(y * y)) + 0.150
        zz = float(np.sum(z * z)) + 0.080
        xy = float(np.sum(x * y))
        xz = float(np.sum(x * z))
        yz = float(np.sum(y * z))
        determinant = xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz)
        inversexx = (yy * zz - yz * yz) / determinant
        inversexy = (xz * yz - xy * zz) / determinant
        inversexz = (xy * yz - xz * yy) / determinant
        inverseyy = (xx * zz - xz * xz) / determinant
        inverseyz = (xy * xz - xx * yz) / determinant
        inversezz = (xx * yy - xy * xy) / determinant
        footx = inversexx * x + inversexy * y + inversexz * z
        footy = inversexy * x + inverseyy * y + inverseyz * z
        footz = inversexz * x + inverseyz * y + inversezz * z
        extension = -standingHeight - float(positions[leg, 2])
        lateralExtension = outwardExtension if leg < 3 else -outwardExtension
        phase = 1.0 if leg in [0, 2, 4] else -1.0
        side = 0 if leg < 3 else 2
        meanLoad = 0.5 * float(stanceLoads[leg])

        for local in range(7):
            actuator = 7 * leg + local
            dx = float(footx[local])
            dy = float(footy[local])
            dz = float(footz[local])
            verticalJacobian = float(z[local])
            postureTorque = stiffness * (dz * extension + dy * lateralExtension) - verticalJacobian * meanLoad
            horizontalCoefficient = -phase * stiffness * horizontalAmplitude * dx
            cosineCoefficient = phase * velocityLead * verticalAmplitude * dz
            sineCoefficient = phase * (stiffness * verticalAmplitude * dz + velocityLead * horizontalAmplitude * dx + verticalJacobian * meanLoad)
            coefficients = [(horizontal[side], horizontal[side + 1], horizontalCoefficient), (basis[0], basis[1], cosineCoefficient), (basis[2], basis[3], sineCoefficient)]
            absoluteSum = abs(horizontalCoefficient) + abs(cosineCoefficient) + abs(sineCoefficient)

            for direction in range(2):
                targets = poolcells[2 * actuator + direction]
                polarity = 1.0 if direction == 0 else -1.0
                targetrate = max(45.0, min(255.0, 150.0 + polarity * postureTorque / 0.300))
                voltageMagnitude = 60.0 - targetrate / motorGain
                motorSlope = motorGain * voltageMagnitude * voltageMagnitude / 63.0
                angleWeight = neuralStiffness / (0.15 * 120.0 * 0.020 * motorSlope)
                velocityWeight = neuralDamping / (0.15 * 4.0 * 0.020 * motorSlope)
                sensoryConductance = 40.0 * 0.020 * (angleWeight + velocityWeight)
                meanConductance = 140.0 * absoluteSum / (300.0 * 0.15 * motorSlope)
                requiredConductance = 63.0 / voltageMagnitude - 1.0
                constantConductance = max(0.002, requiredConductance - sensoryConductance - meanConductance)
                bias(targets, constantConductance)
                anglecell = 2 * actuator + (1 if direction == 0 else 0)
                velocitycell = 84 + 2 * actuator + (1 if direction == 0 else 0)
                wire([anglecell], targets, angleWeight)
                wire([velocitycell], targets, velocityWeight)
                for first, second, coefficient in coefficients:
                    origins = first if polarity * coefficient >= 0.0 else second
                    magnitude = abs(coefficient) / (300.0 * 0.15 * motorSlope * 0.020)
                    wire(origins, targets, magnitude)

    sources = []
    destinations = []
    weights = []
    for pair, weight in connections.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(weight)
    return {'kind': kind, 'signs': signs, 'parameters': parameters, 'sources': np.array(sources, dtype=np.int32), 'destinations': np.array(destinations, dtype=np.int32), 'weights': np.array(weights, dtype=np.float64)}
