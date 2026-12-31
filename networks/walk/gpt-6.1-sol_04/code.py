def build(context):
    n = 1024
    kind = ['spike'] * n
    signs = np.ones(n, dtype=np.int8)
    p = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -65.0),
        'threshold': np.full(n, -50.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 5.0),
        'tau_i': np.full(n, 20.0),
        'tau_a': np.full(n, 100.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 2.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    sources = []
    destinations = []
    weights = []

    def add(source, destination, weight):
        if weight > 0.0:
            sources.append(int(source))
            destinations.append(int(destination))
            weights.append(float(weight))

    def group(start, count, sign, threshold, taum, taue, taui, gain):
        cells = list(range(start, start + count))
        for cell in cells:
            kind[cell] = 'graded'
            signs[cell] = sign
            p['threshold'][cell] = threshold
            p['tau_m'][cell] = taum
            p['tau_e'][cell] = taue
            p['tau_i'][cell] = taui
            p['graded_gain'][cell] = gain
        return cells

    for cell in range(234):
        p['tau_m'][cell] = 5.0
        p['tau_e'][cell] = 1.0
        p['refractory'][cell] = 5.0
        p['input_weight'][cell] = 10.0

    tonicE = group(402, 8, 1, -60.0, 5.0, 20.0, 20.0, 100.0)
    tonicI = group(410, 8, -1, -60.0, 5.0, 20.0, 20.0, 100.0)
    for destination in tonicE + tonicI:
        for source in range(168):
            add(source, destination, 0.005)

    def tonicdrive(cells, excitation, inhibition):
        for destination in cells:
            if excitation > 0.0:
                weight = excitation / (len(tonicE) * 300.0 * p['tau_e'][destination] / 1000.0)
                for source in tonicE:
                    add(source, destination, weight)
            if inhibition > 0.0:
                weight = inhibition / (len(tonicI) * 300.0 * p['tau_i'][destination] / 1000.0)
                for source in tonicI:
                    add(source, destination, weight)

    rhythm = []
    for phase in range(3):
        cells = group(418 + 8 * phase, 8, -1, -60.0, 60.0, 20.0, 40.0, 40.0)
        rhythm.append(cells)
        tonicdrive(cells, 0.36 - 0.01 * phase, 0.0)
    for phase in range(3):
        for source in rhythm[phase]:
            for destination in rhythm[(phase + 1) % 3]:
                add(source, destination, 0.016)

    verticalE = []
    verticalI = []
    for phase in range(3):
        exc = group(442 + 16 * phase, 8, 1, -60.0, 10.0, 20.0, 20.0, 30.0)
        inh = group(450 + 16 * phase, 8, -1, -60.0, 10.0, 20.0, 20.0, 30.0)
        verticalE.append(exc)
        verticalI.append(inh)
        tonicdrive(exc + inh, 0.35, 0.0)
        for destination in exc + inh:
            for source in rhythm[phase]:
                add(source, destination, 0.020)

    horizontalE = []
    horizontalI = []
    for side in range(2):
        sideE = []
        sideI = []
        for phase in range(3):
            start = 490 + 48 * side + 16 * phase
            exc = group(start, 8, 1, -55.0, 10.0, 20.0, 20.0, 60.0)
            inh = group(start + 8, 8, -1, -55.0, 10.0, 20.0, 20.0, 60.0)
            sideE.append(exc)
            sideI.append(inh)
            tonicdrive(exc + inh, 65.0 / 52.5 - 1.0, 0.0)
            for destination in exc + inh:
                for source in rhythm[phase]:
                    add(source, destination, 0.015625)
        horizontalE.append(sideE)
        horizontalI.append(sideI)

    memory = []
    cueGlomeruli = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for cue in range(2):
        cells = group(586 + 16 * cue, 16, 1, -52.0, 80.0, 20.0, 20.0, 50.0)
        memory.append(cells)
        for destination in cells:
            for source in cells:
                if source != destination:
                    add(source, destination, 0.010)
            for antenna in range(2):
                for glomerulus in cueGlomeruli[cue]:
                    add(180 + 23 * antenna + glomerulus, destination, 0.085)

    odorE = []
    odorI = []
    sourceGlomeruli = [[4, 8, 11, 18], [2, 3, 7, 19]]
    for odor in range(2):
        for side in range(2):
            start = 618 + 32 * (2 * odor + side)
            exc = group(start, 16, 1, -58.0, 80.0, 20.0, 20.0, 30.0)
            inh = group(start + 16, 16, -1, -58.0, 80.0, 20.0, 20.0, 30.0)
            odorE.append(exc)
            odorI.append(inh)
            for destination in exc + inh:
                for source in memory[odor]:
                    add(source, destination, 0.002)
                for glomerulus in sourceGlomeruli[odor]:
                    add(180 + 23 * side + glomerulus, destination, 0.040)

    looming = group(746, 8, -1, -60.0, 10.0, 20.0, 20.0, 50.0)
    for destination in looming:
        for source in range(226, 234):
            add(source, destination, 0.020)

    memoryInhibition = []
    for cue in range(2):
        cells = group(754 + 8 * cue, 8, -1, -60.0, 20.0, 20.0, 20.0, 100.0)
        memoryInhibition.append(cells)
        for destination in cells:
            for source in memory[cue]:
                add(source, destination, 0.010)
        for destination in memory[1 - cue]:
            for source in cells:
                add(source, destination, 0.050)

    steering = []
    for side in range(2):
        cells = group(770 + 16 * side, 16, -1, -60.0, 80.0, 20.0, 20.0, 100.0)
        steering.append(cells)
        tonicdrive(cells, 1.0 / 12.0, 0.0)
        for destination in cells:
            for odor in range(2):
                for source in odorE[2 * odor + side]:
                    add(source, destination, 0.002 / (16.0 * 0.020))
                for source in odorI[2 * odor + 1 - side]:
                    add(source, destination, 0.006 / (16.0 * 0.020))
        for phase in range(3):
            for destination in horizontalE[side][phase] + horizontalI[side][phase]:
                for source in cells:
                    add(source, destination, 0.00048 / (16.0 * 0.020))

    sourceBrake = group(802, 16, -1, -60.0, 80.0, 20.0, 20.0, 100.0)
    tonicdrive(sourceBrake, 0.0, 0.860)
    for destination in sourceBrake:
        for odor in range(2):
            for side in range(2):
                for source in odorE[2 * odor + side]:
                    add(source, destination, 0.001 / (16.0 * 0.020))

    for phase in range(3):
        recipients = verticalE[phase] + verticalI[phase]
        for side in range(2):
            recipients = recipients + horizontalE[side][phase] + horizontalI[side][phase]
        for destination in recipients:
            for source in looming:
                add(source, destination, 0.100)
            for source in sourceBrake:
                add(source, destination, 0.100)

    inverseX = []
    inverseZ = []
    jacobian = context['foot_jacobian_mm_per_rad']
    for leg in range(6):
        block = jacobian[leg, :, 7 * leg:7 * leg + 7]
        rowX = block[0]
        rowY = block[1]
        rowZ = block[2]
        aa = float(np.sum(rowX * rowX))
        bb = float(np.sum(rowX * rowY))
        cc = float(np.sum(rowX * rowZ))
        dd = float(np.sum(rowY * rowY))
        ee = float(np.sum(rowY * rowZ))
        ff = float(np.sum(rowZ * rowZ))
        determinant = aa * (dd * ff - ee * ee) - bb * (bb * ff - cc * ee) + cc * (bb * ee - cc * dd)
        xx = (dd * ff - ee * ee) / determinant
        xy = (cc * ee - bb * ff) / determinant
        xz = (bb * ee - cc * dd) / determinant
        yz = (bb * cc - aa * ee) / determinant
        zz = (aa * dd - bb * bb) / determinant
        inverseX.append(rowX * xx + rowY * xy + rowZ * xz)
        inverseZ.append(rowX * xz + rowY * yz + rowZ * zz)

    motorCells = context['motor_pool_cells']
    weightPerLeg = float(context['body_weight_uN']) / 6.0
    tripod = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    for actuator in range(42):
        leg = actuator // 7
        local = actuator % 7
        side = 0 if leg < 3 else 1
        footX = float(inverseX[leg][local])
        footZ = float(inverseZ[leg][local])
        bias = -weightPerLeg * float(jacobian[leg, 2, actuator]) - 32.0 * 0.080 * footZ
        sideScale = 1.018 if side == 0 else 0.982
        commands = []
        for phase in range(3):
            angle = 2.0 * np.pi * phase / 3.0
            horizontal = -tripod[leg] * 32.0 * footX * 0.230 * sideScale * 2.0 * float(np.sin(angle)) / (3.0 * 70.0)
            vertical = tripod[leg] * 32.0 * footZ * 0.320 * 2.0 * float(np.cos(angle)) / (3.0 * 140.0)
            commands.append((horizontalE[side][phase], horizontalI[side][phase], horizontal, 45.0))
            commands.append((verticalE[phase], verticalI[phase], vertical, 150.0))
        for direction in range(2):
            polarity = 1.0 if direction == 0 else -1.0
            baseRate = 100.0 + polarity * bias / 0.300
            baseVoltage = -60.0 + baseRate / 15.0
            baseInhibition = 1.0
            baseTotal = (-65.0 - 80.0 * baseInhibition) / baseVoltage
            baseExcitation = baseTotal - 1.0 - baseInhibition
            sensitivityE = 15.0 * (-baseVoltage) / baseTotal
            sensitivityI = 15.0 * (80.0 + baseVoltage) / baseTotal
            positionWeight = 24.0 / (0.360 * sensitivityE)
            velocityWeight = 0.260 / (0.012 * sensitivityE)
            meanExcitation = 0.8 * (positionWeight + velocityWeight)
            meanInhibition = 0.0
            for exc, inh, coefficient, meanRate in commands:
                rateCoefficient = polarity * coefficient / 0.300
                if rateCoefficient > 0.0:
                    meanExcitation += rateCoefficient * meanRate / sensitivityE
                if rateCoefficient < 0.0:
                    meanInhibition += (-rateCoefficient) * meanRate / sensitivityI
            for member in range(2):
                destination = int(motorCells[2 * actuator + direction, member])
                kind[destination] = 'graded'
                p['threshold'][destination] = -60.0
                p['tau_m'][destination] = 10.0
                p['tau_e'][destination] = 20.0
                p['tau_i'][destination] = 20.0
                p['graded_gain'][destination] = 15.0
                tonicdrive([destination], max(0.0, baseExcitation - meanExcitation), max(0.0, baseInhibition - meanInhibition))
                sensoryDirection = 1 if direction == 0 else 0
                add(2 * actuator + sensoryDirection, destination, positionWeight)
                add(84 + 2 * actuator + sensoryDirection, destination, velocityWeight)
                for exc, inh, coefficient, meanRate in commands:
                    rateCoefficient = polarity * coefficient / 0.300
                    if rateCoefficient > 0.0:
                        weight = rateCoefficient / (sensitivityE * len(exc) * 0.020)
                        for source in exc:
                            add(source, destination, weight)
                    if rateCoefficient < 0.0:
                        weight = (-rateCoefficient) / (sensitivityI * len(inh) * 0.020)
                        for source in inh:
                            add(source, destination, weight)

    return {
        'kind': kind,
        'signs': signs,
        'parameters': p,
        'sources': np.asarray(sources, dtype=np.int32),
        'destinations': np.asarray(destinations, dtype=np.int32),
        'weights': np.asarray(weights, dtype=np.float64)
    }
