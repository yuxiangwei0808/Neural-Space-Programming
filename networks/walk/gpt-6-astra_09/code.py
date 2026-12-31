def build(context):
    n = 1024
    kind = ['graded'] * n
    signs = np.ones(n, dtype=np.int8)
    p = {
        'rest': np.full(n, -65.0),
        'reset': np.full(n, -70.0),
        'threshold': np.full(n, -55.0),
        'tau_m': np.full(n, 20.0),
        'tau_e': np.full(n, 20.0),
        'tau_i': np.full(n, 50.0),
        'tau_a': np.full(n, 30.0),
        'adapt_jump': np.zeros(n),
        'refractory': np.full(n, 5.0),
        'input_weight': np.zeros(n),
        'graded_gain': np.zeros(n)
    }
    edges = {}
    def connect(s, d, w):
        s = int(s)
        d = int(d)
        if s != d and w > 0.0:
            pair = (s, d)
            edges[pair] = edges.get(pair, 0.0) + float(w)
    def project(src, dst, total):
        for s in src:
            for d in dst:
                connect(s, d, total / len(src))
    def configure(ids, gain, threshold, membrane, sign):
        for cell in ids:
            p['graded_gain'][cell] = gain
            p['threshold'][cell] = threshold
            p['tau_m'][cell] = membrane
            signs[cell] = sign
    tonic = list(range(402, 418))
    oscillatori = [[list(range(418 + 24 * k + 12 * h, 430 + 24 * k + 12 * h)) for h in range(2)] for k in range(3)]
    oscillatore = [[list(range(490 + 24 * k + 12 * h, 502 + 24 * k + 12 * h)) for h in range(2)] for k in range(3)]
    detectors = [list(range(562 + 12 * k, 574 + 12 * k)) for k in range(2)]
    memory = [list(range(586 + 16 * k, 602 + 16 * k)) for k in range(2)]
    memoryi = [list(range(618 + 16 * k, 634 + 16 * k)) for k in range(2)]
    odor = [list(range(650 + 12 * k, 662 + 12 * k)) for k in range(4)]
    loomingexc = list(range(698, 714))
    brake = list(range(714, 730))
    turn = [list(range(730 + 8 * k, 738 + 8 * k)) for k in range(4)]
    looming = list(range(778, 802))
    arrivalinput = list(range(802, 818))
    turne = [list(range(818 + 8 * k, 826 + 8 * k)) for k in range(4)]
    arrivalexc = list(range(850, 866))
    lifte = [list(range(866 + 8 * k, 874 + 8 * k)) for k in range(3)]
    lifti = [list(range(890 + 8 * k, 898 + 8 * k)) for k in range(3)]
    slowe = [list(range(914 + 8 * k, 922 + 8 * k)) for k in range(3)]
    slowi = [list(range(938 + 8 * k, 946 + 8 * k)) for k in range(3)]
    sourcegate = list(range(962, 986))
    carrierbrake = list(range(986, 1010))
    arrival = list(range(1010, 1024))
    def bias(ids, conductance):
        project(tonic, ids, conductance / 6.0)
    for cell in range(168):
        p['threshold'][cell] = -60.0
        p['reset'][cell] = -65.0
        p['tau_m'][cell] = 5.0
        p['input_weight'][cell] = 0.16
        p['graded_gain'][cell] = 10.0
    for cell in range(168, 234):
        kind[cell] = 'spike'
        p['threshold'][cell] = -60.0
        p['reset'][cell] = -65.0
        p['tau_m'][cell] = 5.0
        p['tau_e'][cell] = 1.0
        p['input_weight'][cell] = 1.0
    configure(tonic, 100.0, -60.0, 5.0, 1)
    for s in tonic:
        for d in tonic:
            connect(s, d, 0.10)
    for s in range(168, 226):
        for d in tonic:
            connect(s, d, 0.10)
    for s in range(84):
        for d in tonic:
            connect(s, d, 0.03)
    bias(list(range(168)), 0.10)
    for k in range(3):
        for h in range(2):
            configure(oscillatori[k][h], 26.0, -55.0, 80.0, -1)
            configure(oscillatore[k][h], 26.0, -55.0, 80.0, 1)
            polarity = 1.0 if h == 0 else -1.0
            for group in [oscillatori[k][h], oscillatore[k][h]]:
                bias(group, 0.200 + 0.004 * (1 - k) * polarity)
            for group in [oscillatori[(k + 1) % 3][h], oscillatore[(k + 1) % 3][h]]:
                project(oscillatori[k][h], group, 0.060)
                project(oscillatore[k][1 - h], group, 0.120)
    for k in range(3):
        configure(lifte[k], 60.0, -55.0, 5.0, 1)
        configure(lifti[k], 60.0, -55.0, 5.0, -1)
        configure(slowe[k], 60.0, -55.0, 80.0, 1)
        configure(slowi[k], 60.0, -55.0, 80.0, -1)
        phase = 0 if k < 2 else 1
        polarity = k if k < 2 else 0
        for group in [lifte[k], lifti[k], slowe[k], slowi[k]]:
            project(oscillatore[phase][polarity], group, 0.080)
            project(oscillatori[phase][1 - polarity], group, 0.040)
    cuefeatures = [[6, 13, 17, 20], [10, 15, 21, 22]]
    for k in range(2):
        configure(detectors[k], 40.0, -55.0, 80.0, 1)
        for antenna in range(2):
            for glomerulus in cuefeatures[k]:
                for d in detectors[k]:
                    connect(180 + 23 * antenna + glomerulus, d, 0.065)
        configure(memory[k], 50.0, -55.0, 40.0, 1)
        for s in memory[k]:
            for d in memory[k]:
                connect(s, d, 0.105 / (len(memory[k]) - 1))
        project(detectors[k], memory[k], 0.20)
        configure(memoryi[k], 40.0, -55.0, 15.0, -1)
        project(memory[k], memoryi[k], 0.12)
        project(memoryi[k], memory[1 - k], 0.08)
    sourcefeatures = [[4, 8, 11, 18], [2, 3, 7, 19]]
    sourcereceptors = []
    for antenna in range(2):
        for identity in range(2):
            for glomerulus in sourcefeatures[identity]:
                cell = 180 + 23 * antenna + glomerulus
                sourcereceptors.append(cell)
                kind[cell] = 'graded'
                p['threshold'][cell] = -60.0
                p['tau_m'][cell] = 80.0
                p['tau_e'][cell] = 20.0
                p['input_weight'][cell] = 0.50
                p['graded_gain'][cell] = 10.0
    bias(sourcereceptors, 0.10)
    receptorcarrier = 6.75
    receptordenominator = 1.10 + 0.010 * receptorcarrier
    receptorbaseline = 10.0 * (60.0 - 65.0 / receptordenominator)
    receptorslope = 6.50 / (receptordenominator * receptordenominator)
    odorweight = 0.10 / receptorslope
    odorbias = 0.20 + 0.020 * 0.10 * 4.0 * receptorcarrier - 0.020 * odorweight * 4.0 * receptorbaseline
    sourceweight = 0.060 / receptorslope
    sourcebias = 0.065 + 0.020 * 0.060 * 16.0 * receptorcarrier - 0.020 * sourceweight * 16.0 * receptorbaseline
    for antenna in range(2):
        for identity in range(2):
            group = odor[2 * antenna + identity]
            configure(group, 10.0, -60.0, 80.0, 1)
            bias(group, odorbias)
            for glomerulus in sourcefeatures[identity]:
                for d in group:
                    connect(180 + 23 * antenna + glomerulus, d, odorweight)
            project(memoryi[1 - identity], group, 0.18)
    configure(brake, 60.0, -55.0, 20.0, -1)
    bias(brake, 0.50)
    project(memoryi[0], brake, 0.15)
    project(memoryi[1], brake, 0.15)
    configure(sourcegate, 100.0, -55.0, 80.0, -1)
    bias(sourcegate, max(0.001, sourcebias))
    for s in sourcereceptors:
        for d in sourcegate:
            connect(s, d, sourceweight)
    configure(carrierbrake, 60.0, -55.0, 80.0, -1)
    bias(carrierbrake, 0.50)
    project(sourcegate, carrierbrake, 0.10)
    for phase in range(2):
        for antenna in range(2):
            index = 2 * phase + antenna
            configure(turn[index], 10.0, -55.0, 60.0, -1)
            configure(turne[index], 10.0, -55.0, 60.0, 1)
            for group in [turn[index], turne[index]]:
                bias(group, 0.12)
                project(odor[2 * antenna], group, 0.20)
                project(odor[2 * antenna + 1], group, 0.20)
                project(brake, group, 0.10)
                project(carrierbrake, group, 0.08)
                project(lifti[phase], group, 0.06)
    configure(looming, 50.0, -55.0, 20.0, -1)
    configure(loomingexc, 50.0, -55.0, 20.0, 1)
    for s in range(226, 234):
        for group in [looming, loomingexc]:
            for d in group:
                connect(s, d, 0.025)
    configure(arrivalinput, 40.0, -55.0, 80.0, 1)
    for group in odor:
        project(group, arrivalinput, 0.038)
    project(brake, arrivalinput, 0.10)
    configure(arrival, 30.0, -55.0, 80.0, -1)
    configure(arrivalexc, 30.0, -55.0, 80.0, 1)
    for group in [arrival, arrivalexc]:
        project(arrivalinput, group, 0.50)
        project(brake, group, 0.10)
    for s in arrivalexc:
        for d in arrivalexc:
            connect(s, d, 0.105 / (len(arrivalexc) - 1))
    project(arrivalexc, arrival, 0.105)
    for k in range(3):
        for h in range(2):
            for group in [oscillatori[k][h], oscillatore[k][h]]:
                project(looming, group, 0.18)
                project(arrival, group, 1.0)
        for group in [lifte[k], lifti[k], slowe[k], slowi[k]]:
            project(looming, group, 0.12)
            project(arrival, group, 0.60)
    for k in range(4):
        for group in [turn[k], turne[k]]:
            project(looming, group, 0.15)
            project(arrival, group, 0.60)
    jacobian = np.asarray(context['foot_jacobian_mm_per_rad'])
    footpositions = np.asarray(context['neutral_foot_positions_body_mm'])
    weight = float(context['body_weight_uN'])
    motorcells = np.asarray(context['motor_pool_cells'])
    sensorbaseline = 10.0 * (60.0 - 65.0 / 1.228)
    sensorderivative = 10.0 * 65.0 * 0.0032 * 60.0 / (1.228 * 1.228)
    angularfrequency = 2.0 * np.pi * 2.4
    positiongain = 6.0
    velocitygain = 0.20
    stride = 0.30
    lifttime = 0.075
    gravityfactor = 1.05
    transferfactor = 1.00
    motorgain = 12.0
    phases = [0, 1, 0, 1, 0, 1]
    loadfractions = [0.08, 0.20, 0.22]
    def balanced_drive(excitatory, inhibitory, positive, negative, coefficient, denominator):
        magnitude = abs(coefficient) * denominator / 2.88
        if coefficient > 0.0:
            project(excitatory, positive, magnitude)
            project(inhibitory, negative, magnitude)
        elif coefficient < 0.0:
            project(excitatory, negative, magnitude)
            project(inhibitory, positive, magnitude)
    for leg in range(6):
        j = jacobian[leg, :, 7 * leg:7 * leg + 7]
        gram = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                gram[a, b] = np.sum(j[a] * j[b])
                if a == b:
                    gram[a, b] += 0.20
        a = gram[0, 0]
        b = gram[0, 1]
        c = gram[0, 2]
        d = gram[1, 1]
        e = gram[1, 2]
        f = gram[2, 2]
        cof = np.array([[d * f - e * e, c * e - b * f, b * e - c * d],
                        [c * e - b * f, a * f - c * c, b * c - a * e],
                        [b * e - c * d, b * c - a * e, a * d - b * b]])
        determinant = a * cof[0, 0] + b * cof[0, 1] + c * cof[0, 2]
        inversegram = cof / determinant
        phase = phases[leg]
        side = 1.0 if leg < 3 else -1.0
        liftheight = [0.30, 0.32, 0.34][leg % 3]
        polarity = 1.0 if phase == 0 else -1.0
        xb = np.array([0.0, -1.0, 1.0]) * polarity
        zb = np.array([2.0, -1.0, -1.0]) * polarity
        for local in range(7):
            joint = 7 * leg + local
            xmap = float(np.sum(j[:, local] * inversegram[:, 0]))
            ymap = float(np.sum(j[:, local] * inversegram[:, 1]))
            zmap = float(np.sum(j[:, local] * inversegram[:, 2]))
            gravitytorque = -float(j[2, local]) * weight * loadfractions[leg % 3]
            positionwave = xmap * stride * xb / np.sqrt(3.0)
            velocitywave = angularfrequency * xmap * stride * zb / 3.0
            coefficients = ((10.0 + positiongain) * positionwave + (0.50 + velocitygain) * velocitywave) / 300.0
            liftcoefficient = ((10.0 + positiongain) * liftheight * zmap + (0.50 + velocitygain) * liftheight * zmap / lifttime - gravityfactor * gravitytorque) / 300.0
            slowcoefficient = -(0.50 + velocitygain) * liftheight * zmap / (lifttime * 300.0)
            supportcoefficient = transferfactor * gravitytorque / 300.0
            turncoefficient = 0.060 * float(j[0, local]) * side
            load = 100.0 * float(np.sum(np.abs(coefficients))) + 50.0 * (abs(liftcoefficient) + abs(slowcoefficient) + abs(supportcoefficient)) + 30.0 * abs(turncoefficient)
            denominator = (65.0 / 51.0) / max(0.25, 1.0 - 80.0 * load / (51.0 * 144.0))
            meani = denominator * load / 144.0
            excitatoryslope = 612.0 / denominator
            angleweight = positiongain / (0.30 * excitatoryslope * 0.020 * sensorderivative)
            velocityweight = velocitygain / (0.30 * excitatoryslope * 0.020 * (sensorderivative / 30.0))
            basee = 14.0 / 51.0 - (22.0 / 51.0) * meani - 0.020 * sensorbaseline * (angleweight + velocityweight)
            extension = (-1.40 - float(footpositions[leg, 2])) * zmap + 0.10 * side * ymap
            statictorque = gravityfactor * gravitytorque + (10.0 + positiongain) * extension
            holdtorque = gravityfactor * gravitytorque + 10.0 * extension
            gravitybias = statictorque / (0.30 * excitatoryslope)
            positive = list(motorcells[2 * joint])
            negative = list(motorcells[2 * joint + 1])
            for group, direction in [(positive, 1.0), (negative, -1.0)]:
                configure(group, motorgain, -60.0, 5.0, 1)
                for cell in group:
                    p['tau_i'][cell] = 20.0
                bias(group, max(0.002, basee + direction * gravitybias))
                holdvoltage = -51.0 + direction * holdtorque / (0.30 * motorgain)
                holdinhibition = 3.0
                holdexcitation = holdinhibition * (80.0 / abs(holdvoltage) - 1.0)
                project(looming, group, holdinhibition / 6.0)
                project(loomingexc, group, holdexcitation / 6.0)
                arrivalinhibition = 12.0
                arrivalexcitation = arrivalinhibition * (80.0 / abs(holdvoltage) - 1.0)
                project(arrival, group, arrivalinhibition / 6.0)
                project(arrivalexc, group, arrivalexcitation / 6.0)
            for cell in positive:
                connect(2 * joint + 1, cell, angleweight)
                connect(85 + 2 * joint, cell, velocityweight)
            for cell in negative:
                connect(2 * joint, cell, angleweight)
                connect(84 + 2 * joint, cell, velocityweight)
            for k in range(3):
                balanced_drive(oscillatore[k][0], oscillatori[k][0], positive, negative, float(coefficients[k]), denominator)
                balanced_drive(oscillatore[k][1], oscillatori[k][1], positive, negative, -float(coefficients[k]), denominator)
            balanced_drive(lifte[phase], lifti[phase], positive, negative, liftcoefficient, denominator)
            balanced_drive(slowe[phase], slowi[phase], positive, negative, slowcoefficient, denominator)
            balanced_drive(lifte[1 - phase], lifti[1 - phase], positive, negative, supportcoefficient, denominator)
            for antenna in range(2):
                coefficient = turncoefficient * (1.0 if antenna == 0 else -1.0)
                index = 2 * phase + antenna
                balanced_drive(turne[index], turn[index], positive, negative, coefficient, denominator)
    sources = []
    destinations = []
    weights = []
    for pair, magnitude in edges.items():
        sources.append(pair[0])
        destinations.append(pair[1])
        weights.append(min(10.0, magnitude))
    return {
        'kind': kind,
        'signs': signs,
        'parameters': p,
        'sources': np.array(sources, dtype=np.int32),
        'destinations': np.array(destinations, dtype=np.int32),
        'weights': np.array(weights, dtype=np.float64)
    }
