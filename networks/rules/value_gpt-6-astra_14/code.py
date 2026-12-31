def build():
    neurons = []
    synapses = []
    inputs = []

    def unit(kind, bias=0.0, tau=0.1):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def connect(source, destination, weight):
        synapses.append([source, destination, weight])

    def drive(port, destination, weight):
        inputs.append([port, destination, weight])

    cues = []
    for port in range(72):
        cell = unit("E", -8.0)
        drive(port, cell, 12.0)
        cues.append(cell)

    differences = []
    for receptor in range(36):
        for side in range(2):
            cell = unit("I", -3.0)
            drive(receptor + 36 * side, cell, 6.0)
            drive(receptor + 36 * (1 - side), cell, -8.0)
            differences.append(cell)

    present = unit("E", -3.0)
    for receptor in range(36):
        drive(receptor, present, 1.0)
    conditioning = unit("E", -3.0)
    connect(present, conditioning, 4.0)
    for cell in differences:
        connect(cell, conditioning, -12.0)
    timer = unit("E", 0.0, 0.2)
    connect(conditioning, timer, 1.0)
    ready = unit("E", -8.0)
    connect(timer, ready, 12.0)

    patterns = []
    for memory in range(4):
        pattern = []
        for receptor in range(36):
            cell = unit("E", -4.0)
            connect(cell, cell, 8.0)
            connect(cues[receptor], cell, 3.0)
            pattern.append(cell)
        patterns.append(pattern)

    scores = [[], []]
    scoreblocks = [[], []]
    counts = []
    for side in range(2):
        count = unit("I")
        counts.append(count)
        for receptor in range(36):
            connect(cues[36 * side + receptor], count, 1.0 / 12.0)
        for memory in range(4):
            positive = unit("E")
            negative = unit("I")
            scores[side].append(positive)
            scoreblocks[side].append(negative)
            for receptor in range(36):
                detector = unit("E", -8.0)
                connect(patterns[memory][receptor], detector, 8.0)
                drive(36 * side + receptor, detector, 4.0)
                connect(detector, positive, 1.0 / 6.0)
                connect(detector, negative, 1.0 / 6.0)

    known = []
    knownblocks = []
    for memory in range(4):
        positive = unit("E", -8.0)
        negative = unit("I", -8.0)
        connect(scores[0][memory], positive, 10.0)
        connect(scores[0][memory], negative, 10.0)
        known.append(positive)
        knownblocks.append(negative)

    filled = []
    values = []
    valueblocks = []
    for memory in range(4):
        occupied = unit("E", -4.0)
        connect(occupied, occupied, 8.0)
        occupiedblock = unit("I")
        connect(occupied, occupiedblock, 1.0)
        filled.append(occupied)

        value = unit("E", -4.0)
        connect(value, value, 8.0)
        valueblock = unit("I")
        connect(value, valueblock, 1.0)
        values.append(value)
        valueblocks.append(valueblock)

        if memory == 0:
            candidate = unit("E", 1.0)
        else:
            candidate = unit("E", -3.0)
            connect(filled[memory - 1], candidate, 4.0)
        connect(occupiedblock, candidate, -12.0)

        writing = unit("E", -6.0)
        connect(ready, writing, 4.0)
        connect(candidate, writing, 4.0)
        connect(known[memory], writing, 4.0)
        for other in range(4):
            if other != memory:
                connect(knownblocks[other], writing, -12.0)
        for receptor in range(36):
            connect(writing, patterns[memory][receptor], 3.0)

        trace = unit("E", 0.0, 1.0)
        connect(writing, trace, 1.0)
        reward = unit("E", -8.0)
        punishment = unit("E", -8.0)
        punishmentblock = unit("I", -8.0)
        connect(trace, reward, 6.0)
        connect(trace, punishment, 6.0)
        connect(trace, punishmentblock, 6.0)
        drive(72, reward, 7.2)
        drive(73, punishment, 7.2)
        drive(73, punishmentblock, 7.2)
        connect(reward, occupied, 12.0)
        connect(punishment, occupied, 12.0)
        connect(reward, value, 12.0)
        connect(punishmentblock, value, -12.0)

    choices = [[], []]
    vetoes = []
    for side in range(2):
        nearby = []
        positivepair = []
        negativepair = []
        for memory in range(4):
            comparisons = []
            for other in range(4):
                if other != memory:
                    comparison = unit("E", -1.0)
                    connect(scores[side][memory], comparison, 12.0)
                    connect(scoreblocks[side][other], comparison, -12.0)
                    comparisons.append(comparison)

            best = unit("E", -8.0)
            leading = unit("E", -5.0)
            for comparison in comparisons:
                connect(comparison, best, 4.0)
                connect(comparison, leading, 3.0)

            close = unit("E", -3.0)
            connect(scores[side][memory], close, 12.0)
            connect(counts[side], close, -12.0)
            near = unit("I", -6.0)
            connect(best, near, 4.0)
            connect(close, near, 4.0)
            nearby.append(near)

            positive = unit("E", -6.0)
            connect(leading, positive, 4.0)
            connect(values[memory], positive, 4.0)
            positivepair.append(positive)
            negative = unit("E", -2.0)
            connect(leading, negative, 4.0)
            connect(valueblocks[memory], negative, -4.0)
            negativepair.append(negative)

            choice = unit("E", -6.0)
            connect(best, choice, 4.0)
            connect(values[memory], choice, 4.0)
            choices[side].append(choice)

        farpositive = unit("I", -8.0)
        farnegative = unit("I", -8.0)
        drive(74, farpositive, 4.0)
        drive(74, farnegative, 4.0)
        for cell in positivepair:
            connect(cell, farpositive, 4.0)
        for cell in negativepair:
            connect(cell, farnegative, 4.0)

        veto = unit("I", 1.0)
        for cell in nearby:
            connect(cell, veto, -4.0)
        connect(farpositive, veto, -4.0)
        connect(farnegative, veto, -4.0)
        vetoes.append(veto)

    outputs = []
    for side in range(2):
        output = unit("E", -4.0)
        for cell in choices[side]:
            connect(cell, output, 8.0)
        for veto in vetoes:
            connect(veto, output, -6.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}