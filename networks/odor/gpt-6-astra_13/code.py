def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias=0.0, tau=0.1):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def connect(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    def latch():
        index = cell("E", -0.5)
        connect(index, index, 2.0)
        return index

    constant = cell("I", 1.0)
    cue = cell("E")
    cuei = cell("I")
    for receptor in range(36):
        port(receptor, cue, 1.0)
        port(receptor, cuei, 1.0)

    sensory = []
    counts = []
    for side in range(2):
        row = []
        count = cell("I")
        for receptor in range(36):
            index = cell("E", -4.0)
            port(36 * side + receptor, index, 12.0)
            connect(index, count, 1.0 / 12.0)
            row.append(index)
        sensory.append(row)
        counts.append(count)

    cache = []
    for receptor in range(36):
        index = latch()
        connect(sensory[0][receptor], index, 6.0)
        connect(cuei, index, -4.0)
        cache.append(index)

    traces = []
    for outcome in range(2):
        index = cell("E", 0.0, 1.0)
        port(72 + outcome, index, 1.0)
        traces.append(index)

    occupied = []
    occupiedi = []
    values = []
    valuesi = []
    memories = []
    for slot in range(4):
        occupancy = latch()
        occupancyi = cell("I")
        connect(occupancy, occupancyi, 1.0)
        occupied.append(occupancy)
        occupiedi.append(occupancyi)
        value = latch()
        valuei = cell("I")
        connect(value, valuei, 1.0)
        values.append(value)
        valuesi.append(valuei)
        row = []
        for receptor in range(36):
            row.append(latch())
        memories.append(row)

    scores = []
    scoresi = []
    for side in range(2):
        row = []
        rowi = []
        for slot in range(4):
            score = cell("E")
            scorei = cell("I")
            for receptor in range(36):
                detector = cell("E", -5.0)
                connect(memories[slot][receptor], detector, 5.0)
                port(36 * side + receptor, detector, 4.0)
                connect(detector, score, 1.0 / 6.0)
                connect(detector, scorei, 1.0 / 6.0)
            row.append(score)
            rowi.append(scorei)
        scores.append(row)
        scoresi.append(rowi)

    exact = []
    exacti = []
    for slot in range(4):
        match = cell("E", -8.0)
        matchi = cell("I", -8.0)
        connect(scores[0][slot], match, 12.0)
        connect(scores[0][slot], matchi, 12.0)
        connect(constant, match, -2.0)
        connect(constant, matchi, -2.0)
        exact.append(match)
        exacti.append(matchi)

    selected = []
    for slot in range(4):
        available = cell("E", 1.0 - 2.0 * slot)
        connect(occupiedi[slot], available, -2.0)
        for previous in range(slot):
            connect(occupied[previous], available, 2.0)
        candidate = cell("E", -3.0)
        connect(available, candidate, 2.0)
        connect(exact[slot], candidate, 2.0)
        connect(cue, candidate, 2.0)
        for other in range(4):
            if other != slot:
                connect(exacti[other], candidate, -2.0)
        selection = latch()
        connect(candidate, selection, 6.0)
        connect(cuei, selection, -4.0)
        selected.append(selection)

    for slot in range(4):
        write = cell("E", -5.4)
        writei = cell("I", -5.4)
        connect(selected[slot], write, 4.0)
        connect(selected[slot], writei, 4.0)
        for outcome in range(2):
            connect(traces[outcome], write, 12.0)
            connect(traces[outcome], writei, 12.0)
        connect(write, occupied[slot], 4.0)
        positive = cell("E", -5.4)
        negative = cell("I", -5.4)
        connect(selected[slot], positive, 4.0)
        connect(selected[slot], negative, 4.0)
        connect(traces[0], positive, 12.0)
        connect(traces[1], negative, 12.0)
        connect(positive, values[slot], 4.0)
        connect(negative, values[slot], -4.0)
        for receptor in range(36):
            setter = cell("E", -2.0)
            connect(cache[receptor], setter, 2.0)
            connect(write, setter, 2.0)
            connect(setter, memories[slot][receptor], 6.0)
            connect(writei, memories[slot][receptor], -4.0)

    outputs = []
    for side in range(2):
        output = cell("E")
        outputs.append(output)
        for slot in range(4):
            confidence = cell("E", -3.0)
            connect(scores[side][slot], confidence, 12.0)
            connect(counts[side], confidence, -12.0)
            port(74, confidence, 2.0)
            positive = cell("E", -5.0)
            negative = cell("I", -3.0)
            connect(values[slot], positive, 2.0)
            connect(valuesi[slot], negative, -2.0)
            connect(occupied[slot], positive, 2.0)
            connect(occupied[slot], negative, 2.0)
            connect(confidence, positive, 2.0)
            connect(confidence, negative, 2.0)
            for other in range(4):
                if other != slot:
                    stronger = cell("I", -0.5)
                    connect(scores[side][other], stronger, 12.0)
                    connect(scoresi[side][slot], stronger, -12.0)
                    connect(stronger, positive, -4.0)
                    connect(stronger, negative, -4.0)
            connect(positive, output, 1.0)
            connect(negative, output, -4.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
