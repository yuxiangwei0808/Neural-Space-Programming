def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias=0.0):
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return len(neurons) - 1

    def wire(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    counts = []
    for side in range(2):
        row = []
        for receptor in range(36):
            unit = cell("I", -4.0)
            port(36 * side + receptor, unit, 12.0)
            row.append(unit)
        counts.append(row)

    condition = cell("E", -1.0)
    for receptor in range(36):
        port(receptor, condition, 0.5)
        for side in range(2):
            difference = cell("I", -5.0)
            port(36 * side + receptor, difference, 12.0)
            port(36 * (1 - side) + receptor, difference, -12.0)
            wire(difference, condition, -12.0)
    qualified = cell("E", -7.0)
    ready = cell("E", -2.0)
    wire(condition, qualified, 8.0)
    wire(qualified, ready, 4.0)

    outcome = cell("E")
    delayed = cell("E", -4.0)
    reset = cell("I", -1.5)
    port(72, outcome, 12.0)
    port(73, outcome, 12.0)
    wire(outcome, delayed, 5.0)
    wire(delayed, reset, 4.0)

    busy = cell("I", -0.2)
    recognized = cell("I")
    memories = []
    eligibility = []
    occupied = []
    occupiedinhib = []
    values = []
    valueinhib = []

    for slot in range(4):
        active = cell("E", -0.5)
        wire(active, active, 2.0)
        wire(reset, active, -12.0)
        wire(active, busy, 2.0)
        eligibility.append(active)

        filled = cell("E", -0.5)
        filledinhib = cell("I", -0.5)
        occupied.append(filled)
        occupiedinhib.append(filledinhib)
        for target in [filled, filledinhib]:
            wire(filled, target, 2.0)
            wire(active, target, 12.0)

        positive = cell("E", -7.0)
        negative = cell("I", -7.0)
        wire(active, positive, 4.0)
        wire(active, negative, 4.0)
        port(72, positive, 6.0)
        port(73, negative, 6.0)
        value = cell("E", -0.5)
        inverse = cell("I", -0.5)
        values.append(value)
        valueinhib.append(inverse)
        for target in [value, inverse]:
            wire(value, target, 2.0)
            wire(positive, target, 12.0)
            wire(negative, target, -12.0)

        pattern = []
        for receptor in range(36):
            bit = cell("E", -0.5)
            write = cell("E", -7.0)
            wire(bit, bit, 2.0)
            wire(write, bit, 12.0)
            wire(active, write, 4.0)
            port(receptor, write, 6.0)
            pattern.append(bit)
        memories.append(pattern)

    scores = []
    scoreinhib = []
    for side in range(2):
        row = []
        inhibitoryrow = []
        for slot in range(4):
            score = cell("E", 0.375)
            inverse = cell("I", 0.375)
            row.append(score)
            inhibitoryrow.append(inverse)
            for receptor in range(36):
                intersection = cell("E", -7.0)
                wire(memories[slot][receptor], intersection, 4.0)
                port(36 * side + receptor, intersection, 6.0)
                for target in [score, inverse]:
                    wire(intersection, target, 0.125)
                    wire(counts[side][receptor], target, -0.0625)
        scores.append(row)
        scoreinhib.append(inhibitoryrow)

    for slot in range(4):
        match = cell("E", -8.0)
        wire(scores[0][slot], match, 12.0)
        wire(match, recognized, 1.0)
        existing = cell("E", -7.0)
        wire(ready, existing, 4.0)
        wire(match, existing, 4.0)
        wire(busy, existing, -12.0)
        wire(existing, eligibility[slot], 12.0)
        if slot == 0:
            novel = cell("E", -3.0)
        else:
            novel = cell("E", -7.0)
            wire(occupied[slot - 1], novel, 4.0)
        wire(ready, novel, 4.0)
        wire(occupiedinhib[slot], novel, -4.0)
        wire(recognized, novel, -4.0)
        wire(busy, novel, -12.0)
        wire(novel, eligibility[slot], 12.0)

    appetitive = []
    aversive = []
    validity = []
    for side in range(2):
        approw = []
        avrow = []
        valid = cell("E")
        validity.append(valid)
        unanimousapp = cell("E", -3.5)
        unanimousav = cell("E", -3.5)
        for slot in range(4):
            nearest = cell("E", 1.0)
            firsttwo = cell("E", 3.0)
            for rival in range(4):
                if rival != slot:
                    superior = cell("I", 0.5)
                    wire(scores[side][rival], superior, 12.0)
                    wire(scoreinhib[side][slot], superior, -12.0)
                    wire(superior, nearest, -2.0)
                    wire(superior, firsttwo, -2.0)
            familiar = cell("E", -6.5)
            wire(scores[side][slot], familiar, 12.0)
            accepted = cell("E", -2.0)
            wire(nearest, accepted, 2.0)
            wire(familiar, accepted, 2.0)
            wire(accepted, valid, 2.0)

            app = cell("E", -2.0)
            av = cell("E")
            wire(nearest, app, 2.0)
            wire(values[slot], app, 2.0)
            wire(nearest, av, 2.0)
            wire(valueinhib[slot], av, -2.0)
            approw.append(app)
            avrow.append(av)

            topapp = cell("E", -2.0)
            topav = cell("E")
            wire(firsttwo, topapp, 2.0)
            wire(values[slot], topapp, 2.0)
            wire(firsttwo, topav, 2.0)
            wire(valueinhib[slot], topav, -2.0)
            wire(topapp, unanimousapp, 3.0)
            wire(topav, unanimousav, 3.0)

        for agreement in [unanimousapp, unanimousav]:
            contextual = cell("E", -4.0)
            wire(agreement, contextual, 4.0)
            port(74, contextual, 4.0)
            wire(contextual, valid, 2.0)
        appetitive.append(approw)
        aversive.append(avrow)

    outputs = []
    for side in range(2):
        output = cell("E", -6.3)
        for slot in range(4):
            wire(appetitive[side][slot], output, 2.0)
            wire(aversive[1 - side][slot], output, 2.0)
        for valid in validity:
            wire(valid, output, 2.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}