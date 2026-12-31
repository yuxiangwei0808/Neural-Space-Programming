def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": float(bias)})
        return index

    def link(source, destination, weight):
        synapses.append([source, destination, float(weight)])

    def port(source, destination, weight):
        inputs.append([source, destination, float(weight)])

    constant = cell("I", 1)
    receptors = []
    for side in range(2):
        row = []
        for receptor in range(36):
            node = cell("E", -4)
            port(36 * side + receptor, node, 12)
            row.append(node)
        receptors.append(row)

    present = cell("E", 0)
    clearing = cell("I", 0)
    for receptor in range(36):
        port(receptor, present, 2)
        port(receptor, clearing, 2)

    trace = []
    for receptor in range(36):
        node = cell("E", -0.5)
        link(node, node, 2)
        link(receptors[0][receptor], node, 6)
        link(clearing, node, -3)
        trace.append(node)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            node = cell("E", -4)
            link(node, node, 8)
            link(trace[receptor], node, 3)
            row.append(node)
        memories.append(row)

    occupied = []
    occupiedcopy = []
    for slot in range(4):
        node = cell("E", -4)
        copy = cell("I", 0)
        link(node, node, 8)
        link(node, copy, 1)
        occupied.append(node)
        occupiedcopy.append(copy)

    available = []
    for slot in range(4):
        if slot == 0:
            node = cell("E", 1)
        else:
            node = cell("E", -3)
            link(occupied[slot - 1], node, 4)
        link(occupiedcopy[slot], node, -4)
        available.append(node)

    exact = []
    for slot in range(4):
        detector = cell("E", -8)
        for receptor in range(36):
            conjunction = cell("E", -4)
            link(memories[slot][receptor], conjunction, 3)
            link(trace[receptor], conjunction, 3)
            link(conjunction, detector, 1.5)
        exact.append(detector)

    familiar = cell("I", 0)
    for slot in range(4):
        link(exact[slot], familiar, 4)

    values = []
    for slot in range(4):
        selector = cell("E", -4)
        link(exact[slot], selector, 6)
        link(available[slot], selector, 3)
        link(familiar, selector, -2)
        link(present, selector, 3)

        eligibility = cell("E", -0.5)
        link(eligibility, eligibility, 2)
        link(selector, eligibility, 6)
        link(clearing, eligibility, -3)

        writing = cell("E", -7)
        link(eligibility, writing, 6)
        port(72, writing, 6)
        port(73, writing, 6)
        link(writing, occupied[slot], 6)
        for receptor in range(36):
            link(writing, memories[slot][receptor], 3)

        reward = cell("E", -7)
        link(eligibility, reward, 6)
        port(72, reward, 6)

        punishment = cell("I", -7)
        link(eligibility, punishment, 6)
        port(73, punishment, 6)

        value = cell("E", -0.5)
        link(value, value, 2)
        link(reward, value, 6)
        link(punishment, value, -6)
        values.append(value)

    outputs = []
    for side in range(2):
        count = cell("I", 0)
        for receptor in range(36):
            link(receptors[side][receptor], count, 1 / 12)

        scores = []
        scorecopies = []
        for slot in range(4):
            score = cell("E", 0.5)
            copy = cell("I", 0.5)
            link(count, score, -1)
            link(count, copy, -1)
            for receptor in range(36):
                conjunction = cell("E", -4)
                link(memories[slot][receptor], conjunction, 3)
                link(receptors[side][receptor], conjunction, 3)
                link(conjunction, score, 1 / 6)
                link(conjunction, copy, 1 / 6)
            scores.append(score)
            scorecopies.append(copy)

        choices = []
        for slot in range(4):
            winner = cell("E", 1)
            for other in range(4):
                if other != slot:
                    competitor = cell("I", 0.65)
                    link(scores[other], competitor, 12)
                    link(scorecopies[slot], competitor, -12)
                    link(competitor, winner, -4)

            confidence = cell("E", -8)
            link(scores[slot], confidence, 12)
            link(constant, confidence, -1)
            port(74, confidence, 3)

            choice = cell("E", -7)
            link(winner, choice, 3)
            link(confidence, choice, 3)
            link(values[slot], choice, 3)
            choices.append(choice)

        output = cell("E", 0)
        for slot in range(4):
            link(choices[slot], output, 1)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
