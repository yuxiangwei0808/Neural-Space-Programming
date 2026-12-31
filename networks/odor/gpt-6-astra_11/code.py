def build():
    neurons = []
    synapses = []
    inputs = []

    def neuron(kind, bias=0.0, tau=0.1):
        index = len(neurons)
        neurons.append({'type': kind, 'tau': tau, 'bias': bias})
        return index

    def connect(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    def mirror(source):
        destination = neuron('I')
        connect(source, destination, 1.0)
        return destination

    trace = []
    for receptor in range(36):
        cell = neuron('E')
        trace.append(cell)
        connect(cell, cell, 1.0)
        for receptorPort in range(36):
            weight = -0.3
            if receptorPort == receptor:
                weight = 11.7
            port(receptorPort, cell, weight)

    sensory = []
    for side in range(2):
        row = []
        for receptor in range(36):
            cell = neuron('E', -8.0)
            port(36 * side + receptor, cell, 12.0)
            row.append(cell)
        sensory.append(row)

    outcome = []
    for valence in range(2):
        cell = neuron('E')
        connect(cell, cell, 1.0)
        port(72 + valence, cell, 12.0)
        port(73 - valence, cell, -12.0)
        outcome.append(cell)

    learning = neuron('E', -1.0)
    connect(learning, learning, 4.0)
    port(72, learning, 12.0)
    port(73, learning, 12.0)
    for receptor in range(36):
        port(receptor, learning, -4.0)

    selected = []
    selectedInhibition = []
    occupied = []
    occupiedInhibition = []
    for slot in range(4):
        cell = neuron('E', -1.0)
        connect(cell, cell, 4.0)
        for receptor in range(36):
            port(receptor, cell, -4.0)
        selected.append(cell)
        selectedInhibition.append(mirror(cell))
        flag = neuron('E', -1.0, 0.3)
        connect(flag, flag, 4.0)
        connect(cell, flag, 4.0)
        occupied.append(flag)
        occupiedInhibition.append(mirror(flag))

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            cell = neuron('E', -5.0)
            connect(cell, cell, 8.0)
            connect(trace[receptor], cell, 4.0)
            connect(selected[slot], cell, 4.0)
            row.append(cell)
        memories.append(row)

    matches = []
    matchInhibition = []
    for slot in range(4):
        conjunctions = []
        for receptor in range(36):
            cell = neuron('E', -8.0)
            connect(trace[receptor], cell, 6.0)
            connect(memories[slot][receptor], cell, 6.0)
            conjunctions.append(cell)
        positive = neuron('E', -7.0)
        negative = neuron('I', -7.0)
        for cell in conjunctions:
            connect(cell, positive, 1.5)
            connect(cell, negative, 1.5)
        matches.append(positive)
        matchInhibition.append(negative)

    novel = neuron('E', 1.0)
    for cell in matchInhibition:
        connect(cell, novel, -2.0)

    for slot in range(4):
        priority = neuron('E', 1.0 - 2.0 * slot)
        for earlier in range(slot):
            connect(occupied[earlier], priority, 2.0)
        connect(occupiedInhibition[slot], priority, -2.0)
        allocation = neuron('E', -3.0)
        connect(priority, allocation, 2.0)
        connect(novel, allocation, 2.0)
        candidate = neuron('E')
        connect(matches[slot], candidate, 1.0)
        connect(allocation, candidate, 1.0)
        trigger = neuron('E', -5.0)
        connect(learning, trigger, 4.0)
        connect(candidate, trigger, 4.0)
        for inhibitor in selectedInhibition:
            connect(inhibitor, trigger, -4.0)
        connect(trigger, selected[slot], 4.0)

    values = []
    valueInhibition = []
    for slot in range(4):
        value = neuron('E')
        connect(value, value, 1.0)
        positive = neuron('E', -5.0)
        negative = neuron('I', -5.0)
        connect(selected[slot], positive, 4.0)
        connect(outcome[0], positive, 4.0)
        connect(selected[slot], negative, 4.0)
        connect(outcome[1], negative, 4.0)
        connect(positive, value, 8.0)
        connect(negative, value, -8.0)
        values.append(value)
        valueInhibition.append(mirror(value))

    scores = []
    scoreInhibition = []
    counts = []
    for side in range(2):
        count = neuron('I')
        for receptor in range(36):
            connect(sensory[side][receptor], count, 1.0 / 12.0)
        counts.append(count)
        positiveRow = []
        negativeRow = []
        for slot in range(4):
            positive = neuron('E')
            negative = neuron('I')
            for receptor in range(36):
                conjunction = neuron('E', -8.0)
                connect(sensory[side][receptor], conjunction, 6.0)
                connect(memories[slot][receptor], conjunction, 6.0)
                connect(conjunction, positive, 1.0 / 6.0)
                connect(conjunction, negative, 1.0 / 6.0)
            positiveRow.append(positive)
            negativeRow.append(negative)
        scores.append(positiveRow)
        scoreInhibition.append(negativeRow)

    appetitive = []
    appetitiveInhibition = []
    aversive = []
    aversiveInhibition = []
    permitted = []
    for side in range(2):
        positiveEvidence = []
        negativeEvidence = []
        proximity = []
        for slot in range(4):
            winner = neuron('E', 1.0)
            for competitor in range(4):
                if competitor != slot:
                    greater = neuron('I', -0.5)
                    connect(scores[side][competitor], greater, 12.0)
                    connect(scoreInhibition[side][slot], greater, -12.0)
                    connect(greater, winner, -2.0)
            positive = neuron('E', -5.0)
            connect(winner, positive, 4.0)
            connect(values[slot], positive, 4.0)
            positiveEvidence.append(positive)
            negative = neuron('E', -1.0)
            connect(winner, negative, 4.0)
            connect(valueInhibition[slot], negative, -4.0)
            negativeEvidence.append(negative)
            close = neuron('E', -3.0)
            connect(scores[side][slot], close, 12.0)
            connect(counts[side], close, -12.0)
            proximity.append(close)

        positive = neuron('E')
        positiveCopy = neuron('I')
        negative = neuron('E')
        negativeCopy = neuron('I')
        for cell in positiveEvidence:
            connect(cell, positive, 2.0)
            connect(cell, positiveCopy, 2.0)
        for cell in negativeEvidence:
            connect(cell, negative, 2.0)
            connect(cell, negativeCopy, 2.0)
        appetitive.append(positive)
        appetitiveInhibition.append(positiveCopy)
        aversive.append(negative)
        aversiveInhibition.append(negativeCopy)
        permit = neuron('E')
        for cell in proximity:
            connect(cell, permit, 2.0)
        port(74, permit, 2.0)
        permitted.append(permit)

    outputs = []
    for side in range(2):
        other = 1 - side
        cell = neuron('E', -7.0)
        connect(appetitive[side], cell, 2.0)
        connect(aversive[other], cell, 2.0)
        connect(permitted[0], cell, 2.0)
        connect(permitted[1], cell, 2.0)
        connect(aversiveInhibition[side], cell, -4.0)
        connect(appetitiveInhibition[other], cell, -4.0)
        outputs.append(cell)

    return {'neurons': neurons, 'synapses': synapses, 'inputs': inputs, 'outputs': outputs}
