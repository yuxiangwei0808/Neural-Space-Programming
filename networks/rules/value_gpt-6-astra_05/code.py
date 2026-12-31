def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias=0.0):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": float(bias)})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, float(weight)])

    def port(source, destination, weight):
        inputs.append([source, destination, float(weight)])

    def latch():
        index = cell("E", -0.5)
        edge(index, index, 2)
        return index

    def inverse(source):
        index = cell("I")
        edge(source, index, 1)
        return index

    receptors = []
    for side in range(2):
        row = []
        for receptor in range(36):
            index = cell("E")
            port(36 * side + receptor, index, 12)
            row.append(index)
        receptors.append(row)

    cue = cell("E")
    cueInhibition = cell("I")
    for receptor in range(36):
        port(receptor, cue, 12)
        port(receptor, cueInhibition, 12)

    trace = []
    for receptor in range(36):
        index = latch()
        edge(receptors[0][receptor], index, 6)
        edge(cueInhibition, index, -4)
        trace.append(index)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            row.append(latch())
        memories.append(row)

    outcomeValue = latch()
    port(72, outcomeValue, 12)
    port(73, outcomeValue, -12)

    values = []
    valueInhibition = []
    occupied = []
    occupiedInhibition = []
    matches = []
    matchInhibition = []
    for slot in range(4):
        index = latch()
        values.append(index)
        valueInhibition.append(inverse(index))
        index = latch()
        occupied.append(index)
        occupiedInhibition.append(inverse(index))
        index = latch()
        edge(cueInhibition, index, -4)
        matches.append(index)
        matchInhibition.append(inverse(index))

    allocation = []
    writes = []
    writeInhibition = []
    for slot in range(4):
        allocation.append(cell("E", 1 - 2 * slot))
        index = cell("E", -8)
        edge(index, index, 2)
        port(72, index, 8)
        port(73, index, 8)
        edge(allocation[slot], index, 6)
        edge(matches[slot], index, 6)
        writes.append(index)
        writeInhibition.append(inverse(index))

    busy = cell("I")
    for slot in range(4):
        edge(writes[slot], busy, 12)
        edge(writes[slot], occupied[slot], 4)
        edge(busy, allocation[slot], -4)
        edge(occupiedInhibition[slot], allocation[slot], -2)
        for earlier in range(slot):
            edge(occupied[earlier], allocation[slot], 2)
        for other in range(4):
            edge(matchInhibition[other], allocation[slot], -4)

    for slot in range(4):
        for receptor in range(36):
            gate = cell("E", -6)
            edge(trace[receptor], gate, 6)
            edge(writes[slot], gate, 6)
            edge(gate, memories[slot][receptor], 6)
            edge(writeInhibition[slot], memories[slot][receptor], -4)
        gate = cell("E", -6)
        edge(outcomeValue, gate, 6)
        edge(writes[slot], gate, 6)
        edge(gate, values[slot], 6)
        edge(writeInhibition[slot], values[slot], -4)

    distances = []
    distanceInhibition = []
    for side in range(2):
        positive = []
        negative = []
        for slot in range(4):
            excitation = cell("E", 0.375)
            inhibition = cell("I", 0.375)
            positive.append(excitation)
            negative.append(inhibition)
            for receptor in range(36):
                intersection = cell("I", -2)
                edge(receptors[side][receptor], intersection, 2)
                edge(memories[slot][receptor], intersection, 2)
                edge(receptors[side][receptor], excitation, 0.0625)
                edge(receptors[side][receptor], inhibition, 0.0625)
                edge(intersection, excitation, -0.125)
                edge(intersection, inhibition, -0.125)
        distances.append(positive)
        distanceInhibition.append(negative)

    for slot in range(4):
        exact = cell("E", -3)
        edge(cue, exact, 4)
        edge(distanceInhibition[0][slot], exact, -12)
        edge(exact, matches[slot], 6)

    permissions = []
    appetitive = []
    for side in range(2):
        comparisons = []
        for slot in range(4):
            row = []
            for other in range(4):
                if slot == other:
                    row.append(-1)
                else:
                    index = cell("E")
                    edge(distances[side][other], index, 12)
                    edge(distanceInhibition[side][slot], index, -12)
                    row.append(index)
            comparisons.append(row)

        nearest = []
        second = []
        close = []
        for slot in range(4):
            winner = cell("E", -8)
            twoWins = cell("E", -4)
            oneLoss = cell("E")
            for other in range(4):
                if slot != other:
                    edge(comparisons[slot][other], winner, 4)
                    edge(comparisons[slot][other], twoWins, 4)
                    edge(comparisons[other][slot], oneLoss, 4)
            runner = cell("E", -4)
            edge(twoWins, runner, 4)
            edge(oneLoss, runner, 4)
            nearest.append(winner)
            second.append(runner)
            accepted = cell("E", -1.5)
            edge(winner, accepted, 4)
            edge(distanceInhibition[side][slot], accepted, -12)
            close.append(accepted)

        aggregates = []
        ranks = [nearest, second]
        for rank in range(2):
            positive = cell("E")
            negative = cell("E")
            aggregates.append(positive)
            aggregates.append(negative)
            for slot in range(4):
                positiveGate = cell("E", -4)
                negativeGate = cell("E")
                edge(ranks[rank][slot], positiveGate, 4)
                edge(values[slot], positiveGate, 4)
                edge(ranks[rank][slot], negativeGate, 4)
                edge(valueInhibition[slot], negativeGate, -4)
                edge(positiveGate, positive, 1)
                edge(negativeGate, negative, 1)

        permission = cell("E")
        for slot in range(4):
            edge(close[slot], permission, 4)
        for valence in range(2):
            agreement = cell("E", -8)
            port(74, agreement, 4)
            edge(aggregates[valence], agreement, 4)
            edge(aggregates[2 + valence], agreement, 4)
            edge(agreement, permission, 4)
        permissions.append(permission)
        appetitive.append(aggregates[0])

    outputs = []
    for side in range(2):
        index = cell("E", -8)
        edge(appetitive[side], index, 4)
        edge(permissions[0], index, 4)
        edge(permissions[1], index, 4)
        outputs.append(index)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}