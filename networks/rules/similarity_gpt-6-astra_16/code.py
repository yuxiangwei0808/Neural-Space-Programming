def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def wire(source, destination, weight):
        synapses.append([source, destination, weight])

    def drive(port, destination, weight):
        inputs.append([port, destination, weight])

    presence = []
    for side in range(2):
        row = []
        for receptor in range(36):
            node = cell("E", 0.0)
            drive(36 * side + receptor, node, 2.0)
            row.append(node)
        presence.append(row)

    cue = cell("E", 0.0)
    cueInhibition = cell("I", 0.0)
    wire(cue, cueInhibition, 1.0)
    for receptor in range(36):
        drive(receptor, cue, 2.0)

    trace = []
    for receptor in range(36):
        node = cell("E", -0.5)
        wire(node, node, 2.0)
        wire(presence[0][receptor], node, 4.0)
        wire(cueInhibition, node, -2.0)
        trace.append(node)

    targets = []
    for slot in range(4):
        node = cell("E", -0.5)
        wire(node, node, 2.0)
        wire(cueInhibition, node, -2.0)
        targets.append(node)

    occupied = []
    occupiedInhibition = []
    values = []
    memories = []
    for slot in range(4):
        occupancy = cell("E", -0.5)
        wire(occupancy, occupancy, 2.0)
        occupancyCopy = cell("I", 0.0)
        wire(occupancy, occupancyCopy, 1.0)
        occupied.append(occupancy)
        occupiedInhibition.append(occupancyCopy)

        outcome = cell("E", -4.0)
        wire(targets[slot], outcome, 3.0)
        drive(72, outcome, 3.0)
        drive(73, outcome, 3.0)
        wire(outcome, occupancy, 4.0)

        positive = cell("E", -4.0)
        negative = cell("I", -4.0)
        wire(targets[slot], positive, 3.0)
        wire(targets[slot], negative, 3.0)
        drive(72, positive, 3.0)
        drive(73, negative, 3.0)
        value = cell("E", -0.5)
        wire(value, value, 2.0)
        wire(positive, value, 6.0)
        wire(negative, value, -6.0)
        values.append(value)

        pattern = []
        for receptor in range(36):
            writer = cell("E", -7.0)
            wire(targets[slot], writer, 3.0)
            wire(trace[receptor], writer, 3.0)
            drive(72, writer, 3.0)
            drive(73, writer, 3.0)
            bit = cell("E", -0.5)
            wire(bit, bit, 2.0)
            wire(writer, bit, 4.0)
            pattern.append(bit)
        memories.append(pattern)

    distances = []
    distanceCopies = []
    near = []
    middle = []
    broad = []
    for side in range(2):
        distanceRow = []
        copyRow = []
        nearRow = []
        middleRow = []
        broadRow = []
        for slot in range(4):
            distance = cell("E", 1.0)
            wire(occupiedInhibition[slot], distance, -0.5)
            for receptor in range(36):
                coincidence = cell("I", -4.0)
                wire(memories[slot][receptor], coincidence, 3.0)
                wire(presence[side][receptor], coincidence, 3.0)
                wire(presence[side][receptor], distance, 1.0 / 12.0)
                wire(coincidence, distance, -1.0 / 6.0)
            copy = cell("I", 0.0)
            wire(distance, copy, 1.0)
            close = cell("E", 3.0)
            moderate = cell("E", 5.0)
            broadMatch = cell("E", 7.0)
            wire(copy, close, -12.0)
            wire(copy, moderate, -12.0)
            wire(copy, broadMatch, -12.0)
            distanceRow.append(distance)
            copyRow.append(copy)
            nearRow.append(close)
            middleRow.append(moderate)
            broadRow.append(broadMatch)
        distances.append(distanceRow)
        distanceCopies.append(copyRow)
        near.append(nearRow)
        middle.append(middleRow)
        broad.append(broadRow)

    closer = []
    eligible = []
    for side in range(2):
        comparisonRow = []
        eligibleRow = []
        for slot in range(4):
            comparisons = []
            for competitor in range(4):
                if competitor != slot:
                    comparison = cell("I", -0.5)
                    wire(distances[side][slot], comparison, 12.0)
                    wire(distanceCopies[side][competitor], comparison, -12.0)
                    comparisons.append(comparison)
            qualified = cell("E", 0.0)
            wire(near[side][slot], qualified, 2.0)
            for comparison in comparisons:
                wire(comparison, qualified, -4.0)
            comparisonRow.append(comparisons)
            eligibleRow.append(qualified)
        closer.append(comparisonRow)
        eligible.append(eligibleRow)

    exact = []
    anyExact = cell("I", 0.0)
    for slot in range(4):
        match = cell("E", 2.0)
        wire(distanceCopies[0][slot], match, -12.0)
        wire(match, anyExact, 2.0)
        exact.append(match)

    for slot in range(4):
        free = cell("E", 1.0 - 2.0 * slot)
        for predecessor in range(slot):
            wire(occupied[predecessor], free, 2.0)
        wire(occupiedInhibition[slot], free, -2.0)
        wire(anyExact, free, -2.0)
        selection = cell("E", -6.0)
        wire(exact[slot], selection, 4.0)
        wire(free, selection, 4.0)
        wire(cue, selection, 4.0)
        wire(selection, targets[slot], 4.0)

    validity = []
    appetitive = []
    for side in range(2):
        anyNear = cell("I", 0.0)
        multipleNear = cell("I", -4.5)
        multipleBroad = cell("I", -4.5)
        anyMiddle = cell("E", 0.0)
        for slot in range(4):
            wire(eligible[side][slot], anyNear, 2.0)
            wire(eligible[side][slot], multipleNear, 4.0)
            wire(broad[side][slot], multipleBroad, 4.0)
            wire(middle[side][slot], anyMiddle, 4.0)

        contextual = cell("E", -6.0)
        wire(anyMiddle, contextual, 4.0)
        wire(multipleBroad, contextual, -12.0)
        drive(74, contextual, 4.0)

        valid = cell("E", -1.0)
        for slot in range(4):
            wire(eligible[side][slot], valid, 3.0)
        wire(contextual, valid, 3.0)
        wire(multipleNear, valid, -12.0)
        validity.append(valid)

        aggregate = cell("E", 0.0)
        for slot in range(4):
            candidate = cell("E", -2.0)
            wire(near[side][slot], candidate, 4.0)
            wire(middle[side][slot], candidate, 4.0)
            wire(anyNear, candidate, -4.0)
            for comparison in closer[side][slot]:
                wire(comparison, candidate, -4.0)
            readout = cell("E", -6.0)
            wire(candidate, readout, 4.0)
            wire(values[slot], readout, 4.0)
            wire(readout, aggregate, 4.0)
        appetitive.append(aggregate)

    jointValidity = cell("E", -8.0)
    wire(validity[0], jointValidity, 6.0)
    wire(validity[1], jointValidity, 6.0)
    outputs = []
    for side in range(2):
        output = cell("E", -8.0)
        wire(jointValidity, output, 6.0)
        wire(appetitive[side], output, 6.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}