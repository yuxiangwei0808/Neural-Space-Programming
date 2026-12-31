def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias=0.0):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    odor = cell("E")
    blank = cell("I", 1.0)
    difference = cell("I")
    training = cell("E", -1.0)
    mature = cell("E", -8.0)
    lock = cell("I")
    edge(odor, training, 2.0)
    edge(difference, training, -12.0)
    edge(training, mature, 12.0)

    counts = []
    presence = [[], []]
    for side in range(2):
        count = cell("I")
        counts.append(count)
        for receptor in range(36):
            sensor = cell("E", -2.0)
            presence[side].append(sensor)
            port(36 * side + receptor, sensor, 4.0)
            edge(sensor, count, 0.0625)
            edge(sensor, difference, 1.0)
    for receptor in range(36):
        common = cell("I", -5.5)
        port(receptor, common, 4.0)
        port(36 + receptor, common, 4.0)
        edge(common, difference, -2.0)
    for receptor in range(72):
        port(receptor, odor, 1.0)
        port(receptor, blank, -1.0)

    occupied = []
    occupiedI = []
    write = []
    pick = []
    exact = []
    exactI = []
    address = []
    addressI = []
    trace = []
    value = []
    valueI = []
    reward = []
    punishment = []
    for slot in range(4):
        occupied.append(cell("E", -0.5))
        occupiedI.append(cell("I"))
        write.append(cell("E", -0.5))
        pick.append(cell("E", -1.0 - 2.0 * slot))
        exact.append(cell("E", -8.0))
        exactI.append(cell("I", -8.0))
        address.append(cell("E", -3.0))
        addressI.append(cell("I", -3.0))
        trace.append(cell("E", -0.5))
        value.append(cell("E", -0.5))
        valueI.append(cell("I"))
        reward.append(cell("E", -5.0))
        punishment.append(cell("I", -5.0))

    memories = []
    matches = [[], []]
    for slot in range(4):
        memoryRow = []
        leftRow = []
        rightRow = []
        for receptor in range(36):
            memory = cell("E", -0.5)
            left = cell("E", -6.0)
            right = cell("E", -6.0)
            memoryRow.append(memory)
            leftRow.append(left)
            rightRow.append(right)
            edge(memory, memory, 2.0)
            edge(left, memory, 4.0)
            edge(memory, left, 4.0)
            edge(memory, right, 4.0)
            edge(write[slot], left, 4.0)
            port(receptor, left, 4.0)
            port(36 + receptor, right, 4.0)
            edge(left, exact[slot], 1.5)
            edge(left, exactI[slot], 1.5)
        memories.append(memoryRow)
        matches[0].append(leftRow)
        matches[1].append(rightRow)

    for slot in range(4):
        edge(mature, pick[slot], 2.0)
        edge(occupiedI[slot], pick[slot], -12.0)
        edge(lock, pick[slot], -12.0)
        edge(blank, pick[slot], -12.0)
        for previous in range(slot):
            edge(occupied[previous], pick[slot], 2.0)
        for other in range(4):
            edge(exactI[other], pick[slot], -12.0)
        edge(write[slot], write[slot], 3.0)
        edge(pick[slot], write[slot], 8.0)
        edge(blank, write[slot], -6.0)
        edge(write[slot], lock, 12.0)
        edge(occupied[slot], occupied[slot], 2.0)
        edge(write[slot], occupied[slot], 4.0)
        edge(occupied[slot], occupiedI[slot], 1.0)
        for destination in [address[slot], addressI[slot]]:
            edge(training, destination, 2.0)
            edge(exact[slot], destination, 2.0)
            edge(write[slot], destination, 2.0)
        edge(trace[slot], trace[slot], 2.0)
        edge(address[slot], trace[slot], 4.0)
        for other in range(4):
            if other != slot:
                edge(addressI[other], trace[slot], -6.0)
        edge(trace[slot], reward[slot], 4.0)
        edge(trace[slot], punishment[slot], 4.0)
        port(72, reward[slot], 4.0)
        port(73, punishment[slot], 4.0)
        edge(value[slot], value[slot], 2.0)
        edge(reward[slot], value[slot], 4.0)
        edge(punishment[slot], value[slot], -4.0)
        edge(value[slot], valueI[slot], 1.0)

    nearestPositive = [[], []]
    nearestNegative = [[], []]
    secondPositive = [[], []]
    secondNegative = [[], []]
    basic = [[], []]
    broad = [[], []]
    valid = []

    for side in range(2):
        scores = []
        scoresI = []
        for slot in range(4):
            score = cell("E", -0.375)
            scoreI = cell("I", -0.375)
            scores.append(score)
            scoresI.append(scoreI)
            for destination in [score, scoreI]:
                edge(occupied[slot], destination, 1.0)
                edge(counts[side], destination, -1.0)
                for receptor in range(36):
                    edge(matches[side][slot][receptor], destination, 0.125)

        comparisons = []
        for slot in range(4):
            row = []
            for other in range(4):
                if other != slot:
                    comparison = cell("E", -0.25)
                    edge(scores[slot], comparison, 12.0)
                    edge(scoresI[other], comparison, -12.0)
                    row.append(comparison)
            comparisons.append(row)

        for slot in range(4):
            nearest = cell("E", -7.5)
            nearestI = cell("I", -7.5)
            second = cell("E", -4.0)
            for comparison in comparisons[slot]:
                edge(comparison, nearest, 3.5)
                edge(comparison, nearestI, 3.5)
                edge(comparison, second, 2.5)
            edge(nearestI, second, -5.0)

            nearTwo = cell("E", -2.0)
            nearFour = cell("E", -0.5)
            for destination in [nearTwo, nearFour]:
                edge(counts[side], destination, -12.0)
                for receptor in range(36):
                    edge(matches[side][slot][receptor], destination, 1.5)
            ordinary = cell("E", -5.0)
            extended = cell("E", -5.0)
            edge(nearest, ordinary, 4.0)
            edge(nearTwo, ordinary, 4.0)
            edge(nearest, extended, 4.0)
            edge(nearFour, extended, 4.0)
            basic[side].append(ordinary)
            broad[side].append(extended)

            positive = cell("E", -5.0)
            negative = cell("E", -1.0)
            nextPositive = cell("E", -5.0)
            nextNegative = cell("E", -1.0)
            edge(nearest, positive, 4.0)
            edge(value[slot], positive, 4.0)
            edge(nearest, negative, 4.0)
            edge(valueI[slot], negative, -4.0)
            edge(second, nextPositive, 4.0)
            edge(value[slot], nextPositive, 4.0)
            edge(second, nextNegative, 4.0)
            edge(valueI[slot], nextNegative, -4.0)
            nearestPositive[side].append(positive)
            nearestNegative[side].append(negative)
            secondPositive[side].append(nextPositive)
            secondNegative[side].append(nextNegative)

        agreePositive = cell("E", -4.0)
        agreeNegative = cell("E", -4.0)
        for slot in range(4):
            edge(nearestPositive[side][slot], agreePositive, 3.0)
            edge(secondPositive[side][slot], agreePositive, 3.0)
            edge(nearestNegative[side][slot], agreeNegative, 3.0)
            edge(secondNegative[side][slot], agreeNegative, 3.0)
        contextual = cell("E", -7.0)
        port(74, contextual, 3.0)
        edge(agreePositive, contextual, 3.0)
        edge(agreeNegative, contextual, 3.0)
        for slot in range(4):
            edge(broad[side][slot], contextual, 3.0)
        accepted = cell("E", -1.0)
        edge(contextual, accepted, 3.0)
        for slot in range(4):
            edge(basic[side][slot], accepted, 3.0)
        valid.append(accepted)

    leftOutput = cell("E", -8.0)
    rightOutput = cell("E", -8.0)
    for destination in [leftOutput, rightOutput]:
        edge(valid[0], destination, 2.5)
        edge(valid[1], destination, 2.5)
    for slot in range(4):
        edge(nearestPositive[0][slot], leftOutput, 2.5)
        edge(nearestNegative[1][slot], leftOutput, 2.5)
        edge(nearestPositive[1][slot], rightOutput, 2.5)
        edge(nearestNegative[0][slot], rightOutput, 2.5)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": [leftOutput, rightOutput]}