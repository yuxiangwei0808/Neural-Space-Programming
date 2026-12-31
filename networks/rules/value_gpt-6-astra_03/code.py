def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, bias=0.0):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def link(source, destination, weight):
        synapses.append([source, destination, weight])

    def drive(port, destination, weight):
        inputs.append([port, destination, weight])

    cue = []
    for port in range(72):
        cell = node("E", -3.0)
        drive(port, cell, 6.0)
        cue.append(cell)

    absent = node("I", 1.0)
    for port in range(72):
        drive(port, absent, -1.0)

    bilateral = []
    for receptor in range(36):
        cell = node("E", -7.8)
        drive(receptor, cell, 6.0)
        drive(receptor + 36, cell, 6.0)
        bilateral.append(cell)

    condition = node("E", -4.0)
    link(absent, condition, -4.0)
    for copy in range(3):
        cell = node("E")
        for receptor in range(36):
            link(bilateral[receptor], cell, 1.0 / 12.0)
        link(cell, condition, 12.0)
    for copy in range(2):
        cell = node("I")
        for port in range(72):
            link(cue[port], cell, 1.0 / 24.0)
        link(cell, condition, -12.0)

    occupancy = []
    memory = []
    eligibility = []
    value = []
    negativeValue = []
    for slot in range(4):
        occupied = node("E", -0.5)
        occupiedCopy = node("I")
        link(occupied, occupied, 2.0)
        link(occupied, occupiedCopy, 1.0)
        occupancy.append(occupied)
        capture = node("E", -2.0 if slot == 0 else -6.0)
        link(condition, capture, 4.0)
        link(occupiedCopy, capture, -4.0)
        if slot > 0:
            link(occupancy[slot - 1], capture, 4.0)

        trace = node("E")
        link(trace, trace, 0.94)
        link(capture, trace, 4.0)
        eligibility.append(trace)

        appetitive = node("E", -0.5)
        appetitiveCopy = node("I")
        link(appetitive, appetitive, 2.0)
        link(appetitive, appetitiveCopy, 1.0)
        value.append(appetitive)
        negativeValue.append(appetitiveCopy)

        reward = node("E", -7.5)
        punishment = node("I", -7.5)
        outcome = node("E", -7.5)
        link(trace, reward, 5.0)
        link(trace, punishment, 5.0)
        link(trace, outcome, 5.0)
        drive(72, reward, 5.0)
        drive(73, punishment, 5.0)
        drive(72, outcome, 5.0)
        drive(73, outcome, 5.0)
        link(reward, appetitive, 6.0)
        link(punishment, appetitive, -6.0)
        link(outcome, occupied, 6.0)

        pattern = []
        for receptor in range(36):
            writer = node("E", -7.0)
            drive(receptor, writer, 6.0)
            link(capture, writer, 4.0)
            bit = node("E", -0.5)
            link(bit, bit, 2.0)
            link(writer, bit, 6.0)
            pattern.append(bit)
        memory.append(pattern)

    distancePositive = []
    distanceNegative = []
    for side in range(2):
        positiveRow = []
        negativeRow = []
        for slot in range(4):
            distance = node("E", 0.5)
            for receptor in range(36):
                observed = cue[36 * side + receptor]
                intersection = node("I", -1.0)
                link(memory[slot][receptor], intersection, 1.0)
                link(observed, intersection, 1.0)
                link(observed, distance, 1.0 / 12.0)
                link(intersection, distance, -1.0 / 6.0)
            positive = node("E")
            negative = node("I")
            link(distance, positive, 1.0)
            link(distance, negative, 1.0)
            positiveRow.append(positive)
            negativeRow.append(negative)
        distancePositive.append(positiveRow)
        distanceNegative.append(negativeRow)

    for slot in range(4):
        recognition = node("E", -5.0)
        link(condition, recognition, 4.0)
        link(occupancy[slot], recognition, 4.0)
        link(distanceNegative[0][slot], recognition, -12.0)
        link(recognition, eligibility[slot], 4.0)

    preference = []
    acceptance = []
    for side in range(2):
        nearestPositive = []
        close = []
        topPositive = []
        topNegative = []
        topPositiveInhibition = []
        topNegativeInhibition = []
        for slot in range(4):
            nearest = node("E", 1.0)
            top = node("E", 7.0)
            link(absent, nearest, -12.0)
            link(absent, top, -12.0)
            for other in range(4):
                if other != slot:
                    comparison = node("I", 0.5)
                    link(distancePositive[side][slot], comparison, 12.0)
                    link(distanceNegative[side][other], comparison, -12.0)
                    link(comparison, nearest, -4.0)
                    link(comparison, top, -6.0)

            near = node("E", -0.5)
            link(nearest, near, 4.0)
            link(distanceNegative[side][slot], near, -12.0)
            link(absent, near, -12.0)
            close.append(near)

            positive = node("E", -4.0)
            link(nearest, positive, 4.0)
            link(value[slot], positive, 4.0)
            link(absent, positive, -12.0)
            nearestPositive.append(positive)

            positive = node("E", -4.0)
            negative = node("E")
            link(top, positive, 4.0)
            link(value[slot], positive, 4.0)
            link(top, negative, 4.0)
            link(negativeValue[slot], negative, -4.0)
            link(absent, positive, -12.0)
            link(absent, negative, -12.0)
            topPositive.append(positive)
            topNegative.append(negative)
            positiveCopy = node("I")
            negativeCopy = node("I")
            link(positive, positiveCopy, 1.0)
            link(negative, negativeCopy, 1.0)
            link(absent, positiveCopy, -12.0)
            link(absent, negativeCopy, -12.0)
            topPositiveInhibition.append(positiveCopy)
            topNegativeInhibition.append(negativeCopy)

        preferred = node("E")
        link(absent, preferred, -12.0)
        for slot in range(4):
            link(nearestPositive[slot], preferred, 1.0)
        preference.append(preferred)

        agreePositive = node("E", -5.0)
        agreeNegative = node("E", -5.0)
        link(absent, agreePositive, -12.0)
        link(absent, agreeNegative, -12.0)
        for slot in range(4):
            link(topPositive[slot], agreePositive, 4.0)
            link(topNegative[slot], agreeNegative, 4.0)
            link(topNegativeInhibition[slot], agreePositive, -8.0)
            link(topPositiveInhibition[slot], agreeNegative, -8.0)

        contextual = node("E", -8.0)
        drive(74, contextual, 8.0)
        link(agreePositive, contextual, 4.0)
        link(agreeNegative, contextual, 4.0)
        link(absent, contextual, -12.0)
        accepted = node("E")
        link(contextual, accepted, 4.0)
        link(absent, accepted, -12.0)
        for slot in range(4):
            link(close[slot], accepted, 4.0)
        acceptance.append(accepted)

    outputs = []
    for side in range(2):
        output = node("E", -7.0)
        link(preference[side], output, 3.0)
        link(acceptance[0], output, 3.0)
        link(acceptance[1], output, 3.0)
        link(absent, output, -12.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}