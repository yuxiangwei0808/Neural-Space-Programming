def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def link(source, destination, weight):
        synapses.append([source, destination, weight])

    def drive(port, destination, weight):
        inputs.append([port, destination, weight])

    sensors = []
    for side in range(2):
        row = []
        for receptor in range(36):
            unit = cell("I", -8.0)
            drive(36 * side + receptor, unit, 12.0)
            row.append(unit)
        sensors.append(row)

    presence = cell("E", 0.0)
    for receptor in range(36):
        drive(receptor, presence, 2.0)

    temporary = []
    for receptor in range(36):
        unit = cell("E", -0.5)
        reset = cell("I", -2.0)
        link(unit, unit, 2.0)
        drive(receptor, unit, 4.0)
        link(presence, reset, 4.0)
        link(sensors[0][receptor], reset, -4.0)
        link(reset, unit, -4.0)
        temporary.append(unit)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            unit = cell("E", -5.0)
            link(unit, unit, 12.0)
            link(temporary[receptor], unit, 3.0)
            row.append(unit)
        memories.append(row)

    occupied = []
    occupiedCopies = []
    values = []
    for slot in range(4):
        unit = cell("E", -0.5)
        copy = cell("I", -2.0)
        value = cell("E", -0.5)
        link(unit, unit, 2.0)
        link(unit, copy, 4.0)
        link(value, value, 2.0)
        occupied.append(unit)
        occupiedCopies.append(copy)
        values.append(value)

    matches = []
    positiveTotals = []
    negativeTotals = []
    for side in range(2):
        sideMatches = []
        sidePositive = []
        sideNegative = []
        for slot in range(4):
            row = []
            for receptor in range(36):
                unit = cell("E", -6.0)
                link(memories[slot][receptor], unit, 4.0)
                drive(36 * side + receptor, unit, 4.0)
                row.append(unit)
            positive = cell("E", 0.0)
            negative = cell("I", 0.0)
            for unit in row:
                link(unit, positive, 1.0 / 6.0)
                link(unit, negative, 1.0 / 6.0)
            sideMatches.append(row)
            sidePositive.append(positive)
            sideNegative.append(negative)
        matches.append(sideMatches)
        positiveTotals.append(sidePositive)
        negativeTotals.append(sideNegative)

    winners = []
    near = []
    far = []
    blockers = []
    for side in range(2):
        sideWinners = []
        sideNear = []
        sideFar = []
        sideBlockers = []
        for slot in range(4):
            winner = cell("E", -5.0)
            for other in range(4):
                if other != slot:
                    comparison = cell("E", -0.5)
                    link(positiveTotals[side][slot], comparison, 12.0)
                    link(negativeTotals[side][other], comparison, -12.0)
                    link(comparison, winner, 2.0)
            close = cell("E", -7.0)
            distant = cell("E", -3.0)
            blocker = cell("I", 1.0)
            for destination in [close, distant, blocker]:
                for unit in matches[side][slot]:
                    link(unit, destination, 4.0)
                for unit in sensors[side]:
                    link(unit, destination, -2.0)
            sideWinners.append(winner)
            sideNear.append(close)
            sideFar.append(distant)
            sideBlockers.append(blocker)
        winners.append(sideWinners)
        near.append(sideNear)
        far.append(sideFar)
        blockers.append(sideBlockers)

    acceptedSides = []
    appetitiveSides = []
    for side in range(2):
        acceptedRow = []
        appetitiveRow = []
        for slot in range(4):
            nearPass = cell("E", -3.0)
            link(winners[side][slot], nearPass, 2.0)
            link(near[side][slot], nearPass, 2.0)
            farPass = cell("E", -3.0)
            link(far[side][slot], farPass, 2.0)
            drive(74, farPass, 2.0)
            for other in range(4):
                if other != slot:
                    link(blockers[side][other], farPass, -2.0)
            accepted = cell("E", 0.0)
            link(nearPass, accepted, 2.0)
            link(farPass, accepted, 2.0)
            appetitive = cell("E", -3.0)
            link(accepted, appetitive, 2.0)
            link(values[slot], appetitive, 2.0)
            acceptedRow.append(accepted)
            appetitiveRow.append(appetitive)
        acceptedSides.append(acceptedRow)
        appetitiveSides.append(appetitiveRow)

    validSides = []
    for side in range(2):
        valid = cell("I", 0.0)
        for unit in acceptedSides[side]:
            link(unit, valid, 2.0)
        validSides.append(valid)
    stop = cell("I", 3.0)
    for unit in validSides:
        link(unit, stop, -2.0)
    outputs = []
    for side in range(2):
        output = cell("E", 0.0)
        for unit in appetitiveSides[side]:
            link(unit, output, 2.0)
        link(stop, output, -4.0)
        outputs.append(output)

    recognition = []
    for slot in range(4):
        unit = cell("E", -8.0)
        for match in matches[0][slot]:
            link(match, unit, 1.5)
        recognition.append(unit)
    anyMatch = cell("I", 0.0)
    for unit in recognition:
        link(unit, anyMatch, 4.0)

    for slot in range(4):
        available = cell("E", 1.0 - 2.0 * slot)
        for earlier in range(slot):
            link(occupied[earlier], available, 2.0)
        link(occupiedCopies[slot], available, -2.0)
        link(anyMatch, available, -4.0)
        desired = cell("E", 0.0)
        desiredCopy = cell("I", 0.0)
        for destination in [desired, desiredCopy]:
            link(recognition[slot], destination, 4.0)
            link(available, destination, 4.0)
        setting = cell("E", -6.0)
        resetting = cell("I", -2.0)
        link(presence, setting, 4.0)
        link(desired, setting, 4.0)
        link(presence, resetting, 4.0)
        link(desiredCopy, resetting, -4.0)
        selected = cell("E", -0.5)
        link(selected, selected, 2.0)
        link(setting, selected, 4.0)
        link(resetting, selected, -4.0)
        writing = cell("E", -8.0)
        reward = cell("E", -8.0)
        punishment = cell("I", -8.0)
        for destination in [writing, reward, punishment]:
            link(selected, destination, 8.0)
        drive(72, writing, 4.0)
        drive(73, writing, 4.0)
        drive(72, reward, 4.0)
        drive(73, punishment, 4.0)
        for unit in memories[slot]:
            link(writing, unit, 3.0)
        link(writing, occupied[slot], 4.0)
        link(reward, values[slot], 4.0)
        link(punishment, values[slot], -4.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}