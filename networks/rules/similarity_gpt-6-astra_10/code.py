def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    sensory = []
    for side in range(2):
        row = []
        for receptor in range(36):
            cell = node("E", -8.0)
            port(36 * side + receptor, cell, 12.0)
            row.append(cell)
        sensory.append(row)

    mismatch = node("I", 0.0)
    for side in range(2):
        for receptor in range(36):
            cell = node("E", -4.0)
            port(36 * side + receptor, cell, 12.0)
            port(36 * (1 - side) + receptor, cell, -12.0)
            edge(cell, mismatch, 12.0)

    presentation = node("E", -2.0)
    for receptor in range(36):
        port(receptor, presentation, 1.0)
    edge(mismatch, presentation, -12.0)
    delayone = node("E", 0.0)
    delaytwo = node("E", 0.0)
    dwell = node("E", -8.0)
    edge(presentation, delayone, 1.0)
    edge(delayone, delaytwo, 1.0)
    edge(delaytwo, dwell, 12.0)

    counts = []
    for side in range(2):
        cell = node("I", 0.0)
        for receptor in range(36):
            edge(sensory[side][receptor], cell, 1.0 / 12.0)
        counts.append(cell)

    eligibility = []
    occupied = []
    occupiedcopy = []
    available = []
    values = []
    for slot in range(4):
        cell = node("E", -4.0)
        edge(cell, cell, 8.0)
        eligibility.append(cell)
        flag = node("E", -4.0)
        edge(flag, flag, 8.0)
        edge(cell, flag, 6.0)
        occupied.append(flag)
        copy = node("I", -1.0)
        edge(flag, copy, 2.0)
        occupiedcopy.append(copy)
        value = node("E", -4.0)
        edge(value, value, 8.0)
        values.append(value)

    for slot in range(4):
        if slot == 0:
            cell = node("E", 1.0)
        else:
            cell = node("E", -1.0)
            edge(occupied[slot - 1], cell, 2.0)
        edge(occupiedcopy[slot], cell, -12.0)
        available.append(cell)

    busy = node("I", -8.0)
    for slot in range(4):
        edge(eligibility[slot], busy, 12.0)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            cell = node("E", -4.0)
            edge(cell, cell, 8.0)
            edge(sensory[0][receptor], cell, 3.0)
            edge(eligibility[slot], cell, 3.0)
            row.append(cell)
        memories.append(row)

    small = []
    wide = []
    broad = []
    training = []
    for side in range(2):
        smallrow = []
        widerow = []
        broadrow = []
        for slot in range(4):
            near = node("E", -3.0)
            medium = node("E", -1.0)
            far = node("E", 1.0)
            edge(counts[side], near, -12.0)
            edge(counts[side], medium, -12.0)
            edge(counts[side], far, -12.0)
            if side == 0:
                exact = node("E", -4.0)
                edge(counts[side], exact, -12.0)
                training.append(exact)
            for receptor in range(36):
                match = node("E", -8.0)
                edge(memories[slot][receptor], match, 8.0)
                edge(sensory[side][receptor], match, 1.0)
                edge(match, near, 2.0)
                edge(match, medium, 2.0)
                edge(match, far, 2.0)
                if side == 0:
                    edge(match, exact, 2.0)
            smallrow.append(near)
            widerow.append(medium)
            broadrow.append(far)
        small.append(smallrow)
        wide.append(widerow)
        broad.append(broadrow)

    recognized = node("I", 0.0)
    for slot in range(4):
        edge(training[slot], recognized, 3.0)

    for slot in range(4):
        familiar = node("E", -4.0)
        novel = node("E", -4.0)
        edge(training[slot], familiar, 3.0)
        edge(dwell, familiar, 3.0)
        edge(busy, familiar, -12.0)
        edge(available[slot], novel, 3.0)
        edge(dwell, novel, 3.0)
        edge(busy, novel, -12.0)
        edge(recognized, novel, -12.0)
        edge(familiar, eligibility[slot], 6.0)
        edge(novel, eligibility[slot], 6.0)

    outcome = node("E", 0.0)
    port(72, outcome, 1.0)
    port(73, outcome, 1.0)
    outcomeone = node("E", 0.0)
    outcometwo = node("E", 0.0)
    reset = node("I", -6.0)
    edge(outcome, outcomeone, 1.0)
    edge(outcomeone, outcometwo, 1.0)
    edge(outcometwo, reset, 12.0)
    for slot in range(4):
        edge(reset, eligibility[slot], -12.0)
        reward = node("E", -4.0)
        punishment = node("I", -4.0)
        edge(eligibility[slot], reward, 3.0)
        edge(eligibility[slot], punishment, 3.0)
        port(72, reward, 3.0)
        port(73, punishment, 3.0)
        edge(reward, values[slot], 12.0)
        edge(punishment, values[slot], -12.0)

    smallvalid = []
    widevalid = []
    sidevalid = []
    for side in range(2):
        smallmultiple = node("I", -2.0)
        broadmultiple = node("I", -1.0)
        ordinary = node("E", -1.0)
        extended = node("E", -4.0)
        for slot in range(4):
            edge(small[side][slot], smallmultiple, 2.0)
            edge(broad[side][slot], broadmultiple, 1.0)
            edge(small[side][slot], ordinary, 3.0)
            edge(wide[side][slot], extended, 3.0)
        edge(smallmultiple, ordinary, -12.0)
        edge(broadmultiple, extended, -12.0)
        port(74, extended, 3.0)
        valid = node("E", 0.0)
        edge(ordinary, valid, 1.0)
        edge(extended, valid, 1.0)
        smallvalid.append(ordinary)
        widevalid.append(extended)
        sidevalid.append(valid)

    bothvalid = node("E", -4.0)
    edge(sidevalid[0], bothvalid, 3.0)
    edge(sidevalid[1], bothvalid, 3.0)

    outputs = []
    for side in range(2):
        smallvalue = node("E", 0.0)
        widevalue = node("E", 0.0)
        for slot in range(4):
            nearvalue = node("E", -4.0)
            farvalue = node("E", -4.0)
            edge(values[slot], nearvalue, 3.0)
            edge(values[slot], farvalue, 3.0)
            edge(small[side][slot], nearvalue, 3.0)
            edge(wide[side][slot], farvalue, 3.0)
            edge(nearvalue, smallvalue, 1.0)
            edge(farvalue, widevalue, 1.0)
        ordinarychoice = node("E", -7.0)
        extendedchoice = node("E", -7.0)
        edge(smallvalue, ordinarychoice, 3.0)
        edge(smallvalid[side], ordinarychoice, 3.0)
        edge(bothvalid, ordinarychoice, 3.0)
        edge(widevalue, extendedchoice, 3.0)
        edge(widevalid[side], extendedchoice, 3.0)
        edge(bothvalid, extendedchoice, 3.0)
        output = node("E", 0.0)
        edge(ordinarychoice, output, 1.0)
        edge(extendedchoice, output, 1.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}