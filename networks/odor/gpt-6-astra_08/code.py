def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias=0.0):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": float(bias)})
        return index

    def wire(source, destination, weight):
        synapses.append([source, destination, float(weight)])

    def drive(port, destination, weight):
        inputs.append([port, destination, float(weight)])

    constant = cell("I", 1)
    onset = cell("E")
    reset = cell("I")
    sensors = []
    traces = []
    for port in range(72):
        drive(port, onset, 1)
        drive(port, reset, 1)
        sensor = cell("E", -1)
        drive(port, sensor, 12)
        sensors.append(sensor)
        trace = cell("E", -0.5)
        wire(trace, trace, 4)
        wire(reset, trace, -5)
        wire(sensor, trace, 12)
        traces.append(trace)

    addresses = []
    writes = []
    rewards = []
    punishments = []
    occupied = []
    occupiedcopies = []
    values = []
    memories = []
    for slot in range(4):
        address = cell("E", -0.5)
        wire(address, address, 4)
        wire(reset, address, -5)
        addresses.append(address)

        write = cell("E", -7)
        reward = cell("E", -7)
        punishment = cell("I", -7)
        wire(address, write, 4)
        wire(address, reward, 4)
        wire(address, punishment, 4)
        drive(72, write, 4)
        drive(73, write, 4)
        drive(72, reward, 4)
        drive(73, punishment, 4)
        writes.append(write)
        rewards.append(reward)
        punishments.append(punishment)

        occupancy = cell("E", -1)
        wire(occupancy, occupancy, 4)
        wire(write, occupancy, 4)
        occupied.append(occupancy)
        copy = cell("I")
        wire(occupancy, copy, 1)
        occupiedcopies.append(copy)

        value = cell("E", -1)
        wire(value, value, 4)
        wire(reward, value, 4)
        wire(punishment, value, -6)
        values.append(value)

        memory = []
        for receptor in range(36):
            bit = cell("E", -5)
            wire(bit, bit, 8)
            wire(traces[receptor], bit, 3)
            wire(write, bit, 3)
            memory.append(bit)
        memories.append(memory)

    vacancies = []
    for slot in range(4):
        bias = 1 - 4 * slot
        vacancy = cell("E", max(-8, bias))
        if bias < -8:
            wire(constant, vacancy, bias + 8)
        wire(occupiedcopies[slot], vacancy, -4)
        for previous in range(slot):
            wire(occupied[previous], vacancy, 4)
        vacancies.append(vacancy)

    intersections = []
    similarities = []
    similaritycopies = []
    counts = []
    for side in range(2):
        sidematches = []
        sidescores = []
        sidecopies = []
        count = cell("I")
        for receptor in range(36):
            wire(traces[36 * side + receptor], count, 1.0 / 12.0)
        counts.append(count)
        for slot in range(4):
            matches = []
            score = cell("E")
            copy = cell("I")
            for receptor in range(36):
                match = cell("E", -8)
                wire(memories[slot][receptor], match, 6)
                wire(traces[36 * side + receptor], match, 6)
                wire(match, score, 1.0 / 6.0)
                wire(match, copy, 1.0 / 6.0)
                matches.append(match)
            sidematches.append(matches)
            sidescores.append(score)
            sidecopies.append(copy)
        intersections.append(sidematches)
        similarities.append(sidescores)
        similaritycopies.append(sidecopies)

    exacts = []
    exactcopies = []
    for slot in range(4):
        exact = cell("E", -8)
        copy = cell("I", -8)
        wire(constant, exact, -2.5)
        wire(constant, copy, -2.5)
        for receptor in range(36):
            wire(intersections[0][slot][receptor], exact, 2)
            wire(intersections[0][slot][receptor], copy, 2)
        exacts.append(exact)
        exactcopies.append(copy)

    for slot in range(4):
        ready = cell("E", -5)
        wire(onset, ready, 4)
        wire(vacancies[slot], ready, 4)
        wire(exacts[slot], ready, 4)
        for other in range(4):
            if other != slot:
                wire(exactcopies[other], ready, -4)
        wire(ready, addresses[slot], 12)

    decisions = []
    for side in range(2):
        sidedecisions = []
        for slot in range(4):
            winner = cell("E", 1)
            for other in range(4):
                if other != slot:
                    obstruction = cell("I", 1)
                    wire(similarities[side][other], obstruction, 12)
                    wire(similaritycopies[side][slot], obstruction, -12)
                    wire(obstruction, winner, -4)

            confidence = cell("E", -2.75)
            wire(counts[side], confidence, -12)
            drive(74, confidence, 8)
            for receptor in range(36):
                wire(intersections[side][slot][receptor], confidence, 2)

            decision = cell("E", -4.5)
            wire(winner, decision, 2)
            wire(confidence, decision, 2)
            wire(values[slot], decision, 2)
            sidedecisions.append(decision)
        decisions.append(sidedecisions)

    outputs = []
    for side in range(2):
        output = cell("E")
        for slot in range(4):
            wire(decisions[side][slot], output, 1)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
