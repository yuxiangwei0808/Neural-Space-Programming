def build():
    neurons = []
    synapses = []
    inputs = []

    def neuron(kind, tau, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def group(count, kind, tau, bias):
        result = []
        for position in range(count):
            result.append(neuron(kind, tau, bias))
        return result

    def connect(source, destination, weight):
        synapses.append([source, destination, weight])

    def drive(port, destination, weight):
        inputs.append([port, destination, weight])

    cues = group(72, "E", 0.1, 0.0)
    traces = group(36, "E", 1.0, 0.0)
    recalled = group(36, "E", 0.1, -2.4)
    occupied = group(4, "E", 0.1, -0.5)
    occupiedinhibition = group(4, "I", 0.1, 0.0)
    candidates = []
    for slot in range(4):
        candidates.append(neuron("E", 0.1, 1.0 - 2.0 * slot))
    writers = group(4, "E", 0.1, -8.0)
    writerinhibition = group(4, "I", 0.1, 0.0)
    memories = group(144, "E", 0.1, -0.5)
    writegates = group(144, "E", 0.1, -8.0)
    eligibility = group(144, "E", 0.1, -8.0)
    eligibilityscores = group(4, "E", 0.1, 0.0)
    matches = group(4, "E", 0.1, -8.0)
    matchinhibition = group(4, "I", 0.1, -8.0)
    values = group(4, "E", 0.1, -0.5)
    positivegates = group(4, "E", 0.1, -8.0)
    negativegates = group(4, "I", 0.1, -8.0)
    intersections = group(288, "E", 0.1, -8.0)
    scores = group(8, "E", 0.1, 0.0)
    scoreinhibition = group(8, "I", 0.1, 0.0)
    counts = group(2, "I", 0.1, 0.0)
    winners = group(8, "E", 0.1, -8.0)
    confidence = group(8, "E", 0.1, -3.0)
    choices = group(8, "E", 0.1, -8.0)
    outputs = group(2, "E", 0.1, 0.0)

    for port in range(72):
        drive(port, cues[port], 12.0)
    for receptor in range(36):
        drive(receptor, traces[receptor], 12.0)
        connect(traces[receptor], recalled[receptor], 12.0)

    for slot in range(4):
        connect(occupied[slot], occupied[slot], 2.0)
        connect(writers[slot], occupied[slot], 12.0)
        connect(occupied[slot], occupiedinhibition[slot], 12.0)
        connect(occupiedinhibition[slot], candidates[slot], -2.0)
        for earlier in range(slot):
            connect(occupied[earlier], candidates[slot], 2.0)
        for other in range(4):
            connect(matchinhibition[other], candidates[slot], -2.0)
            if other != slot:
                connect(writerinhibition[other], writers[slot], -12.0)
        connect(candidates[slot], writers[slot], 4.0)
        connect(matches[slot], writers[slot], 4.0)
        connect(writers[slot], writers[slot], 4.0)
        connect(writers[slot], writerinhibition[slot], 12.0)
        drive(72, writers[slot], 8.0)
        drive(73, writers[slot], 8.0)
        connect(eligibilityscores[slot], matches[slot], 12.0)
        connect(eligibilityscores[slot], matchinhibition[slot], 12.0)
        connect(values[slot], values[slot], 2.0)
        connect(writers[slot], positivegates[slot], 6.0)
        connect(writers[slot], negativegates[slot], 6.0)
        drive(72, positivegates[slot], 6.0)
        drive(73, negativegates[slot], 6.0)
        connect(positivegates[slot], values[slot], 12.0)
        connect(negativegates[slot], values[slot], -12.0)
        for receptor in range(36):
            index = 36 * slot + receptor
            connect(memories[index], memories[index], 2.0)
            connect(recalled[receptor], writegates[index], 6.0)
            connect(writers[slot], writegates[index], 6.0)
            connect(writegates[index], memories[index], 12.0)
            connect(recalled[receptor], eligibility[index], 6.0)
            connect(memories[index], eligibility[index], 6.0)
            connect(eligibility[index], eligibilityscores[slot], 1.0 / 6.0)

    for side in range(2):
        for receptor in range(36):
            connect(cues[36 * side + receptor], counts[side], 1.0 / 12.0)
        for slot in range(4):
            index = 4 * side + slot
            for receptor in range(36):
                feature = 144 * side + 36 * slot + receptor
                connect(cues[36 * side + receptor], intersections[feature], 6.0)
                connect(memories[36 * slot + receptor], intersections[feature], 6.0)
                connect(intersections[feature], scores[index], 1.0 / 6.0)
                connect(intersections[feature], scoreinhibition[index], 1.0 / 6.0)
            for other in range(4):
                if other != slot:
                    comparison = neuron("E", 0.1, -0.5)
                    connect(scores[index], comparison, 12.0)
                    connect(scoreinhibition[4 * side + other], comparison, -12.0)
                    connect(comparison, winners[index], 3.0)
            connect(scores[index], confidence[index], 12.0)
            connect(counts[side], confidence[index], -12.0)
            drive(74, confidence[index], 2.0)
            connect(values[slot], choices[index], 4.0)
            connect(winners[index], choices[index], 4.0)
            connect(confidence[index], choices[index], 4.0)
            connect(choices[index], outputs[side], 1.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
