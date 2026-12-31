def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, tau, bias):
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return len(neurons) - 1

    def link(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    sensory = [[], []]
    inhibitory = [[], []]
    for side in range(2):
        for receptor in range(36):
            excitation = cell("E", 0.1, -8.0)
            inhibition = cell("I", 0.1, -8.0)
            port(36 * side + receptor, excitation, 12.0)
            port(36 * side + receptor, inhibition, 12.0)
            sensory[side].append(excitation)
            inhibitory[side].append(inhibition)

    candidate = []
    for receptor in range(36):
        trace = cell("E", 0.7, 0.0)
        presence = cell("E", 0.1, -2.0)
        link(sensory[0][receptor], trace, 1.0)
        link(trace, presence, 12.0)
        candidate.append(presence)

    allocation = []
    occupied = []
    delayed = []
    ready = []
    blocker = []
    for slot in range(4):
        bias = -6.0
        if slot == 0:
            bias = -2.0
        allocation.append(cell("E", 0.1, bias))
        occupied.append(cell("E", 0.1, -6.0))
        delayed.append(cell("E", 0.6, 0.0))
        ready.append(cell("E", 0.1, -8.0))
        blocker.append(cell("I", 0.1, -8.0))

    for slot in range(4):
        port(72, allocation[slot], 4.0)
        port(73, allocation[slot], 4.0)
        link(blocker[slot], allocation[slot], -12.0)
        if slot > 0:
            link(ready[slot - 1], allocation[slot], 4.0)
        link(allocation[slot], occupied[slot], 12.0)
        link(occupied[slot], occupied[slot], 12.0)
        link(occupied[slot], delayed[slot], 1.0)
        link(delayed[slot], ready[slot], 12.0)
        link(delayed[slot], blocker[slot], 12.0)

    memories = []
    matches = []
    values = []
    for slot in range(4):
        pattern = []
        match = cell("E", 0.1, -8.0)
        matches.append(match)
        for receptor in range(36):
            bit = cell("E", 0.1, -7.0)
            link(bit, bit, 12.0)
            link(candidate[receptor], bit, 4.0)
            link(allocation[slot], bit, 4.0)
            pattern.append(bit)
            conjunction = cell("E", 0.1, -6.0)
            link(bit, conjunction, 4.0)
            link(candidate[receptor], conjunction, 4.0)
            link(conjunction, match, 1.6)
        memories.append(pattern)
        value = cell("E", 0.1, -6.0)
        reward = cell("E", 0.1, -8.0)
        punishment = cell("I", 0.1, -8.0)
        values.append(value)
        link(value, value, 12.0)
        link(reward, value, 12.0)
        link(punishment, value, -12.0)
        link(match, reward, 4.0)
        link(match, punishment, 4.0)
        link(allocation[slot], reward, 4.0)
        link(allocation[slot], punishment, 4.0)
        port(72, reward, 8.0)
        port(73, punishment, 8.0)

    features = [[], []]
    scores = [[], []]
    negatives = [[], []]
    tight = [[], []]
    middle = [[], []]
    wide = [[], []]
    for side in range(2):
        for slot in range(4):
            overlap = []
            score = cell("E", 0.1, 0.0)
            negative = cell("I", 0.1, 0.0)
            close = cell("E", 0.1, -6.0)
            moderate = cell("E", 0.1, -2.0)
            broad = cell("I", 0.1, 2.0)
            scores[side].append(score)
            negatives[side].append(negative)
            tight[side].append(close)
            middle[side].append(moderate)
            wide[side].append(broad)
            for receptor in range(36):
                conjunction = cell("E", 0.1, -6.0)
                link(memories[slot][receptor], conjunction, 4.0)
                link(sensory[side][receptor], conjunction, 4.0)
                overlap.append(conjunction)
                link(conjunction, score, 1.0 / 6.0)
                link(conjunction, negative, 1.0 / 6.0)
                link(conjunction, close, 4.0)
                link(conjunction, moderate, 4.0)
                link(conjunction, broad, 4.0)
                link(inhibitory[side][receptor], close, -2.0)
                link(inhibitory[side][receptor], moderate, -2.0)
                link(inhibitory[side][receptor], broad, -2.0)
            features[side].append(overlap)

    readings = [[], []]
    invalid = []
    for side in range(2):
        validity = cell("I", 0.1, 0.0)
        failure = cell("I", 0.1, 1.0)
        link(validity, failure, -2.0)
        invalid.append(failure)
        for slot in range(4):
            winner = cell("E", 0.1, -8.0)
            for rival in range(4):
                if rival != slot:
                    comparison = cell("E", 0.1, -0.5)
                    link(scores[side][slot], comparison, 12.0)
                    link(negatives[side][rival], comparison, -12.0)
                    link(comparison, winner, 3.5)
            near = cell("E", 0.1, -6.0)
            link(winner, near, 4.0)
            link(tight[side][slot], near, 4.0)
            far = cell("E", 0.1, -6.0)
            link(middle[side][slot], far, 4.0)
            port(74, far, 4.0)
            for rival in range(4):
                if rival != slot:
                    link(wide[side][rival], far, -4.0)
            qualified = cell("E", 0.1, 0.0)
            link(near, qualified, 2.0)
            link(far, qualified, 2.0)
            link(qualified, validity, 2.0)
            reading = cell("E", 0.1, -6.0)
            link(qualified, reading, 4.0)
            link(values[slot], reading, 4.0)
            readings[side].append(reading)

    outputs = []
    for side in range(2):
        output = cell("E", 0.1, 0.0)
        outputs.append(output)
        for slot in range(4):
            link(readings[side][slot], output, 2.0)
        for source in invalid:
            link(source, output, -6.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}