def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, tau, bias):
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return len(neurons) - 1

    def connect(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    receptors = []
    for p in range(72):
        node = cell("E", 0.1, -8.0)
        port(p, node, 12.0)
        receptors.append(node)

    features = []
    for p in range(36):
        trace = cell("E", 1.0, 0.0)
        port(p, trace, 2.0)
        feature = cell("E", 0.1, -2.4)
        connect(trace, feature, 12.0)
        features.append(feature)

    filled = []
    blockers = []
    for item in range(4):
        flag = cell("E", 0.1, -0.5)
        connect(flag, flag, 2.0)
        blocker = cell("I", 0.1, 0.0)
        connect(flag, blocker, 1.0)
        filled.append(flag)
        blockers.append(blocker)

    writes = []
    for item in range(4):
        if item == 0:
            selector = cell("E", 0.1, 2.0)
        else:
            selector = cell("E", 0.1, -2.0)
            connect(filled[item - 1], selector, 4.0)
        connect(blockers[item], selector, -4.0)
        write = cell("E", 0.1, -6.0)
        connect(selector, write, 4.0)
        port(72, write, 4.0)
        port(73, write, 4.0)
        writes.append(write)
        previous = write
        for stage in range(5):
            delayed = cell("E", 0.1, -6.0)
            connect(previous, delayed, 12.0)
            previous = delayed
        connect(previous, filled[item], 4.0)

    memories = []
    for item in range(4):
        row = []
        for receptor in range(36):
            writer = cell("E", 0.1, -6.0)
            connect(features[receptor], writer, 4.0)
            connect(writes[item], writer, 4.0)
            memory = cell("E", 0.1, -0.5)
            connect(memory, memory, 2.0)
            connect(writer, memory, 4.0)
            row.append(memory)
        memories.append(row)

    values = []
    for item in range(4):
        value = cell("E", 0.1, -0.5)
        connect(value, value, 2.0)
        values.append(value)

    distances = []
    negatives = []
    for side in range(2):
        distanceRow = []
        negativeRow = []
        for item in range(4):
            distance = cell("E", 0.1, 0.5)
            for receptor in range(36):
                sensory = receptors[36 * side + receptor]
                intersection = cell("I", 0.1, -6.0)
                connect(sensory, intersection, 4.0)
                connect(memories[item][receptor], intersection, 4.0)
                connect(sensory, distance, 1.0 / 12.0)
                connect(intersection, distance, -1.0 / 6.0)
            negative = cell("I", 0.1, 0.0)
            connect(distance, negative, 1.0)
            distanceRow.append(distance)
            negativeRow.append(negative)
        distances.append(distanceRow)
        negatives.append(negativeRow)

    winners = []
    nearby = []
    bounded = []
    distant = []
    for side in range(2):
        winnerRow = []
        nearRow = []
        boundRow = []
        farRow = []
        for item in range(4):
            winner = cell("E", 0.1, 2.0)
            for competitor in range(4):
                if competitor != item:
                    comparison = cell("I", 0.1, 0.5)
                    connect(distances[side][item], comparison, 6.0)
                    connect(negatives[side][competitor], comparison, -6.0)
                    connect(comparison, winner, -6.0)
            near = cell("E", 0.1, 3.5)
            connect(negatives[side][item], near, -12.0)
            bound = cell("E", 0.1, 5.5)
            connect(negatives[side][item], bound, -12.0)
            far = cell("E", 0.1, -7.0)
            connect(distances[side][item], far, 12.0)
            winnerRow.append(winner)
            nearRow.append(near)
            boundRow.append(bound)
            farRow.append(far)
        winners.append(winnerRow)
        nearby.append(nearRow)
        bounded.append(boundRow)
        distant.append(farRow)

    confidence = []
    preference = []
    for side in range(2):
        accepted = cell("E", 0.1, 0.0)
        preferred = cell("E", 0.1, 0.0)
        for item in range(4):
            contextual = cell("E", 0.1, -8.0)
            port(74, contextual, 1.9)
            connect(bounded[side][item], contextual, 1.9)
            for competitor in range(4):
                if competitor != item:
                    connect(distant[side][competitor], contextual, 1.9)
            qualified = cell("E", 0.1, -6.0)
            connect(winners[side][item], qualified, 5.0)
            connect(nearby[side][item], qualified, 2.5)
            connect(contextual, qualified, 2.5)
            connect(qualified, accepted, 2.0)
            appetitive = cell("E", 0.1, -6.0)
            connect(winners[side][item], appetitive, 4.0)
            connect(values[item], appetitive, 4.0)
            connect(appetitive, preferred, 2.0)
        confidence.append(accepted)
        preference.append(preferred)

    for item in range(4):
        recognition = cell("E", 0.1, 2.5)
        connect(negatives[0][item], recognition, -12.0)
        trace = cell("E", 0.8, 0.0)
        connect(recognition, trace, 1.0)
        eligible = cell("E", 0.1, -2.0)
        connect(trace, eligible, 12.0)
        update = cell("E", 0.1, 0.0)
        connect(eligible, update, 2.0)
        connect(writes[item], update, 2.0)
        reward = cell("E", 0.1, -6.0)
        connect(update, reward, 4.0)
        port(72, reward, 4.0)
        punishment = cell("I", 0.1, -6.0)
        connect(update, punishment, 4.0)
        port(73, punishment, 4.0)
        connect(reward, values[item], 6.0)
        connect(punishment, values[item], -6.0)

    presence = cell("E", 0.1, 0.0)
    for p in range(72):
        port(p, presence, 1.0)
    timer = cell("E", 0.1, -0.8)
    connect(presence, timer, 1.0)
    connect(timer, timer, 0.8)
    ready = cell("E", 0.1, -8.0)
    connect(timer, ready, 12.0)

    outputs = []
    for side in range(2):
        output = cell("E", 0.1, -8.0)
        connect(preference[side], output, 2.5)
        connect(confidence[0], output, 2.5)
        connect(confidence[1], output, 2.5)
        connect(ready, output, 2.5)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}