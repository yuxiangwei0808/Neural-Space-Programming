def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, bias=0.0, tau=0.1):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    cues = []
    negatives = []
    for side in range(2):
        positive = []
        negative = []
        for receptor in range(36):
            trace = node("E", 0.0, 1.0)
            present = node("E", -2.0)
            inverse = node("I", -2.0)
            port(36 * side + receptor, trace, 2.0)
            edge(trace, present, 12.0)
            edge(trace, inverse, 12.0)
            positive.append(present)
            negative.append(inverse)
        cues.append(positive)
        negatives.append(negative)

    slots = []
    for index in range(4):
        memory = []
        setters = []
        for receptor in range(36):
            bit = node("E", -6.0)
            setter = node("E", -8.0)
            edge(bit, bit, 12.0)
            edge(setter, bit, 12.0)
            edge(cues[0][receptor], setter, 6.0)
            memory.append(bit)
            setters.append(setter)
        value = node("E", -6.0)
        occupied = node("E", -6.0)
        delay = node("E", 0.0, 1.0)
        used = node("E", -6.0)
        usedNegative = node("I", -6.0)
        novel = node("E", 1.0 if index == 0 else -5.0)
        target = node("E")
        write = node("E", -8.0)
        reward = node("E", -8.0)
        punishment = node("I", -8.0)
        edge(value, value, 12.0)
        edge(occupied, occupied, 12.0)
        edge(write, occupied, 12.0)
        edge(occupied, delay, 2.0)
        edge(delay, used, 12.0)
        edge(delay, usedNegative, 12.0)
        edge(usedNegative, novel, -12.0)
        edge(novel, target, 12.0)
        edge(target, write, 6.0)
        port(72, write, 6.0)
        port(73, write, 6.0)
        edge(write, reward, 6.0)
        edge(write, punishment, 6.0)
        port(72, reward, 6.0)
        port(73, punishment, 6.0)
        edge(reward, value, 12.0)
        edge(punishment, value, -12.0)
        for receptor in range(36):
            edge(write, setters[receptor], 6.0)
        slots.append({"memory": memory, "value": value,
                      "occupied": occupied, "used": used,
                      "novel": novel, "target": target})

    for index in range(1, 4):
        edge(slots[index - 1]["used"], slots[index]["novel"], 6.0)

    intersections = []
    scores = []
    scoreNegatives = []
    radii = []
    for side in range(2):
        sideIntersections = []
        sideScores = []
        sideNegatives = []
        sideRadii = []
        for index in range(4):
            matches = []
            score = node("E")
            scoreNegative = node("I")
            radius = node("E", -3.0)
            port(74, radius, 2.0)
            for receptor in range(36):
                match = node("E", -8.0)
                edge(slots[index]["memory"][receptor], match, 6.0)
                edge(cues[side][receptor], match, 6.0)
                edge(match, score, 1.0 / 6.0)
                edge(match, scoreNegative, 1.0 / 6.0)
                edge(match, radius, 2.0)
                edge(negatives[side][receptor], radius, -1.0)
                matches.append(match)
            sideIntersections.append(matches)
            sideScores.append(score)
            sideNegatives.append(scoreNegative)
            sideRadii.append(radius)
        intersections.append(sideIntersections)
        scores.append(sideScores)
        scoreNegatives.append(sideNegatives)
        radii.append(sideRadii)

    for index in range(4):
        familiar = node("E", -8.0)
        familiarNegative = node("I", -8.0)
        for receptor in range(36):
            edge(intersections[0][index][receptor], familiar, 1.6)
            edge(intersections[0][index][receptor], familiarNegative, 1.6)
        edge(familiar, slots[index]["target"], 12.0)
        for destination in range(4):
            edge(familiarNegative, slots[destination]["novel"], -12.0)

    outputs = []
    for side in range(2):
        output = node("E")
        outputs.append(output)
        for index in range(4):
            winner = node("E", -8.0)
            edge(radii[side][index], winner, 2.0)
            edge(slots[index]["occupied"], winner, 2.0)
            for competitor in range(4):
                if competitor != index:
                    comparison = node("E", -1.0)
                    edge(scores[side][index], comparison, 12.0)
                    edge(scoreNegatives[side][competitor], comparison, -12.0)
                    edge(comparison, winner, 2.0)
            vote = node("E", -8.0)
            edge(winner, vote, 6.0)
            edge(slots[index]["value"], vote, 6.0)
            edge(vote, output, 1.0)

    return {"neurons": neurons, "synapses": synapses,
            "inputs": inputs, "outputs": outputs}
