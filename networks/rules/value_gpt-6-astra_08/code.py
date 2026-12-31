def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, bias=0.0):
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return len(neurons) - 1

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    def aggregate(kind, sources):
        destination = node(kind)
        for source in sources:
            edge(source, destination, 4.0)
        return destination

    presence = []
    for side in range(2):
        row = []
        for receptor in range(36):
            cell = node("E")
            port(36 * side + receptor, cell, 12.0)
            row.append(cell)
        presence.append(row)

    bilateral = []
    for receptor in range(36):
        cell = node("E", -8.0)
        port(receptor, cell, 6.0)
        port(36 + receptor, cell, 6.0)
        bilateral.append(cell)

    training = node("E", -8.0)
    for cell in bilateral:
        edge(cell, training, 2.0)
    delayed = node("E", -4.5)
    edge(training, delayed, 6.0)

    slots = []
    for index in range(4):
        bits = []
        for receptor in range(36):
            bits.append(node("E", -6.0))
        slots.append({
            "bits": bits,
            "occupied": node("E", -6.0),
            "occupiedI": node("I"),
            "vacant": node("I", 1.0),
            "select": node("E", -4.0),
            "selectI": node("I"),
            "trace": node("E"),
            "match": node("E", -8.0),
            "value": node("E", -3.0),
            "valueI": node("I"),
            "reward": node("E", -8.0),
            "punishment": node("I", -8.0)
        })

    familiar = node("I")
    for index in range(4):
        slot = slots[index]
        select = slot["select"]
        edge(select, select, 0.8)
        edge(delayed, select, 6.0)
        edge(slot["match"], select, 8.0)
        edge(slot["occupiedI"], select, -4.0)
        edge(familiar, select, -4.0)
        edge(slot["match"], familiar, 12.0)
        for other in range(4):
            if other != index:
                edge(slots[other]["selectI"], select, -6.0)
            if other < index:
                edge(slots[other]["vacant"], select, -4.0)
        edge(select, slot["selectI"], 12.0)
        edge(select, slot["occupied"], 7.0)
        edge(slot["occupied"], slot["occupied"], 12.0)
        edge(slot["occupied"], slot["occupiedI"], 12.0)
        edge(slot["occupiedI"], slot["vacant"], -2.0)
        edge(select, slot["trace"], 4.0)
        edge(slot["trace"], slot["trace"], 0.9)
        for receptor in range(36):
            bit = slot["bits"][receptor]
            edge(bit, bit, 12.0)
            edge(bilateral[receptor], bit, 4.0)
            edge(select, bit, 4.0)
        edge(slot["trace"], slot["reward"], 8.0)
        edge(slot["trace"], slot["punishment"], 8.0)
        port(72, slot["reward"], 4.0)
        port(73, slot["punishment"], 4.0)
        edge(slot["reward"], slot["value"], 10.0)
        edge(slot["punishment"], slot["value"], -10.0)
        edge(slot["value"], slot["value"], 6.0)
        edge(slot["value"], slot["valueI"], 12.0)

    intersections = []
    scores = []
    scoresI = []
    counts = []
    for side in range(2):
        sideIntersections = []
        sideScores = []
        sideScoresI = []
        count = node("I")
        for cell in presence[side]:
            edge(cell, count, 1.0 / 12.0)
        counts.append(count)
        for index in range(4):
            row = []
            score = node("E")
            scoreI = node("I")
            for receptor in range(36):
                cell = node("E", -6.0)
                edge(presence[side][receptor], cell, 4.0)
                edge(slots[index]["bits"][receptor], cell, 4.0)
                edge(cell, score, 1.0 / 6.0)
                edge(cell, scoreI, 1.0 / 6.0)
                if side == 0:
                    edge(cell, slots[index]["match"], 1.6)
                row.append(cell)
            sideIntersections.append(row)
            sideScores.append(score)
            sideScoresI.append(scoreI)
        intersections.append(sideIntersections)
        scores.append(sideScores)
        scoresI.append(sideScoresI)

    comparisons = []
    for side in range(2):
        matrix = []
        for first in range(4):
            row = []
            for second in range(4):
                if first == second:
                    row.append(-1)
                else:
                    cell = node("E", -0.5)
                    edge(scores[side][first], cell, 12.0)
                    edge(scoresI[side][second], cell, -12.0)
                    row.append(cell)
            matrix.append(row)
        comparisons.append(matrix)

    decisions = []
    for side in range(2):
        nearestPositive = []
        nearestNegative = []
        secondPositive = []
        secondNegative = []
        close = []
        for index in range(4):
            positive = node("E", -7.5)
            negative = node("E", -5.0)
            edge(slots[index]["value"], positive, 2.5)
            edge(slots[index]["valueI"], negative, -2.5)
            for other in range(4):
                if other != index:
                    comparison = comparisons[side][index][other]
                    edge(comparison, positive, 2.5)
                    edge(comparison, negative, 2.5)
            nearestPositive.append(positive)
            nearestNegative.append(negative)

            for winner in range(4):
                if winner != index:
                    positive = node("E", -7.5)
                    negative = node("E", -5.0)
                    edge(slots[index]["value"], positive, 2.5)
                    edge(slots[index]["valueI"], negative, -2.5)
                    comparison = comparisons[side][winner][index]
                    edge(comparison, positive, 2.5)
                    edge(comparison, negative, 2.5)
                    for other in range(4):
                        if other != index and other != winner:
                            comparison = comparisons[side][index][other]
                            edge(comparison, positive, 2.5)
                            edge(comparison, negative, 2.5)
                    secondPositive.append(positive)
                    secondNegative.append(negative)

            distance = node("E", -3.0)
            edge(scores[side][index], distance, 12.0)
            edge(counts[side], distance, -12.0)
            close.append(distance)

        positive = aggregate("E", nearestPositive)
        negative = aggregate("E", nearestNegative)
        negativeI = aggregate("I", nearestNegative)
        runnerPositive = aggregate("E", secondPositive)
        runnerNegative = aggregate("E", secondNegative)
        closeI = aggregate("I", close)

        agreePositive = node("E", -6.0)
        edge(positive, agreePositive, 4.0)
        edge(runnerPositive, agreePositive, 4.0)
        agreeNegative = node("E", -6.0)
        edge(negative, agreeNegative, 4.0)
        edge(runnerNegative, agreeNegative, 4.0)

        contextAcceptance = node("I", -6.0)
        edge(agreePositive, contextAcceptance, 4.0)
        edge(agreeNegative, contextAcceptance, 4.0)
        port(74, contextAcceptance, 4.0)

        invalid = node("I", 1.0)
        edge(closeI, invalid, -4.0)
        edge(contextAcceptance, invalid, -4.0)
        conflict = node("I", -6.0)
        edge(positive, conflict, 4.0)
        edge(negative, conflict, 4.0)
        decisions.append({"positive": positive, "negativeI": negativeI,
                          "invalid": invalid, "conflict": conflict})

    outputs = []
    for side in range(2):
        output = node("E", -2.0)
        edge(decisions[side]["positive"], output, 4.0)
        edge(decisions[side]["negativeI"], output, -4.0)
        for other in range(2):
            edge(decisions[other]["invalid"], output, -4.0)
            edge(decisions[other]["conflict"], output, -4.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses,
            "inputs": inputs, "outputs": outputs}