def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, tau, bias):
        index = len(neurons)
        neurons.append({'type': kind, 'tau': tau, 'bias': bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    def copy(source, kind):
        destination = cell(kind, 0.1, 0.0)
        edge(source, destination, 1.0)
        return destination

    presence = []
    for side in range(2):
        row = []
        for receptor in range(36):
            trace = cell('E', 0.8, 0.0)
            port(36 * side + receptor, trace, 12.0)
            digit = cell('E', 0.1, -2.0)
            edge(trace, digit, 12.0)
            row.append(digit)
        presence.append(row)

    selected = []
    selectedInhibitory = []
    occupied = []
    occupiedInhibitory = []
    value = []
    valueInhibitory = []
    memory = []
    for slot in range(4):
        selection = cell('E', 0.1, -3.0)
        edge(selection, selection, 1.0)
        port(72, selection, 3.0)
        port(73, selection, 3.0)
        selected.append(selection)
        selectedInhibitory.append(copy(selection, 'I'))

        filled = cell('E', 0.2, -1.0)
        edge(filled, filled, 3.0)
        edge(selection, filled, 2.0)
        occupied.append(filled)
        occupiedInhibitory.append(copy(filled, 'I'))

        preference = cell('E', 0.1, -0.5)
        edge(preference, preference, 2.0)
        value.append(preference)
        valueInhibitory.append(copy(preference, 'I'))

        reward = cell('E', 0.1, -2.5)
        punishment = cell('I', 0.1, -2.5)
        edge(selection, reward, 2.0)
        edge(selection, punishment, 2.0)
        port(72, reward, 2.0)
        port(73, punishment, 2.0)
        edge(reward, preference, 12.0)
        edge(punishment, preference, -12.0)

        row = []
        for receptor in range(36):
            bit = cell('E', 0.1, -1.2)
            edge(bit, bit, 3.0)
            edge(presence[0][receptor], bit, 0.65)
            edge(selection, bit, 1.0)
            row.append(bit)
        memory.append(row)

    score = []
    scoreInhibitory = []
    countInhibitory = []
    for side in range(2):
        count = cell('I', 0.1, 0.0)
        for receptor in range(36):
            edge(presence[side][receptor], count, 1.0 / 12.0)
        countInhibitory.append(count)
        positive = []
        negative = []
        for slot in range(4):
            total = cell('E', 0.1, 0.0)
            totalInhibitory = cell('I', 0.1, 0.0)
            for receptor in range(36):
                conjunction = cell('E', 0.1, -2.5)
                edge(memory[slot][receptor], conjunction, 2.0)
                edge(presence[side][receptor], conjunction, 2.0)
                edge(conjunction, total, 1.0 / 6.0)
                edge(conjunction, totalInhibitory, 1.0 / 6.0)
            positive.append(total)
            negative.append(totalInhibitory)
        score.append(positive)
        scoreInhibitory.append(negative)

    matches = []
    matchesInhibitory = []
    for slot in range(4):
        match = cell('E', 0.1, -8.0)
        edge(score[0][slot], match, 12.0)
        matches.append(match)
        matchesInhibitory.append(copy(match, 'I'))
        edge(match, selected[slot], 2.0)

    for slot in range(4):
        if slot == 0:
            available = cell('E', 0.1, 1.0)
        else:
            available = cell('E', 0.1, -1.0)
            edge(occupied[slot - 1], available, 2.0)
        edge(occupiedInhibitory[slot], available, -4.0)
        for other in range(4):
            edge(matchesInhibitory[other], available, -4.0)
            if other != slot:
                edge(selectedInhibitory[other], available, -4.0)
        edge(available, selected[slot], 2.0)

    contextVeto = cell('I', 0.1, 1.0)
    port(74, contextVeto, -12.0)

    pairs = []
    pairPositive = []
    pairNegative = []
    for first in range(4):
        for second in range(first + 1, 4):
            pairs.append([first, second])
            positive = cell('E', 0.1, -5.0)
            negative = cell('E', 0.1, 3.0)
            edge(value[first], positive, 4.0)
            edge(value[second], positive, 4.0)
            edge(valueInhibitory[first], negative, -4.0)
            edge(valueInhibitory[second], negative, -4.0)
            pairPositive.append(positive)
            pairNegative.append(negative)

    positiveEvidence = []
    negativeEvidence = []
    for side in range(2):
        comparison = []
        for first in range(4):
            row = []
            for second in range(4):
                if first == second:
                    row.append(-1)
                else:
                    greater = cell('E', 0.1, -0.5)
                    edge(score[side][first], greater, 12.0)
                    edge(scoreInhibitory[side][second], greater, -12.0)
                    row.append(greater)
            comparison.append(row)

        positive = cell('E', 0.1, 0.0)
        negative = cell('E', 0.1, 0.0)
        positiveEvidence.append(positive)
        negativeEvidence.append(negative)
        extendedRecognition = []

        for slot in range(4):
            nearest = cell('E', 0.1, -6.5)
            for other in range(4):
                if slot != other:
                    edge(comparison[slot][other], nearest, 3.0)

            close = cell('E', 0.1, -2.5)
            extended = cell('E', 0.1, -0.5)
            edge(score[side][slot], close, 12.0)
            edge(countInhibitory[side], close, -12.0)
            edge(score[side][slot], extended, 12.0)
            edge(countInhibitory[side], extended, -12.0)

            closePositive = cell('E', 0.1, -6.5)
            edge(nearest, closePositive, 3.0)
            edge(close, closePositive, 3.0)
            edge(value[slot], closePositive, 3.0)
            edge(closePositive, positive, 1.0)

            closeNegative = cell('E', 0.1, -3.5)
            edge(nearest, closeNegative, 3.0)
            edge(close, closeNegative, 3.0)
            edge(valueInhibitory[slot], closeNegative, -3.0)
            edge(closeNegative, negative, 1.0)

            recognized = cell('E', 0.1, -5.0)
            edge(nearest, recognized, 4.0)
            edge(extended, recognized, 4.0)
            extendedRecognition.append(recognized)

        for index in range(len(pairs)):
            first = pairs[index][0]
            second = pairs[index][1]
            leadingPair = cell('E', 0.1, -8.0)
            for other in range(4):
                if other != first and other != second:
                    edge(comparison[first][other], leadingPair, 2.5)
                    edge(comparison[second][other], leadingPair, 2.5)

            extendedPositive = cell('E', 0.1, -6.5)
            extendedNegative = cell('E', 0.1, -6.5)
            edge(leadingPair, extendedPositive, 3.0)
            edge(leadingPair, extendedNegative, 3.0)
            edge(pairPositive[index], extendedPositive, 3.0)
            edge(pairNegative[index], extendedNegative, 3.0)
            edge(contextVeto, extendedPositive, -12.0)
            edge(contextVeto, extendedNegative, -12.0)
            for slot in range(4):
                edge(extendedRecognition[slot], extendedPositive, 3.0)
                edge(extendedRecognition[slot], extendedNegative, 3.0)
            edge(extendedPositive, positive, 1.0)
            edge(extendedNegative, negative, 1.0)

    left = cell('E', 0.1, -5.0)
    right = cell('E', 0.1, -5.0)
    edge(positiveEvidence[0], left, 4.0)
    edge(negativeEvidence[1], left, 4.0)
    edge(positiveEvidence[1], right, 4.0)
    edge(negativeEvidence[0], right, 4.0)

    return {'neurons': neurons, 'synapses': synapses, 'inputs': inputs, 'outputs': [left, right]}