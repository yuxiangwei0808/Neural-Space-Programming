def build():
    neurons = []
    synapses = []
    inputs = []

    def neuron(kind='E', tau=0.1, bias=0.0):
        index = len(neurons)
        neurons.append({'type': kind, 'tau': tau, 'bias': bias})
        return index

    def connect(source, destination, weight):
        synapses.append([source, destination, float(weight)])

    def drive(port, destination, weight):
        inputs.append([port, destination, float(weight)])

    cues = []
    for side in range(2):
        row = []
        for receptor in range(36):
            trace = neuron('E', 0.7)
            drive(36 * side + receptor, trace, 12)
            presence = neuron('E', 0.1, -1.8)
            connect(trace, presence, 12)
            row.append(presence)
        cues.append(row)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            bit = neuron('E', 0.1, -0.5)
            connect(bit, bit, 2)
            row.append(bit)
        memories.append(row)

    scores = []
    negative_scores = []
    counts = []
    for side in range(2):
        positive_row = []
        negative_row = []
        count = neuron('I')
        counts.append(count)
        for receptor in range(36):
            connect(cues[side][receptor], count, 1.0 / 12.0)
        for slot in range(4):
            score = neuron('E')
            negative_score = neuron('I')
            positive_row.append(score)
            negative_row.append(negative_score)
            for receptor in range(36):
                match = neuron('E', 0.1, -8)
                connect(memories[slot][receptor], match, 8)
                connect(cues[side][receptor], match, 8)
                connect(match, score, 1.0 / 6.0)
                connect(match, negative_score, 1.0 / 6.0)
        scores.append(positive_row)
        negative_scores.append(negative_row)

    occupied = []
    occupied_negative = []
    familiar = []
    familiar_negative = []
    for slot in range(4):
        occupancy = neuron('E', 0.1, -0.5)
        connect(occupancy, occupancy, 2)
        occupancy_negative = neuron('I')
        connect(occupancy, occupancy_negative, 1)
        occupied.append(occupancy)
        occupied_negative.append(occupancy_negative)
        recognition = neuron('E', 0.1, -8)
        recognition_negative = neuron('I', 0.1, -8)
        connect(scores[0][slot], recognition, 10)
        connect(scores[0][slot], recognition_negative, 10)
        familiar.append(recognition)
        familiar_negative.append(recognition_negative)

    selectors = []
    for slot in range(4):
        empty = neuron('E', 0.1, 1 - 2 * slot)
        for previous in range(slot):
            connect(occupied[previous], empty, 2)
        connect(occupied_negative[slot], empty, -4)
        for other in range(4):
            connect(familiar_negative[other], empty, -4)
        selector = neuron('E')
        connect(empty, selector, 1)
        connect(familiar[slot], selector, 1)
        selectors.append(selector)

    outcome_absent = neuron('I', 0.1, 1)
    drive(72, outcome_absent, -12)
    drive(73, outcome_absent, -12)
    address_lock = neuron('I')
    targets = []
    values = []
    negative_values = []
    for slot in range(4):
        target = neuron('E', 0.1, -7)
        connect(target, target, 8)
        connect(selectors[slot], target, 4)
        connect(address_lock, target, -4)
        connect(outcome_absent, target, -8)
        drive(72, target, 6)
        drive(73, target, 6)
        connect(target, address_lock, 4)
        connect(target, occupied[slot], 4)
        targets.append(target)

        reward = neuron('E', 0.1, -8)
        punishment = neuron('I', 0.1, -8)
        connect(target, reward, 4)
        connect(target, punishment, 4)
        drive(72, reward, 8)
        drive(73, punishment, 8)
        value = neuron('E', 0.1, -0.5)
        connect(value, value, 2)
        connect(reward, value, 8)
        connect(punishment, value, -12)
        negative_value = neuron('I')
        connect(value, negative_value, 1)
        values.append(value)
        negative_values.append(negative_value)

        for receptor in range(36):
            write = neuron('E', 0.1, -8)
            connect(target, write, 4)
            connect(cues[0][receptor], write, 8)
            connect(write, memories[slot][receptor], 8)

    close = []
    broad = []
    nearest = []
    first_two = []
    for side in range(2):
        close_row = []
        broad_row = []
        nearest_row = []
        first_two_row = []
        comparisons = []
        for slot in range(4):
            comparison_row = []
            for other in range(4):
                if slot == other:
                    comparison_row.append(-1)
                else:
                    greater = neuron('E', 0.1, -0.5)
                    connect(scores[side][slot], greater, 12)
                    connect(negative_scores[side][other], greater, -12)
                    comparison_row.append(greater)
            comparisons.append(comparison_row)
        for slot in range(4):
            near = neuron('E', 0.1, -3)
            distant = neuron('E', 0.1, -1)
            connect(scores[side][slot], near, 12)
            connect(counts[side], near, -12)
            connect(scores[side][slot], distant, 12)
            connect(counts[side], distant, -12)
            close_row.append(near)
            broad_row.append(distant)
            winner = neuron('E', 0.1, -8)
            top_two = neuron('E', 0.1, -8)
            for other in range(4):
                if slot != other:
                    connect(comparisons[slot][other], winner, 4)
                    connect(comparisons[slot][other], top_two, 8)
            nearest_row.append(winner)
            first_two_row.append(top_two)
        close.append(close_row)
        broad.append(broad_row)
        nearest.append(nearest_row)
        first_two.append(first_two_row)

    second_positive = []
    second_negative = []
    for side in range(2):
        positive_pool = neuron('I')
        negative_pool = neuron('I')
        for slot in range(4):
            positive = neuron('E', 0.1, -8)
            negative = neuron('E')
            connect(first_two[side][slot], positive, 8)
            connect(values[slot], positive, 8)
            connect(first_two[side][slot], negative, 8)
            connect(negative_values[slot], negative, -8)
            connect(positive, positive_pool, 4)
            connect(negative, negative_pool, 4)
        second_positive.append(positive_pool)
        second_negative.append(negative_pool)

    accepted_positive = []
    accepted_negative = []
    for side in range(2):
        positive_pool = neuron('E')
        negative_pool = neuron('E')
        for slot in range(4):
            close_positive = neuron('E', 0.1, -8)
            connect(nearest[side][slot], close_positive, 4)
            connect(close[side][slot], close_positive, 4)
            connect(values[slot], close_positive, 4)
            connect(close_positive, positive_pool, 4)

            close_negative = neuron('E', 0.1, -8)
            connect(nearest[side][slot], close_negative, 8)
            connect(close[side][slot], close_negative, 8)
            connect(negative_values[slot], close_negative, -8)
            connect(close_negative, negative_pool, 4)

            broad_positive = neuron('E', 0.1, -8)
            connect(nearest[side][slot], broad_positive, 8.0 / 3.0)
            connect(broad[side][slot], broad_positive, 8.0 / 3.0)
            connect(values[slot], broad_positive, 8.0 / 3.0)
            drive(74, broad_positive, 8.0 / 3.0)
            connect(second_negative[side], broad_positive, -12)
            connect(broad_positive, positive_pool, 4)

            broad_negative = neuron('E', 0.1, -8)
            connect(nearest[side][slot], broad_negative, 4)
            connect(broad[side][slot], broad_negative, 4)
            connect(negative_values[slot], broad_negative, -4)
            drive(74, broad_negative, 4)
            connect(second_positive[side], broad_negative, -12)
            connect(broad_negative, negative_pool, 4)
        accepted_positive.append(positive_pool)
        accepted_negative.append(negative_pool)

    left = neuron('E', 0.1, -8)
    right = neuron('E', 0.1, -8)
    connect(accepted_positive[0], left, 8)
    connect(accepted_negative[1], left, 8)
    connect(accepted_positive[1], right, 8)
    connect(accepted_negative[0], right, 8)

    return {'neurons': neurons, 'synapses': synapses, 'inputs': inputs, 'outputs': [left, right]}