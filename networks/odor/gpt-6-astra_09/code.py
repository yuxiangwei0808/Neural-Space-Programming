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

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    presence = [[], []]
    common = []
    differences = []
    for receptor in range(36):
        for side in range(2):
            p = cell("E", -1.4)
            port(36 * side + receptor, p, 3.0)
            presence[side].append(p)
            d = cell("I", -1.1)
            port(36 * side + receptor, d, 3.0)
            port(36 * (1 - side) + receptor, d, -3.0)
            differences.append(d)
        c = cell("E", -3.8)
        port(receptor, c, 3.0)
        port(36 + receptor, c, 3.0)
        common.append(c)

    training = cell("E", -7.5)
    trainingBrake = cell("I", -7.5)
    for destination in [training, trainingBrake]:
        for source in common:
            link(source, destination, 1.5)
        for source in differences:
            link(source, destination, -1.5)

    occupied = []
    occupiedBrake = []
    memories = []
    for slot in range(4):
        occupancy = cell("E", -0.5)
        link(occupancy, occupancy, 2.0)
        occupied.append(occupancy)
        occupancyBrake = cell("I", 0.0)
        link(occupancy, occupancyBrake, 1.0)
        occupiedBrake.append(occupancyBrake)
        if slot == 0:
            writeBrake = cell("I", 1.0)
        else:
            writeBrake = cell("I", 5.0)
            link(occupiedBrake[slot - 1], writeBrake, -4.0)
        link(occupancy, writeBrake, 4.0)
        link(trainingBrake, writeBrake, -4.0)
        memory = []
        for receptor in range(36):
            bit = cell("E", -1.0)
            link(bit, bit, 8.0)
            link(common[receptor], bit, 4.0)
            link(writeBrake, bit, -5.0)
            memory.append(bit)
        memories.append(memory)

    intersections = [[], []]
    scores = [[], []]
    scoreBrakes = [[], []]
    counts = []
    for side in range(2):
        count = cell("I", 0.0)
        counts.append(count)
        for source in presence[side]:
            link(source, count, 1.0 / 12.0)
        for slot in range(4):
            intersection = []
            score = cell("E", 0.0)
            scoreBrake = cell("I", 0.0)
            scores[side].append(score)
            scoreBrakes[side].append(scoreBrake)
            for receptor in range(36):
                conjunction = cell("E", -1.0)
                link(presence[side][receptor], conjunction, 1.0)
                link(memories[slot][receptor], conjunction, 1.0)
                link(conjunction, score, 1.0 / 6.0)
                link(conjunction, scoreBrake, 1.0 / 6.0)
                intersection.append(conjunction)
            intersections[side].append(intersection)

    values = []
    for slot in range(4):
        recognition = cell("E", -6.5)
        link(training, recognition, 2.0)
        for source in intersections[0][slot]:
            link(source, recognition, 1.0)
        eligibility = cell("E", 0.0)
        link(eligibility, eligibility, 0.9)
        link(recognition, eligibility, 4.0)
        reward = cell("E", -8.0)
        punishment = cell("I", -8.0)
        completion = cell("E", -8.0)
        for destination in [reward, punishment, completion]:
            link(eligibility, destination, 8.0)
        port(72, reward, 6.4)
        port(73, punishment, 6.4)
        port(72, completion, 6.4)
        port(73, completion, 6.4)
        link(completion, occupied[slot], 4.0)
        value = cell("E", -0.5)
        link(value, value, 2.0)
        link(reward, value, 4.0)
        link(punishment, value, -4.0)
        values.append(value)

    outputs = []
    for side in range(2):
        output = cell("E", 0.0)
        outputs.append(output)
        for slot in range(4):
            acceptance = cell("E", -3.0)
            link(scores[side][slot], acceptance, 12.0)
            link(counts[side], acceptance, -12.0)
            port(74, acceptance, 2.0)
            response = cell("E", -1.0)
            link(acceptance, response, 1.0)
            link(values[slot], response, 1.0)
            link(response, output, 1.0)
            for competitor in range(4):
                if competitor != slot:
                    veto = cell("I", 1.0)
                    link(scores[side][competitor], veto, 12.0)
                    link(scoreBrakes[side][slot], veto, -12.0)
                    link(veto, response, -2.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
