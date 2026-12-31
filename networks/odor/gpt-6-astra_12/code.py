def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, tau, bias):
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return len(neurons) - 1

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    cue = node("E", 0.1, -1.0)
    training = node("E", 0.1, -1.0)
    edge(cue, training, 2.0)
    for receptor in range(36):
        port(receptor, cue, 0.5)
        forward = node("I", 0.1, -1.2)
        backward = node("I", 0.1, -1.2)
        port(receptor, forward, 3.0)
        port(receptor + 36, forward, -3.0)
        port(receptor, backward, -3.0)
        port(receptor + 36, backward, 3.0)
        edge(forward, training, -12.0)
        edge(backward, training, -12.0)

    presence = [[], []]
    for side in range(2):
        for receptor in range(36):
            sensor = node("I", 0.1, -2.0)
            port(36 * side + receptor, sensor, 4.0)
            presence[side].append(sensor)

    used = []
    values = []
    scores = [[], []]
    negatives = [[], []]
    confidence = [[], []]

    for slot in range(4):
        occupied = node("E", 0.1, -2.0)
        occupiedcopy = node("I", 0.1, 0.0)
        edge(occupied, occupied, 4.0)
        edge(occupied, occupiedcopy, 1.0)
        used.append(occupied)

        value = node("E", 0.1, -2.0)
        edge(value, value, 4.0)
        values.append(value)

        if slot == 0:
            write = node("E", 0.1, -1.0)
        else:
            write = node("E", 0.1, -3.0)
            edge(used[slot - 1], write, 2.0)
        edge(training, write, 2.0)
        edge(occupiedcopy, write, -4.0)

        eligibility = node("E", 1.0, 0.0)
        edge(write, eligibility, 12.0)

        commit = node("E", 0.1, -8.0)
        port(72, commit, 7.0)
        port(73, commit, 7.0)
        edge(eligibility, commit, 6.0)
        edge(commit, occupied, 4.0)

        reward = node("E", 0.1, -8.0)
        port(72, reward, 7.0)
        edge(eligibility, reward, 6.0)
        edge(reward, value, 4.0)

        punishment = node("I", 0.1, -8.0)
        port(73, punishment, 7.0)
        edge(eligibility, punishment, 6.0)
        edge(punishment, value, -8.0)

        recognition = node("E", 0.1, -8.0)
        edge(training, recognition, 3.0)
        edge(recognition, eligibility, 12.0)

        memory = []
        for receptor in range(36):
            bit = node("E", 0.1, -4.0)
            edge(bit, bit, 6.0)
            edge(write, bit, 3.0)
            port(receptor, bit, 3.0)
            memory.append(bit)

        for side in range(2):
            score = node("E", 0.1, 0.0)
            negative = node("I", 0.1, 0.0)
            near = node("E", 0.1, -3.0)
            scores[side].append(score)
            negatives[side].append(negative)
            confidence[side].append(near)
            port(74, near, 2.0)

            for receptor in range(36):
                match = node("E", 0.1, -4.0)
                edge(memory[receptor], match, 3.0)
                port(36 * side + receptor, match, 3.0)
                edge(match, score, 1.0 / 6.0)
                edge(match, negative, 1.0 / 6.0)
                edge(match, near, 2.0)
                edge(presence[side][receptor], near, -1.0)
                if side == 0:
                    edge(match, recognition, 1.0)

    outputs = []
    for side in range(2):
        output = node("E", 0.1, 0.0)
        outputs.append(output)
        for slot in range(4):
            winner = node("E", 0.1, 1.0)
            for competitor in range(4):
                if competitor != slot:
                    veto = node("I", 0.1, 1.0)
                    edge(scores[side][competitor], veto, 12.0)
                    edge(negatives[side][slot], veto, -12.0)
                    edge(veto, winner, -3.0)
            choice = node("E", 0.1, -7.0)
            edge(winner, choice, 3.0)
            edge(confidence[side][slot], choice, 3.0)
            edge(values[slot], choice, 3.0)
            edge(choice, output, 1.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
