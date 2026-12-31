def build():
    neurons = []
    synapses = []
    inputs = []

    def unit(kind, tau, bias):
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return len(neurons) - 1

    def link(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(number, destination, weight):
        inputs.append([number, destination, weight])

    tonic = unit("I", 0.1, 1.0)
    present = unit("E", 0.1, 0.0)
    absent = unit("I", 0.1, 1.0)
    for receptor in range(36):
        port(receptor, present, 1.0)
        port(receptor, absent, -2.0)

    sensory = [[], []]
    counts = [[], []]
    for side in range(2):
        for receptor in range(36):
            trace = unit("E", 1.0, 0.0)
            binary = unit("E", 0.1, -2.88)
            inhibitory = unit("I", 0.1, 0.0)
            port(36 * side + receptor, trace, 2.0)
            link(trace, binary, 12.0)
            link(binary, inhibitory, 1.0)
            sensory[side].append(binary)
            counts[side].append(inhibitory)

    occupied = []
    occupiedCopies = []
    values = []
    writes = []
    eligibility = []
    exact = [[], []]
    intersections = [[], []]

    for slot in range(4):
        occupancy = unit("E", 0.1, -0.5)
        occupancyCopy = unit("I", 0.1, 0.0)
        value = unit("E", 0.1, -0.5)
        link(occupancy, occupancy, 2.0)
        link(occupancy, occupancyCopy, 1.0)
        link(value, value, 2.0)
        occupied.append(occupancy)
        occupiedCopies.append(occupancyCopy)
        values.append(value)

        for side in range(2):
            match = unit("E", 0.1, -8.0)
            link(tonic, match, -2.0)
            exact[side].append(match)
            intersections[side].append([])

        allocation = unit("E", 0.1, -float(2 * slot + 1))
        link(present, allocation, 2.0)
        link(occupancyCopy, allocation, -12.0)
        for previous in range(slot):
            link(occupied[previous], allocation, 2.0)
        port(72, allocation, -12.0)
        port(73, allocation, -12.0)

        eligible = unit("E", 0.5, -1.0)
        link(allocation, eligible, 6.0)
        link(exact[0][slot], eligible, 6.0)
        link(absent, eligible, -6.0)
        port(72, eligible, -12.0)
        port(73, eligible, -12.0)
        eligibility.append(eligible)

        write = unit("E", 0.1, -8.0)
        reward = unit("E", 0.1, -8.0)
        punishment = unit("I", 0.1, -8.0)
        for gate in [write, reward, punishment]:
            link(tonic, gate, -5.2)
            link(eligible, gate, 12.0)
        port(72, write, 12.0)
        port(73, write, 12.0)
        port(72, reward, 12.0)
        port(73, punishment, 12.0)
        link(write, occupancy, 12.0)
        link(reward, value, 12.0)
        link(punishment, value, -12.0)
        writes.append(write)

        for receptor in range(36):
            memory = unit("E", 0.1, -0.5)
            link(memory, memory, 2.0)
            for side in range(2):
                intersection = unit("E", 0.1, -8.0)
                link(memory, intersection, 6.0)
                link(sensory[side][receptor], intersection, 6.0)
                link(intersection, exact[side][slot], 4.0)
                link(counts[side][receptor], exact[side][slot], -2.0)
                intersections[side][slot].append(intersection)
                if side == 0:
                    link(write, intersection, 6.0)
                    link(intersection, memory, 12.0)

    nearTwo = [[], []]
    nearFour = [[], []]
    nearSix = [[], []]
    twoCopies = [[], []]
    sixCopies = [[], []]

    for side in range(2):
        for slot in range(4):
            two = unit("E", 0.1, -7.0)
            four = unit("E", 0.1, -3.0)
            six = unit("E", 0.1, 1.0)
            twoCopy = unit("I", 0.1, 0.0)
            sixCopy = unit("I", 0.1, 0.0)
            link(two, twoCopy, 1.0)
            link(six, sixCopy, 1.0)
            nearTwo[side].append(two)
            nearFour[side].append(four)
            nearSix[side].append(six)
            twoCopies[side].append(twoCopy)
            sixCopies[side].append(sixCopy)
            for receptor in range(36):
                for threshold in [two, four, six]:
                    link(intersections[side][slot][receptor], threshold, 4.0)
                    link(counts[side][receptor], threshold, -2.0)

    positive = [[], []]
    invalid = []
    for side in range(2):
        valid = unit("I", 0.1, -1.0)
        invalidSide = unit("I", 0.1, 1.0)
        link(valid, invalidSide, -4.0)
        invalid.append(invalidSide)
        for slot in range(4):
            close = unit("E", 0.1, -1.0)
            distant = unit("E", 0.1, -5.0)
            recognized = unit("E", 0.1, -1.0)
            appetitive = unit("E", 0.1, -5.0)
            link(nearTwo[side][slot], close, 4.0)
            link(nearFour[side][slot], distant, 4.0)
            port(74, distant, 4.0)
            for other in range(4):
                if other != slot:
                    link(twoCopies[side][other], close, -4.0)
                    link(sixCopies[side][other], distant, -4.0)
            link(close, recognized, 4.0)
            link(distant, recognized, 4.0)
            link(exact[side][slot], recognized, 4.0)
            link(recognized, valid, 4.0)
            link(recognized, appetitive, 4.0)
            link(values[slot], appetitive, 4.0)
            positive[side].append(appetitive)

    outputs = []
    for side in range(2):
        output = unit("E", 0.1, 0.0)
        outputs.append(output)
        for slot in range(4):
            link(positive[side][slot], output, 1.0)
        for other in range(2):
            link(invalid[other], output, -12.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}