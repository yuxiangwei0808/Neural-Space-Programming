def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, bias=0.0):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    sensors = []
    for receptor in range(72):
        cell = node("E", -8.0)
        port(receptor, cell, 12.0)
        sensors.append(cell)

    present = node("I", -8.0)
    for receptor in range(36):
        port(receptor, present, 2.0)

    trace = []
    for receptor in range(36):
        cell = node("E", -0.5)
        edge(cell, cell, 2.0)
        edge(sensors[receptor], cell, 12.0)
        edge(present, cell, -6.0)
        trace.append(cell)

    occupied = []
    occupiedcopy = []
    selectors = []
    writes = []
    values = []
    for slot in range(4):
        cell = node("E", -0.5)
        edge(cell, cell, 2.0)
        occupied.append(cell)
        copy = node("I")
        edge(cell, copy, 1.0)
        occupiedcopy.append(copy)

        selector = node("E", -0.5)
        edge(selector, selector, 2.0)
        selectors.append(selector)

        write = node("E", -8.0)
        edge(selector, write, 6.0)
        port(72, write, 6.0)
        port(73, write, 6.0)
        edge(write, cell, 4.0)
        writes.append(write)

        positive = node("E", -8.0)
        negative = node("I", -8.0)
        edge(selector, positive, 6.0)
        edge(selector, negative, 6.0)
        port(72, positive, 6.0)
        port(73, negative, 6.0)
        value = node("E", -0.5)
        edge(value, value, 2.0)
        edge(positive, value, 8.0)
        edge(negative, value, -8.0)
        values.append(value)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            cell = node("E", -0.5)
            edge(cell, cell, 2.0)
            gate = node("E", -8.0)
            edge(trace[receptor], gate, 6.0)
            edge(writes[slot], gate, 6.0)
            edge(gate, cell, 4.0)
            row.append(cell)
        memories.append(row)

    near = []
    withinfour = []
    withinseven = []
    for side in range(2):
        nearrow = []
        fourrow = []
        sevenrow = []
        for slot in range(4):
            distance = node("I", 0.5)
            for receptor in range(36):
                address = side * 36 + receptor
                edge(sensors[address], distance, 1.0 / 12.0)
                overlap = node("I", -7.5)
                edge(memories[slot][receptor], overlap, 4.0)
                port(address, overlap, 6.0)
                edge(overlap, distance, -1.0 / 6.0)
            close = node("E", 3.0)
            four = node("E", 5.0)
            seven = node("I", 7.0)
            edge(distance, close, -12.0)
            edge(distance, four, -12.0)
            edge(distance, seven, -12.0)
            nearrow.append(close)
            fourrow.append(four)
            sevenrow.append(seven)
        near.append(nearrow)
        withinfour.append(fourrow)
        withinseven.append(sevenrow)

    matched = node("I")
    for slot in range(4):
        edge(near[0][slot], matched, 2.0)

    commands = []
    for slot in range(4):
        available = node("E", 1.0 - 2.0 * slot)
        for previous in range(slot):
            edge(occupied[previous], available, 2.0)
        edge(occupiedcopy[slot], available, -2.0)
        edge(matched, available, -4.0)
        command = node("E")
        edge(available, command, 2.0)
        edge(near[0][slot], command, 2.0)
        commands.append(command)

    for slot in range(4):
        setting = node("E", -8.0)
        clearing = node("I", -8.0)
        edge(commands[slot], setting, 6.0)
        for other in range(4):
            if other != slot:
                edge(commands[other], clearing, 6.0)
        for receptor in range(36):
            port(receptor, setting, 1.0)
            port(receptor, clearing, 1.0)
        edge(setting, selectors[slot], 8.0)
        edge(clearing, selectors[slot], -8.0)

    accepted = []
    appetitive = []
    for side in range(2):
        multiple = node("I", -8.0)
        for slot in range(4):
            edge(near[side][slot], multiple, 6.0)
        acceptrow = []
        appetiterow = []
        for slot in range(4):
            ordinary = node("E", -4.0)
            edge(near[side][slot], ordinary, 6.0)
            edge(multiple, ordinary, -12.0)

            contextual = node("E", -8.0)
            edge(withinfour[side][slot], contextual, 6.0)
            port(74, contextual, 6.0)
            for other in range(4):
                if other != slot:
                    edge(withinseven[side][other], contextual, -12.0)

            accept = node("E")
            edge(ordinary, accept, 1.0)
            edge(contextual, accept, 1.0)
            appetite = node("E", -8.0)
            edge(accept, appetite, 6.0)
            edge(values[slot], appetite, 6.0)
            acceptrow.append(accept)
            appetiterow.append(appetite)
        accepted.append(acceptrow)
        appetitive.append(appetiterow)

    outputs = []
    for side in range(2):
        output = node("E", -8.0)
        for slot in range(4):
            edge(appetitive[side][slot], output, 4.0)
            edge(accepted[0][slot], output, 4.0)
            edge(accepted[1][slot], output, 4.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}