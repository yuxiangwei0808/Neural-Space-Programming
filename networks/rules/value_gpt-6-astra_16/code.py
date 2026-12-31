def build():
    neurons = []
    synapses = []
    inputs = []

    def neuron(kind, bias=0.0, tau=0.1):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def bank(count, kind, bias=0.0, tau=0.1):
        result = []
        for i in range(count):
            result.append(neuron(kind, bias, tau))
        return result

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    receptors = []
    for side in range(2):
        row = bank(36, "E")
        receptors.append(row)
        for i in range(36):
            port(36 * side + i, row[i], 2.0)

    mismatches = []
    for side in range(2):
        for i in range(36):
            cell = neuron("I")
            mismatches.append(cell)
            port(36 * side + i, cell, 6.0)
            port(36 * (1 - side) + i, cell, -12.0)

    conditioning = neuron("E", -2.5)
    for cell in receptors[0]:
        edge(cell, conditioning, 0.75)
    for cell in mismatches:
        edge(cell, conditioning, -12.0)

    writers = bank(4, "E", -7.0)
    neurons[writers[0]]["bias"] = -4.0
    allocated = bank(4, "E", -3.0)
    filled = bank(4, "E", -3.0)
    filledi = bank(4, "I")
    memories = []
    for j in range(4):
        edge(conditioning, writers[j], 3.0)
        edge(filledi[j], writers[j], -12.0)
        if j > 0:
            edge(filled[j - 1], writers[j], 3.0)
        for i in range(36):
            port(i, writers[j], 0.5)
        edge(writers[j], allocated[j], 4.0)
        edge(allocated[j], allocated[j], 5.0)
        edge(allocated[j], filled[j], 2.0)
        edge(filled[j], filled[j], 5.0)
        edge(filled[j], filledi[j], 1.0)
        port(72, filled[j], 2.0)
        port(73, filled[j], 2.0)
        row = bank(36, "E", -3.0)
        memories.append(row)
        for i in range(36):
            edge(row[i], row[i], 5.0)
            edge(receptors[0][i], row[i], 2.0)
            edge(writers[j], row[i], 2.0)

    distancei = []
    distancee = []
    near = []
    for side in range(2):
        di = bank(4, "I")
        de = bank(4, "E")
        close = bank(4, "E", 3.5)
        distancei.append(di)
        distancee.append(de)
        near.append(close)
        for j in range(4):
            edge(di[j], close[j], -12.0)
            for i in range(36):
                intersection = neuron("I", -1.0)
                edge(receptors[side][i], intersection, 1.0)
                edge(memories[j][i], intersection, 1.0)
                for destination in (di[j], de[j]):
                    edge(receptors[side][i], destination, 1.0 / 12.0)
                    edge(memories[j][i], destination, 1.0 / 12.0)
                    edge(intersection, destination, -1.0 / 6.0)

    values = bank(4, "E", -0.5)
    valuei = bank(4, "I")
    for j in range(4):
        recall = neuron("E", -4.5)
        edge(conditioning, recall, 3.0)
        edge(near[0][j], recall, 3.0)
        trace = neuron("E", 0.0, 1.0)
        edge(writers[j], trace, 12.0)
        edge(recall, trace, 12.0)
        eligible = neuron("E", -1.8)
        edge(trace, eligible, 12.0)
        reward = neuron("E", -4.0)
        punishment = neuron("I", -4.0)
        edge(eligible, reward, 2.0)
        edge(eligible, punishment, 2.0)
        port(72, reward, 3.0)
        port(73, punishment, 3.0)
        edge(values[j], values[j], 2.0)
        edge(reward, values[j], 6.0)
        edge(punishment, values[j], -6.0)
        edge(values[j], valuei[j], 1.0)

    accepted = []
    for side in range(2):
        nearest = bank(4, "E", -7.5)
        top = bank(4, "E", -4.5)
        smallpositive = []
        smallnegative = []
        toppositive = []
        topnegative = []
        for j in range(4):
            for h in range(4):
                if h != j:
                    comparison = neuron("E", 0.5)
                    edge(distancee[side][h], comparison, 12.0)
                    edge(distancei[side][j], comparison, -12.0)
                    edge(comparison, nearest[j], 3.0)
                    edge(comparison, top[j], 3.0)
            small = neuron("E", -4.5)
            edge(nearest[j], small, 3.0)
            edge(near[side][j], small, 3.0)
            sp = neuron("E", -4.5)
            sn = neuron("E", -1.5)
            tp = neuron("E", -4.5)
            tn = neuron("E", -1.5)
            smallpositive.append(sp)
            smallnegative.append(sn)
            toppositive.append(tp)
            topnegative.append(tn)
            edge(small, sp, 3.0)
            edge(values[j], sp, 3.0)
            edge(small, sn, 3.0)
            edge(valuei[j], sn, -3.0)
            edge(top[j], tp, 3.0)
            edge(values[j], tp, 3.0)
            edge(top[j], tn, 3.0)
            edge(valuei[j], tn, -3.0)
        sideaccepted = []
        for smallcells, topcells in ((smallpositive, toppositive), (smallnegative, topnegative)):
            consensus = neuron("E", -4.5)
            for cell in topcells:
                edge(cell, consensus, 3.0)
            contextual = neuron("E", -7.5)
            edge(consensus, contextual, 3.0)
            port(74, contextual, 3.0)
            for cell in nearest:
                edge(cell, contextual, 3.0)
            accept = neuron("E")
            for cell in smallcells:
                edge(cell, accept, 1.0)
            edge(contextual, accept, 1.0)
            sideaccepted.append(accept)
        accepted.append(sideaccepted)

    left = neuron("E", -4.5)
    right = neuron("E", -4.5)
    edge(accepted[0][0], left, 3.0)
    edge(accepted[1][1], left, 3.0)
    edge(accepted[1][0], right, 3.0)
    edge(accepted[0][1], right, 3.0)
    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": [left, right]}