def addNeuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def addSyn(synapses, src, dst, w):
    synapses.append([src, dst, w])


def addInp(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []

    numRec = 36
    numSlots = 4
    tau = 0.1

    leftRec = []
    rightRec = []
    for r in range(numRec):
        ln = addNeuron(neurons, "E", tau, -2.0)
        leftRec.append(ln)
        addInp(inputs, r, ln, 6.0)

        rn = addNeuron(neurons, "E", tau, -2.0)
        rightRec.append(rn)
        addInp(inputs, numRec + r, rn, 6.0)

    odorOnE = addNeuron(neurons, "E", tau, -2.0)
    odorOnI = addNeuron(neurons, "I", tau, -2.0)
    for r in range(numRec):
        addInp(inputs, r, odorOnE, 3.0)
        addInp(inputs, r, odorOnI, 3.0)

    trace = []
    for r in range(numRec):
        tn = addNeuron(neurons, "E", tau, -2.0)
        trace.append(tn)
        addSyn(synapses, tn, tn, 5.0)
        addSyn(synapses, odorOnI, tn, -6.0)
        addSyn(synapses, leftRec[r], tn, 11.0)

    mem = []
    for j in range(numSlots):
        slotMem = []
        for r in range(numRec):
            mn = addNeuron(neurons, "E", tau, -4.0)
            slotMem.append(mn)
            addSyn(synapses, mn, mn, 10.0)
            addSyn(synapses, trace[r], mn, 3.0)
        mem.append(slotMem)

    writeM = []
    setAppE = []
    setAppI = []
    setAveE = []
    setAveI = []
    occ = []
    occI = []
    valApp = []
    valAve = []
    exactMatchE = []
    exactMatchI = []
    firstFree = []
    targetSlot = []

    for j in range(numSlots):
        writeM.append(addNeuron(neurons, "E", tau, -7.5))
        setAppE.append(addNeuron(neurons, "E", tau, -7.5))
        setAppI.append(addNeuron(neurons, "I", tau, -7.5))
        setAveE.append(addNeuron(neurons, "E", tau, -7.5))
        setAveI.append(addNeuron(neurons, "I", tau, -7.5))
        occ.append(addNeuron(neurons, "E", tau, -4.0))
        occI.append(addNeuron(neurons, "I", tau, -1.0))
        valApp.append(addNeuron(neurons, "E", tau, -3.0))
        valAve.append(addNeuron(neurons, "E", tau, -3.0))
        exactMatchE.append(addNeuron(neurons, "E", tau, -7.5))
        exactMatchI.append(addNeuron(neurons, "I", tau, -7.5))
        if j == 0:
            firstFree.append(addNeuron(neurons, "E", tau, -2.0))
        else:
            firstFree.append(addNeuron(neurons, "E", tau, -4.5))
        targetSlot.append(addNeuron(neurons, "E", tau, -2.0))

    for j in range(numSlots):
        for r in range(numRec):
            addSyn(synapses, writeM[j], mem[j][r], 3.0)

        addSyn(synapses, targetSlot[j], writeM[j], 5.0)
        addInp(inputs, 72, writeM[j], 5.0)
        addInp(inputs, 73, writeM[j], 5.0)

        addSyn(synapses, targetSlot[j], setAppE[j], 5.0)
        addInp(inputs, 72, setAppE[j], 5.0)
        addSyn(synapses, targetSlot[j], setAppI[j], 5.0)
        addInp(inputs, 72, setAppI[j], 5.0)

        addSyn(synapses, targetSlot[j], setAveE[j], 5.0)
        addInp(inputs, 73, setAveE[j], 5.0)
        addSyn(synapses, targetSlot[j], setAveI[j], 5.0)
        addInp(inputs, 73, setAveI[j], 5.0)

        addSyn(synapses, occ[j], occ[j], 10.0)
        addSyn(synapses, writeM[j], occ[j], 6.0)
        addSyn(synapses, occ[j], occI[j], 3.0)

        addSyn(synapses, valApp[j], valApp[j], 6.0)
        addSyn(synapses, setAppE[j], valApp[j], 8.0)
        addSyn(synapses, setAveI[j], valApp[j], -12.0)

        addSyn(synapses, valAve[j], valAve[j], 6.0)
        addSyn(synapses, setAveE[j], valAve[j], 8.0)
        addSyn(synapses, setAppI[j], valAve[j], -12.0)

        if j == 0:
            addSyn(synapses, odorOnE, firstFree[j], 4.0)
        else:
            addSyn(synapses, occ[j - 1], firstFree[j], 3.0)
            addSyn(synapses, odorOnE, firstFree[j], 3.0)
        addSyn(synapses, occI[j], firstFree[j], -5.0)
        for k in range(numSlots):
            addSyn(synapses, exactMatchI[k], firstFree[j], -5.0)

        addSyn(synapses, targetSlot[j], targetSlot[j], 5.0)
        addSyn(synapses, odorOnI, targetSlot[j], -6.0)
        addSyn(synapses, firstFree[j], targetSlot[j], 12.0)
        addSyn(synapses, exactMatchE[j], targetSlot[j], 12.0)

    outNodes = []
    for s in range(2):
        portOffset = s * numRec
        recLayer = leftRec
        if s == 1:
            recLayer = rightRec

        countI = addNeuron(neurons, "I", tau, 0.0)
        for r in range(numRec):
            addSyn(synapses, recLayer[r], countI, 1.0 / 12.0)

        dotE = []
        dotI = []
        for j in range(numSlots):
            de = addNeuron(neurons, "E", tau, 0.0)
            di = addNeuron(neurons, "I", tau, 0.0)
            dotE.append(de)
            dotI.append(di)
            for r in range(numRec):
                andNode = addNeuron(neurons, "E", tau, -8.0)
                addInp(inputs, portOffset + r, andNode, 6.0)
                addSyn(synapses, mem[j][r], andNode, 6.0)
                addSyn(synapses, andNode, de, 1.0 / 6.0)
                addSyn(synapses, andNode, di, 1.0 / 6.0)

        if s == 0:
            for j in range(numSlots):
                addSyn(synapses, dotE[j], exactMatchE[j], 9.5)
                addSyn(synapses, dotE[j], exactMatchI[j], 9.5)

        beatI = []
        for k in range(numSlots):
            row = []
            for j in range(numSlots):
                if k == j:
                    row.append(-1)
                else:
                    bn = addNeuron(neurons, "I", tau, -0.5)
                    addSyn(synapses, dotE[k], bn, 12.0)
                    addSyn(synapses, dotI[j], bn, -12.0)
                    row.append(bn)
            beatI.append(row)

        passE = []
        for j in range(numSlots):
            pn = addNeuron(neurons, "E", tau, -2.5)
            addSyn(synapses, dotE[j], pn, 12.0)
            addSyn(synapses, countI, pn, -12.0)
            addInp(inputs, 74, pn, 2.5)
            passE.append(pn)

        outNode = addNeuron(neurons, "E", tau, 0.5)
        outNodes.append(outNode)

        for j in range(numSlots):
            winApp = addNeuron(neurons, "E", tau, -4.5)
            addSyn(synapses, passE[j], winApp, 3.0)
            addSyn(synapses, valApp[j], winApp, 3.0)
            for k in range(numSlots):
                if k != j:
                    addSyn(synapses, beatI[k][j], winApp, -6.0)
            addSyn(synapses, winApp, outNode, 0.5)

            winAve = addNeuron(neurons, "I", tau, -4.5)
            addSyn(synapses, passE[j], winAve, 3.0)
            addSyn(synapses, valAve[j], winAve, 3.0)
            for k in range(numSlots):
                if k != j:
                    addSyn(synapses, beatI[k][j], winAve, -6.0)
            addSyn(synapses, winAve, outNode, -0.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outNodes[0], outNodes[1]],
    }
