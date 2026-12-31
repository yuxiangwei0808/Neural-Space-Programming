def addNeuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def addSyn(synapses, src, dst, w):
    synapses.append([src, dst, w])


def addIn(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []

    numRec = 36
    numSlots = 4
    numSides = 2

    activeI = addNeuron(neurons, "I", 0.1, -0.3)
    odorOn = addNeuron(neurons, "E", 0.1, -1.0)
    timer1 = addNeuron(neurons, "E", 0.25, 1.0)
    clearBufI = addNeuron(neurons, "I", 0.1, -5.6)

    for p in range(74):
        addIn(inputs, p, activeI, 2.0)
        addIn(inputs, p, clearBufI, -4.0)
    for p in range(numRec):
        addIn(inputs, p, odorOn, 2.0)
    addIn(inputs, 72, odorOn, -8.0)
    addIn(inputs, 73, odorOn, -8.0)
    addIn(inputs, 72, timer1, -6.0)
    addIn(inputs, 73, timer1, -6.0)
    addSyn(synapses, activeI, timer1, -4.0)
    addSyn(synapses, timer1, clearBufI, 8.0)
    addSyn(synapses, activeI, clearBufI, -12.0)

    buf = []
    for i in range(numRec):
        n = addNeuron(neurons, "E", 0.1, -5.0)
        buf.append(n)
        addIn(inputs, i, n, 4.0)
        addIn(inputs, i + numRec, n, 4.0)
        addSyn(synapses, n, n, 6.5)
        addSyn(synapses, clearBufI, n, -5.0)

    nextEmpty = []
    sel = []
    writeApp = []
    writeAv = []
    writeAppI = []
    writeAvI = []
    occ = []
    occI = []
    app = []
    appI = []
    av = []
    avI = []
    mem = []

    for s in range(numSlots):
        if s == 0:
            neBias = -2.0
        else:
            neBias = -5.0
        nextEmpty.append(addNeuron(neurons, "E", 0.1, neBias))
        sel.append(addNeuron(neurons, "E", 0.1, -1.8))
        writeApp.append(addNeuron(neurons, "E", 0.1, -6.0))
        writeAv.append(addNeuron(neurons, "E", 0.1, -6.0))
        writeAppI.append(addNeuron(neurons, "I", 0.1, -6.0))
        writeAvI.append(addNeuron(neurons, "I", 0.1, -6.0))
        occ.append(addNeuron(neurons, "E", 0.1, -1.0))
        occI.append(addNeuron(neurons, "I", 0.1, -1.0))
        app.append(addNeuron(neurons, "E", 0.1, -1.0))
        appI.append(addNeuron(neurons, "I", 0.1, -1.0))
        av.append(addNeuron(neurons, "E", 0.1, -1.0))
        avI.append(addNeuron(neurons, "I", 0.1, -1.0))
        slotMem = []
        for i in range(numRec):
            slotMem.append(addNeuron(neurons, "E", 0.1, -4.5))
        mem.append(slotMem)

    for s in range(numSlots):
        addSyn(synapses, odorOn, nextEmpty[s], 3.0)
        addSyn(synapses, occI[s], nextEmpty[s], -4.0)
        if s > 0:
            addSyn(synapses, occ[s - 1], nextEmpty[s], 3.0)
        addIn(inputs, 72, nextEmpty[s], -8.0)
        addIn(inputs, 73, nextEmpty[s], -8.0)

        addSyn(synapses, sel[s], sel[s], 3.0)
        addSyn(synapses, nextEmpty[s], sel[s], 3.5)
        addSyn(synapses, clearBufI, sel[s], -4.0)

        addIn(inputs, 72, writeApp[s], 4.0)
        addSyn(synapses, sel[s], writeApp[s], 4.0)
        addIn(inputs, 73, writeAv[s], 4.0)
        addSyn(synapses, sel[s], writeAv[s], 4.0)
        addIn(inputs, 72, writeAppI[s], 4.0)
        addSyn(synapses, sel[s], writeAppI[s], 4.0)
        addIn(inputs, 73, writeAvI[s], 4.0)
        addSyn(synapses, sel[s], writeAvI[s], 4.0)

        addSyn(synapses, occ[s], occ[s], 2.0)
        addSyn(synapses, writeApp[s], occ[s], 6.0)
        addSyn(synapses, writeAv[s], occ[s], 6.0)
        addSyn(synapses, occ[s], occI[s], 3.0)

        addSyn(synapses, app[s], app[s], 2.0)
        addSyn(synapses, writeApp[s], app[s], 6.0)
        addSyn(synapses, writeAvI[s], app[s], -6.0)
        addSyn(synapses, app[s], appI[s], 3.0)

        addSyn(synapses, av[s], av[s], 2.0)
        addSyn(synapses, writeAv[s], av[s], 6.0)
        addSyn(synapses, writeAppI[s], av[s], -6.0)
        addSyn(synapses, av[s], avI[s], 3.0)

        for i in range(numRec):
            m = mem[s][i]
            addSyn(synapses, m, m, 7.0)
            addSyn(synapses, buf[i], m, 4.0)
            addSyn(synapses, writeApp[s], m, 4.0)
            addSyn(synapses, writeAv[s], m, 4.0)

    nearApp = []
    nearAv = []
    farApp = []
    farAv = []

    for side in range(numSides):
        portBase = side * numRec

        xI = []
        for i in range(numRec):
            n = addNeuron(neurons, "I", 0.1, -1.5)
            xI.append(n)
            addIn(inputs, portBase + i, n, 4.0)

        d2App = []
        d2Av = []
        d2AppI = []
        d2AvI = []
        d4App = []
        d4Av = []
        d6 = []

        for s in range(numSlots):
            andNodes = []
            for i in range(numRec):
                n = addNeuron(neurons, "E", 0.1, -5.5)
                andNodes.append(n)
                addIn(inputs, portBase + i, n, 4.0)
                addSyn(synapses, mem[s][i], n, 4.0)

            nD2App = addNeuron(neurons, "E", 0.1, -6.8)
            nD2Av = addNeuron(neurons, "E", 0.1, -6.8)
            nD2AppI = addNeuron(neurons, "I", 0.1, -6.8)
            nD2AvI = addNeuron(neurons, "I", 0.1, -6.8)
            nD4App = addNeuron(neurons, "E", 0.1, -2.8)
            nD4Av = addNeuron(neurons, "E", 0.1, -2.8)
            nD6 = addNeuron(neurons, "E", 0.1, -3.0)

            d2App.append(nD2App)
            d2Av.append(nD2Av)
            d2AppI.append(nD2AppI)
            d2AvI.append(nD2AvI)
            d4App.append(nD4App)
            d4Av.append(nD4Av)
            d6.append(nD6)

            for i in range(numRec):
                aNode = andNodes[i]
                xiNode = xI[i]
                addSyn(synapses, aNode, nD2App, 4.0)
                addSyn(synapses, xiNode, nD2App, -2.0)
                addSyn(synapses, aNode, nD2Av, 4.0)
                addSyn(synapses, xiNode, nD2Av, -2.0)
                addSyn(synapses, aNode, nD2AppI, 4.0)
                addSyn(synapses, xiNode, nD2AppI, -2.0)
                addSyn(synapses, aNode, nD2AvI, 4.0)
                addSyn(synapses, xiNode, nD2AvI, -2.0)
                addSyn(synapses, aNode, nD4App, 4.0)
                addSyn(synapses, xiNode, nD4App, -2.0)
                addSyn(synapses, aNode, nD4Av, 4.0)
                addSyn(synapses, xiNode, nD4Av, -2.0)
                addSyn(synapses, aNode, nD6, 4.0)
                addSyn(synapses, xiNode, nD6, -2.0)

            addSyn(synapses, avI[s], nD2App, -8.0)
            addSyn(synapses, appI[s], nD2Av, -8.0)
            addSyn(synapses, avI[s], nD2AppI, -8.0)
            addSyn(synapses, appI[s], nD2AvI, -8.0)
            addSyn(synapses, avI[s], nD4App, -12.0)
            addSyn(synapses, appI[s], nD4Av, -12.0)
            addSyn(synapses, occ[s], nD6, 4.0)

            if side == 0:
                addSyn(synapses, nD2App, sel[s], 3.5)
                addSyn(synapses, nD2Av, sel[s], 3.5)

        nNearApp = addNeuron(neurons, "E", 0.1, -1.5)
        nNearAv = addNeuron(neurons, "E", 0.1, -1.5)
        nGe2D6I = addNeuron(neurons, "I", 0.1, -6.0)
        nFarApp = addNeuron(neurons, "E", 0.1, -4.5)
        nFarAv = addNeuron(neurons, "E", 0.1, -4.5)

        nearApp.append(nNearApp)
        nearAv.append(nNearAv)
        farApp.append(nFarApp)
        farAv.append(nFarAv)

        addIn(inputs, 74, nFarApp, 3.0)
        addIn(inputs, 74, nFarAv, 3.0)
        addSyn(synapses, nGe2D6I, nFarApp, -12.0)
        addSyn(synapses, nGe2D6I, nFarAv, -12.0)

        for s in range(numSlots):
            addSyn(synapses, d2App[s], nNearApp, 3.0)
            addSyn(synapses, d2AvI[s], nNearApp, -12.0)
            addSyn(synapses, d2Av[s], nNearAv, 3.0)
            addSyn(synapses, d2AppI[s], nNearAv, -12.0)
            addSyn(synapses, d6[s], nGe2D6I, 4.0)
            addSyn(synapses, d4App[s], nFarApp, 3.0)
            addSyn(synapses, d4Av[s], nFarAv, 3.0)
            addSyn(synapses, d2AppI[s], nFarApp, -8.0)
            addSyn(synapses, d2AvI[s], nFarApp, -8.0)
            addSyn(synapses, d2AppI[s], nFarAv, -8.0)
            addSyn(synapses, d2AvI[s], nFarAv, -8.0)

    outL = addNeuron(neurons, "E", 0.1, -4.5)
    outR = addNeuron(neurons, "E", 0.1, -4.5)

    addSyn(synapses, nearApp[0], outL, 3.0)
    addSyn(synapses, farApp[0], outL, 3.0)
    addSyn(synapses, nearAv[1], outL, 3.0)
    addSyn(synapses, farAv[1], outL, 3.0)

    addSyn(synapses, nearApp[1], outR, 3.0)
    addSyn(synapses, farApp[1], outR, 3.0)
    addSyn(synapses, nearAv[0], outR, 3.0)
    addSyn(synapses, farAv[0], outR, 3.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }