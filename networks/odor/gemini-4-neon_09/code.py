def addNeuron(neurons, kind, tau, bias):
    idx = len(neurons)
    neurons.append({"type": kind, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    nRec = 36
    nSlots = 4
    nLevels = 6
    tau = 0.1

    xL = []
    xR = []
    for i in range(nRec):
        nl = addNeuron(neurons, "E", tau, -1.2)
        inputs.append([i, nl, 4.0])
        xL.append(nl)
        nr = addNeuron(neurons, "E", tau, -1.2)
        inputs.append([36 + i, nr, 4.0])
        xR.append(nr)

    odorOnI = addNeuron(neurons, "I", tau, -0.4)
    for i in range(nRec):
        inputs.append([i, odorOnI, 1.0])

    outOffE = addNeuron(neurons, "E", tau, 1.0)
    outOffI = addNeuron(neurons, "I", tau, 1.0)
    inputs.append([72, outOffE, -4.0])
    inputs.append([73, outOffE, -4.0])
    inputs.append([72, outOffI, -4.0])
    inputs.append([73, outOffI, -4.0])

    buf = []
    for i in range(nRec):
        nb = addNeuron(neurons, "E", tau, -2.0)
        buf.append(nb)
        synapses.append([nb, nb, 4.0])
        synapses.append([xL[i], nb, 12.0])
        synapses.append([odorOnI, nb, -6.0])

    mem = []
    occ = []
    occI = []
    vPos = []
    vNeg = []
    vPosI = []
    vNegI = []
    vPosNotI = []
    vNegNotI = []
    write = []
    wPos = []
    wNeg = []
    wPosI = []
    wNegI = []
    match = []
    matchI = []
    newSlot = []
    track = []
    sel = []

    for m in range(nSlots):
        row = []
        for i in range(nRec):
            row.append(addNeuron(neurons, "E", tau, -7.8))
        mem.append(row)
        occ.append(addNeuron(neurons, "E", tau, -2.0))
        occI.append(addNeuron(neurons, "I", tau, -1.5))
        vPos.append(addNeuron(neurons, "E", tau, -2.0))
        vNeg.append(addNeuron(neurons, "E", tau, -2.0))
        vPosI.append(addNeuron(neurons, "I", tau, -1.5))
        vNegI.append(addNeuron(neurons, "I", tau, -1.5))
        vPosNotI.append(addNeuron(neurons, "I", tau, 2.0))
        vNegNotI.append(addNeuron(neurons, "I", tau, 2.0))
        write.append(addNeuron(neurons, "E", tau, -6.0))
        wPos.append(addNeuron(neurons, "E", tau, -6.0))
        wNeg.append(addNeuron(neurons, "E", tau, -6.0))
        wPosI.append(addNeuron(neurons, "I", tau, -6.0))
        wNegI.append(addNeuron(neurons, "I", tau, -6.0))
        match.append(addNeuron(neurons, "E", tau, -7.4))
        matchI.append(addNeuron(neurons, "I", tau, -7.4))
        if m == 0:
            newSlot.append(addNeuron(neurons, "E", tau, 3.0))
        else:
            newSlot.append(addNeuron(neurons, "E", tau, -3.0))
        track.append(addNeuron(neurons, "E", tau, -7.5))
        sel.append(addNeuron(neurons, "E", tau, -2.0))

    for m in range(nSlots):
        for i in range(nRec):
            nm = mem[m][i]
            synapses.append([nm, nm, 11.5])
            synapses.append([buf[i], nm, 5.5])
            synapses.append([write[m], nm, 6.5])

            nband = addNeuron(neurons, "E", tau, -5.5)
            synapses.append([buf[i], nband, 4.0])
            synapses.append([nm, nband, 4.0])
            synapses.append([nband, match[m], 1.6])
            synapses.append([nband, matchI[m], 1.6])

        synapses.append([occ[m], occ[m], 4.0])
        synapses.append([write[m], occ[m], 6.0])
        synapses.append([occ[m], occI[m], 4.0])

        synapses.append([vPos[m], vPos[m], 4.0])
        synapses.append([wPos[m], vPos[m], 10.0])
        synapses.append([wNegI[m], vPos[m], -10.0])

        synapses.append([vNeg[m], vNeg[m], 4.0])
        synapses.append([wNeg[m], vNeg[m], 10.0])
        synapses.append([wPosI[m], vNeg[m], -10.0])

        synapses.append([vPos[m], vPosI[m], 4.0])
        synapses.append([vPosI[m], vPosNotI[m], -4.0])
        synapses.append([vNeg[m], vNegI[m], 4.0])
        synapses.append([vNegI[m], vNegNotI[m], -4.0])

        if m > 0:
            synapses.append([occ[m - 1], newSlot[m], 6.0])
        synapses.append([occI[m], newSlot[m], -6.0])
        for k in range(nSlots):
            synapses.append([matchI[k], newSlot[m], -6.0])

        synapses.append([match[m], track[m], 3.5])
        synapses.append([newSlot[m], track[m], 3.5])
        synapses.append([outOffE, track[m], 6.0])

        synapses.append([sel[m], sel[m], 4.0])
        synapses.append([track[m], sel[m], 12.0])
        synapses.append([outOffI, sel[m], -6.0])

        synapses.append([sel[m], write[m], 4.0])
        inputs.append([72, write[m], 4.0])
        inputs.append([73, write[m], 4.0])

        synapses.append([sel[m], wPos[m], 4.0])
        inputs.append([72, wPos[m], 4.0])
        synapses.append([sel[m], wNeg[m], 4.0])
        inputs.append([73, wNeg[m], 4.0])
        synapses.append([sel[m], wPosI[m], 4.0])
        inputs.append([72, wPosI[m], 4.0])
        synapses.append([sel[m], wNegI[m], 4.0])
        inputs.append([73, wNegI[m], 4.0])

    xSides = [xL, xR]
    uPosE = []
    uPosI = []
    uNegE = []
    uNegI = []
    reject = []

    for s in range(2):
        xS = xSides[s]
        tPos = []
        tNeg = []
        for m in range(nSlots):
            andRow = []
            for i in range(nRec):
                na = addNeuron(neurons, "E", tau, -5.5)
                synapses.append([xS[i], na, 4.0])
                synapses.append([mem[m][i], na, 4.0])
                andRow.append(na)

            tpRow = []
            tnRow = []
            for lv in range(1, nLevels + 1):
                bLv = round(-(1.3 * lv - 0.78), 4)
                ntp = addNeuron(neurons, "E", tau, bLv)
                ntn = addNeuron(neurons, "E", tau, bLv)
                for i in range(nRec):
                    synapses.append([andRow[i], ntp, 1.3])
                    synapses.append([andRow[i], ntn, 1.3])
                synapses.append([vPosNotI[m], ntp, -10.0])
                synapses.append([vNegNotI[m], ntn, -10.0])
                tpRow.append(ntp)
                tnRow.append(ntn)
            tPos.append(tpRow)
            tNeg.append(tnRow)

        upE = []
        upI = []
        unE = []
        unI = []
        uAnyI = []
        for lIdx in range(nLevels):
            npe = addNeuron(neurons, "E", tau, -0.5)
            npi = addNeuron(neurons, "I", tau, -0.5)
            nne = addNeuron(neurons, "E", tau, -0.5)
            nni = addNeuron(neurons, "I", tau, -0.5)
            nai = addNeuron(neurons, "I", tau, -0.5)
            for m in range(nSlots):
                synapses.append([tPos[m][lIdx], npe, 6.0])
                synapses.append([tPos[m][lIdx], npi, 6.0])
                synapses.append([tNeg[m][lIdx], nne, 6.0])
                synapses.append([tNeg[m][lIdx], nni, 6.0])
                synapses.append([tPos[m][lIdx], nai, 6.0])
                synapses.append([tNeg[m][lIdx], nai, 6.0])
            upE.append(npe)
            upI.append(npi)
            unE.append(nne)
            unI.append(nni)
            uAnyI.append(nai)
        uPosE.append(upE)
        uPosI.append(upI)
        uNegE.append(unE)
        uNegI.append(unI)

        nRej = addNeuron(neurons, "I", tau, 4.5)
        for i in range(nRec):
            synapses.append([xS[i], nRej, 1.5])
        for lIdx in range(nLevels):
            synapses.append([uAnyI[lIdx], nRej, -3.0])
        inputs.append([74, nRej, -12.0])
        reject.append(nRej)

    outL = addNeuron(neurons, "E", tau, -0.45)
    outR = addNeuron(neurons, "E", tau, -0.45)
    for lIdx in range(nLevels):
        synapses.append([uPosE[0][lIdx], outL, 0.9])
        synapses.append([uNegI[0][lIdx], outL, -0.9])
        synapses.append([uNegE[1][lIdx], outL, 0.9])
        synapses.append([uPosI[1][lIdx], outL, -0.9])

        synapses.append([uPosE[1][lIdx], outR, 0.9])
        synapses.append([uNegI[1][lIdx], outR, -0.9])
        synapses.append([uNegE[0][lIdx], outR, 0.9])
        synapses.append([uPosI[0][lIdx], outR, -0.9])

    synapses.append([reject[0], outL, -12.0])
    synapses.append([reject[1], outL, -12.0])
    synapses.append([reject[0], outR, -12.0])
    synapses.append([reject[1], outR, -12.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }
