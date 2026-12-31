def addN(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    xLE = []
    xLI = []
    xRE = []
    xRI = []
    for i in range(36):
        nLE = addN(neurons, "E", 0.1, -4.0)
        nLI = addN(neurons, "I", 0.1, -4.0)
        nRE = addN(neurons, "E", 0.1, -4.0)
        nRI = addN(neurons, "I", 0.1, -4.0)
        xLE.append(nLE)
        xLI.append(nLI)
        xRE.append(nRE)
        xRI.append(nRI)
        inputs.append([i, nLE, 10.0])
        inputs.append([i, nLI, 10.0])
        inputs.append([36 + i, nRE, 10.0])
        inputs.append([36 + i, nRI, 10.0])

    odorOnE = addN(neurons, "E", 0.1, -0.5)
    presTimerI = addN(neurons, "I", 0.35, 0.0)
    traceResetI = addN(neurons, "I", 0.1, 2.6)
    ctxZeroI = addN(neurons, "I", 0.1, 2.0)

    for i in range(36):
        inputs.append([i, odorOnE, 1.0])
        inputs.append([i, presTimerI, 1.0])
    inputs.append([72, presTimerI, 12.0])
    inputs.append([73, presTimerI, 12.0])
    synapses.append([presTimerI, traceResetI, -12.0])
    inputs.append([74, ctxZeroI, -6.0])

    trace = []
    for i in range(36):
        t = addN(neurons, "E", 0.1, -2.0)
        trace.append(t)
        synapses.append([t, t, 5.0])
        synapses.append([xLE[i], t, 6.0])
        synapses.append([traceResetI, t, -12.0])

    mem = []
    for m in range(4):
        row = []
        for i in range(36):
            row.append(addN(neurons, "E", 0.1, -7.5))
        mem.append(row)

    usedE = []
    usedI = []
    slotLat = []
    matchNow = []
    nextFree = []
    writeAppI = []
    writeAvI = []
    valAppE = []
    valAvE = []
    for m in range(4):
        usedE.append(addN(neurons, "E", 0.1, -5.5))
        usedI.append(addN(neurons, "I", 0.1, -2.0))
        slotLat.append(addN(neurons, "E", 0.1, -2.0))
        matchNow.append(addN(neurons, "E", 0.1, -7.6))
        nextFree.append(addN(neurons, "E", 0.1, -(2.0 * m + 1.2)))
        writeAppI.append(addN(neurons, "I", 0.1, -5.0))
        writeAvI.append(addN(neurons, "I", 0.1, -5.0))
        valAppE.append(addN(neurons, "E", 0.1, -5.5))
        valAvE.append(addN(neurons, "E", 0.1, -5.5))

    anyMatchI = addN(neurons, "I", 0.1, -1.0)
    for m in range(4):
        synapses.append([matchNow[m], anyMatchI, 4.0])

    for m in range(4):
        for i in range(36):
            u = mem[m][i]
            synapses.append([u, u, 10.0])
            synapses.append([trace[i], u, 3.0])
            synapses.append([slotLat[m], u, 3.0])
            inputs.append([72, u, 3.0])
            inputs.append([73, u, 3.0])

        synapses.append([usedE[m], usedE[m], 8.0])
        synapses.append([slotLat[m], usedE[m], 3.5])
        inputs.append([72, usedE[m], 3.5])
        inputs.append([73, usedE[m], 3.5])

        synapses.append([usedE[m], usedI[m], 5.0])

        synapses.append([odorOnE, nextFree[m], 2.5])
        for j in range(m):
            synapses.append([usedE[j], nextFree[m], 2.0])
        synapses.append([usedI[m], nextFree[m], -6.0])
        synapses.append([anyMatchI, nextFree[m], -6.0])
        inputs.append([72, nextFree[m], -12.0])
        inputs.append([73, nextFree[m], -12.0])

        synapses.append([slotLat[m], slotLat[m], 5.0])
        synapses.append([matchNow[m], slotLat[m], 6.0])
        synapses.append([nextFree[m], slotLat[m], 6.0])
        synapses.append([traceResetI, slotLat[m], -12.0])

        inputs.append([72, matchNow[m], -12.0])
        inputs.append([73, matchNow[m], -12.0])

        synapses.append([slotLat[m], writeAppI[m], 4.0])
        inputs.append([72, writeAppI[m], 4.0])

        synapses.append([slotLat[m], writeAvI[m], 4.0])
        inputs.append([73, writeAvI[m], 4.0])

        synapses.append([valAppE[m], valAppE[m], 8.0])
        synapses.append([slotLat[m], valAppE[m], 3.0])
        synapses.append([writeAvI[m], valAppE[m], -12.0])
        inputs.append([72, valAppE[m], 4.0])

        synapses.append([valAvE[m], valAvE[m], 8.0])
        synapses.append([slotLat[m], valAvE[m], 3.0])
        synapses.append([writeAppI[m], valAvE[m], -12.0])
        inputs.append([73, valAvE[m], 4.0])

    xEList = [xLE, xRE]
    xIList = [xLI, xRI]
    hitBiases = [-7.2, -2.8, 1.6, 6.0]
    sideApp = []
    sideAv = []

    for s in range(2):
        xE = xEList[s]
        xI = xIList[s]

        hitAppE = []
        hitAvE = []
        hitAppI = []
        hitAvI = []

        for m in range(4):
            pRow = []
            for i in range(36):
                p = addN(neurons, "E", 0.1, -7.5)
                pRow.append(p)
                synapses.append([mem[m][i], p, 6.0])
                synapses.append([xE[i], p, 6.0])
                if s == 0:
                    synapses.append([p, matchNow[m], 1.6])

            aERow = []
            vERow = []
            aIRow = []
            vIRow = []
            for k in range(4):
                h = addN(neurons, "E", 0.1, hitBiases[k])
                for i in range(36):
                    synapses.append([pRow[i], h, 4.4])
                    synapses.append([xI[i], h, -2.2])

                aE = addN(neurons, "E", 0.1, -7.5)
                vE = addN(neurons, "E", 0.1, -7.5)
                synapses.append([h, aE, 6.0])
                synapses.append([valAppE[m], aE, 6.0])
                synapses.append([h, vE, 6.0])
                synapses.append([valAvE[m], vE, 6.0])
                aERow.append(aE)
                vERow.append(vE)

                if k != 1:
                    aI = addN(neurons, "I", 0.1, -7.5)
                    vI = addN(neurons, "I", 0.1, -7.5)
                    synapses.append([h, aI, 6.0])
                    synapses.append([valAppE[m], aI, 6.0])
                    synapses.append([h, vI, 6.0])
                    synapses.append([valAvE[m], vI, 6.0])
                    aIRow.append(aI)
                    vIRow.append(vI)
                else:
                    aIRow.append(-1)
                    vIRow.append(-1)

            hitAppE.append(aERow)
            hitAvE.append(vERow)
            hitAppI.append(aIRow)
            hitAvI.append(vIRow)

        closeApp = addN(neurons, "E", 0.1, -1.5)
        closeAv = addN(neurons, "E", 0.1, -1.5)
        farApp6 = addN(neurons, "E", 0.1, -7.0)
        farApp8 = addN(neurons, "E", 0.1, -7.0)
        farAv6 = addN(neurons, "E", 0.1, -7.0)
        farAv8 = addN(neurons, "E", 0.1, -7.0)

        synapses.append([ctxZeroI, farApp6, -12.0])
        synapses.append([ctxZeroI, farApp8, -12.0])
        synapses.append([ctxZeroI, farAv6, -12.0])
        synapses.append([ctxZeroI, farAv8, -12.0])

        for m in range(4):
            synapses.append([hitAppE[m][0], closeApp, 3.0])
            synapses.append([hitAvI[m][0], closeApp, -10.0])

            synapses.append([hitAvE[m][0], closeAv, 3.0])
            synapses.append([hitAppI[m][0], closeAv, -10.0])

            synapses.append([hitAppE[m][1], farApp6, 2.8])
            synapses.append([hitAppE[m][2], farApp6, 2.8])
            synapses.append([hitAvI[m][2], farApp6, -12.0])

            synapses.append([hitAppE[m][1], farApp8, 2.8])
            synapses.append([hitAppE[m][3], farApp8, 2.8])
            synapses.append([hitAvI[m][3], farApp8, -12.0])

            synapses.append([hitAvE[m][1], farAv6, 2.8])
            synapses.append([hitAvE[m][2], farAv6, 2.8])
            synapses.append([hitAppI[m][2], farAv6, -12.0])

            synapses.append([hitAvE[m][1], farAv8, 2.8])
            synapses.append([hitAvE[m][3], farAv8, 2.8])
            synapses.append([hitAppI[m][3], farAv8, -12.0])

        sApp = addN(neurons, "E", 0.1, -1.5)
        sAv = addN(neurons, "E", 0.1, -1.5)
        synapses.append([closeApp, sApp, 6.0])
        synapses.append([farApp6, sApp, 6.0])
        synapses.append([farApp8, sApp, 6.0])
        synapses.append([closeAv, sAv, 6.0])
        synapses.append([farAv6, sAv, 6.0])
        synapses.append([farAv8, sAv, 6.0])
        sideApp.append(sApp)
        sideAv.append(sAv)

    outL = addN(neurons, "E", 0.1, -7.5)
    outR = addN(neurons, "E", 0.1, -7.5)
    synapses.append([sideApp[0], outL, 6.0])
    synapses.append([sideAv[1], outL, 6.0])
    synapses.append([sideAv[0], outR, 6.0])
    synapses.append([sideApp[1], outR, 6.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }