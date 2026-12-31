def addN(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def addS(synapses, src, dst, w):
    synapses.append([src, dst, w])


def addI(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []
    nRec = 36
    nSlot = 4
    nDist = 5
    tau = 0.1

    constI0 = addN(neurons, "I", tau, 5.0)
    constI1 = addN(neurons, "I", tau, 5.0)

    leftE = []
    leftI = []
    rightE = []
    rightI = []
    for i in range(nRec):
        le = addN(neurons, "E", tau, -4.0)
        li = addN(neurons, "I", tau, -4.0)
        re = addN(neurons, "E", tau, -4.0)
        ri = addN(neurons, "I", tau, -4.0)
        leftE.append(le)
        leftI.append(li)
        rightE.append(re)
        rightI.append(ri)
        addI(inputs, i, le, 12.0)
        addI(inputs, i, li, 12.0)
        addI(inputs, 36 + i, re, 12.0)
        addI(inputs, 36 + i, ri, 12.0)

    odorOnI = addN(neurons, "I", tau, -4.0)
    for i in range(nRec):
        addI(inputs, i, odorOnI, 12.0)

    buf = []
    for i in range(nRec):
        b = addN(neurons, "E", tau, -2.0)
        buf.append(b)
        addS(synapses, b, b, 4.0)
        addS(synapses, leftE[i], b, 12.0)
        addS(synapses, odorOnI, b, -6.0)

    mem = []
    app = []
    av = []
    for m in range(nSlot):
        row = []
        for i in range(nRec):
            cell = addN(neurons, "E", tau, -6.5)
            row.append(cell)
            addS(synapses, cell, cell, 12.0)
            addS(synapses, buf[i], cell, 5.0)
        mem.append(row)
        ap = addN(neurons, "E", tau, -5.0)
        avN = addN(neurons, "E", tau, -5.0)
        app.append(ap)
        av.append(avN)
        addS(synapses, ap, ap, 10.0)
        addS(synapses, avN, avN, 10.0)

    andBuf = []
    matchSlotE = []
    matchSlotI = []
    usedE = []
    usedI = []
    for m in range(nSlot):
        row = []
        msE = addN(neurons, "E", tau, -7.0)
        msI = addN(neurons, "I", tau, -7.0)
        matchSlotE.append(msE)
        matchSlotI.append(msI)
        addS(synapses, constI0, msE, -8.0)
        addS(synapses, constI0, msI, -8.0)
        uI = addN(neurons, "I", tau, -3.0)
        usedI.append(uI)
        if m < nSlot - 1:
            uE = addN(neurons, "E", tau, -3.0)
            usedE.append(uE)
        for i in range(nRec):
            ab = addN(neurons, "E", tau, -5.0)
            row.append(ab)
            addS(synapses, buf[i], ab, 4.0)
            addS(synapses, mem[m][i], ab, 4.0)
            addS(synapses, ab, msE, 3.0)
            addS(synapses, ab, msI, 3.0)
            addS(synapses, mem[m][i], uI, 1.0)
            if m < nSlot - 1:
                addS(synapses, mem[m][i], usedE[m], 1.0)
        andBuf.append(row)

    allocBias = [2.0, -2.0, -6.0, -7.0]
    allocPrevW = [0.0, 4.0, 4.0, 3.0]
    allocE = []
    for m in range(nSlot):
        ae = addN(neurons, "E", tau, allocBias[m])
        allocE.append(ae)
        for k in range(nSlot):
            addS(synapses, matchSlotI[k], ae, -5.0)
        addS(synapses, usedI[m], ae, -5.0)
        for p in range(m):
            addS(synapses, usedE[p], ae, allocPrevW[m])

    outcomeOnE = addN(neurons, "E", tau, -4.0)
    outcomeOnI = addN(neurons, "I", tau, -4.0)
    addI(inputs, 72, outcomeOnE, 12.0)
    addI(inputs, 73, outcomeOnE, 12.0)
    addI(inputs, 72, outcomeOnI, 12.0)
    addI(inputs, 73, outcomeOnI, 12.0)

    track = []
    lockedTarget = []
    writeSlot = []
    writeApp = []
    writeAppI = []
    writeAv = []
    writeAvI = []
    for m in range(nSlot):
        tr = addN(neurons, "E", tau, -2.0)
        lt = addN(neurons, "E", tau, -5.0)
        ws = addN(neurons, "E", tau, -8.0)
        wap = addN(neurons, "E", tau, -8.0)
        wapi = addN(neurons, "I", tau, -8.0)
        wav = addN(neurons, "E", tau, -8.0)
        wavi = addN(neurons, "I", tau, -8.0)
        track.append(tr)
        lockedTarget.append(lt)
        writeSlot.append(ws)
        writeApp.append(wap)
        writeAppI.append(wapi)
        writeAv.append(wav)
        writeAvI.append(wavi)

        addS(synapses, matchSlotE[m], tr, 8.0)
        addS(synapses, allocE[m], tr, 8.0)
        addS(synapses, outcomeOnI, tr, -12.0)

        addS(synapses, lt, lt, 3.5)
        addS(synapses, tr, lt, 10.0)
        addS(synapses, outcomeOnE, lt, 3.5)

        addI(inputs, 72, ws, 6.0)
        addI(inputs, 73, ws, 6.0)
        addS(synapses, lt, ws, 6.0)

        addI(inputs, 72, wap, 6.0)
        addS(synapses, lt, wap, 6.0)
        addI(inputs, 72, wapi, 6.0)
        addS(synapses, lt, wapi, 6.0)

        addI(inputs, 73, wav, 6.0)
        addS(synapses, lt, wav, 6.0)
        addI(inputs, 73, wavi, 6.0)
        addS(synapses, lt, wavi, 6.0)

        for i in range(nRec):
            addS(synapses, ws, mem[m][i], 5.0)
        addS(synapses, wap, app[m], 12.0)
        addS(synapses, wavi, app[m], -12.0)
        addS(synapses, wav, av[m], 12.0)
        addS(synapses, wapi, av[m], -12.0)

    outL = addN(neurons, "E", tau, -0.5)
    outR = addN(neurons, "E", tau, -0.5)

    for side in range(2):
        recE = leftE if side == 0 else rightE
        recI = leftI if side == 0 else rightI

        andSide = []
        for m in range(nSlot):
            row = []
            for i in range(nRec):
                an = addN(neurons, "E", tau, -5.0)
                row.append(an)
                addS(synapses, recE[i], an, 4.0)
                addS(synapses, mem[m][i], an, 4.0)
            andSide.append(row)

        anyAppE = []
        anyAppI = []
        anyAvE = []
        anyAvI = []
        for d in range(nDist):
            aae = addN(neurons, "E", tau, -1.5)
            aai = addN(neurons, "I", tau, -1.5)
            ave = addN(neurons, "E", tau, -1.5)
            avi = addN(neurons, "I", tau, -1.5)
            anyAppE.append(aae)
            anyAppI.append(aai)
            anyAvE.append(ave)
            anyAvI.append(avi)

        for m in range(nSlot):
            for d in range(nDist):
                mbias = 2.5 * d - 5.75
                mApp = addN(neurons, "E", tau, mbias)
                mAv = addN(neurons, "E", tau, mbias)
                addS(synapses, app[m], mApp, 12.0)
                addS(synapses, av[m], mAv, 12.0)
                addS(synapses, constI0, mApp, -10.0)
                addS(synapses, constI1, mApp, -10.0)
                addS(synapses, constI0, mAv, -10.0)
                addS(synapses, constI1, mAv, -10.0)
                for i in range(nRec):
                    addS(synapses, andSide[m][i], mApp, 5.0)
                    addS(synapses, recI[i], mApp, -2.5)
                    addS(synapses, andSide[m][i], mAv, 5.0)
                    addS(synapses, recI[i], mAv, -2.5)
                addS(synapses, mApp, anyAppE[d], 6.0)
                addS(synapses, mApp, anyAppI[d], 6.0)
                addS(synapses, mAv, anyAvE[d], 6.0)
                addS(synapses, mAv, anyAvI[d], 6.0)

        for d in range(nDist):
            wbias = -1.5 if d <= 2 else -7.5
            aw = addN(neurons, "E", tau, wbias)
            vw = addN(neurons, "E", tau, wbias)
            addS(synapses, anyAppE[d], aw, 6.0)
            addS(synapses, anyAvI[d], aw, -7.5)
            addS(synapses, anyAvE[d], vw, 6.0)
            addS(synapses, anyAppI[d], vw, -7.5)
            if d >= 3:
                addI(inputs, 74, aw, 6.0)
                addI(inputs, 74, vw, 6.0)
            if side == 0:
                addS(synapses, aw, outL, 3.0)
                addS(synapses, vw, outR, 3.0)
            else:
                addS(synapses, aw, outR, 3.0)
                addS(synapses, vw, outL, 3.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }
