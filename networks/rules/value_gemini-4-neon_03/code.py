def add_neuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def add_syn(synapses, src, dst, weight):
    synapses.append([src, dst, weight])


def add_in(inputs, port, dst, weight):
    inputs.append([port, dst, weight])


def build():
    neurons = []
    synapses = []
    inputs = []

    xL = []
    xR = []
    xLI = []
    xRI = []
    for i in range(36):
        xl = add_neuron(neurons, "E", 0.1, -1.0)
        xr = add_neuron(neurons, "E", 0.1, -1.0)
        xli = add_neuron(neurons, "I", 0.1, -1.5)
        xri = add_neuron(neurons, "I", 0.1, -1.5)
        add_in(inputs, i, xl, 4.0)
        add_in(inputs, 36 + i, xr, 4.0)
        add_syn(synapses, xl, xli, 4.0)
        add_syn(synapses, xr, xri, 4.0)
        xL.append(xl)
        xR.append(xr)
        xLI.append(xli)
        xRI.append(xri)

    ctx = add_neuron(neurons, "E", 0.1, -0.5)
    add_in(inputs, 74, ctx, 2.0)

    odorE = add_neuron(neurons, "E", 0.1, -1.0)
    odorI = add_neuron(neurons, "I", 0.1, -1.0)
    for i in range(36):
        add_in(inputs, i, odorE, 4.0)
        add_in(inputs, i, odorI, 4.0)

    buf = []
    for i in range(36):
        b = add_neuron(neurons, "E", 0.1, -1.0)
        add_syn(synapses, b, b, 3.0)
        add_syn(synapses, xL[i], b, 10.0)
        add_syn(synapses, odorI, b, -5.0)
        buf.append(b)

    mem = []
    used = []
    usedI = []
    vp = []
    vm = []
    wAppE = []
    wAppI = []
    wAvE = []
    wAvI = []
    target = []
    matchE = []
    matchI = []
    firstEmpty = []
    andL = []
    andR = []

    for m in range(4):
        used.append(add_neuron(neurons, "E", 0.1, -1.0))
        usedI.append(add_neuron(neurons, "I", 0.1, -1.5))
        vp.append(add_neuron(neurons, "E", 0.1, -1.0))
        vm.append(add_neuron(neurons, "E", 0.1, -1.0))
        wAppE.append(add_neuron(neurons, "E", 0.1, -5.5))
        wAppI.append(add_neuron(neurons, "I", 0.1, -5.5))
        wAvE.append(add_neuron(neurons, "E", 0.1, -5.5))
        wAvI.append(add_neuron(neurons, "I", 0.1, -5.5))
        target.append(add_neuron(neurons, "E", 0.1, -1.0))
        matchE.append(add_neuron(neurons, "E", 0.1, -4.5))
        matchI.append(add_neuron(neurons, "I", 0.1, -4.5))
        firstEmpty.append(add_neuron(neurons, "E", 0.1, -(2.0 * m + 0.5)))

        mRow = []
        aLRow = []
        aRRow = []
        for i in range(36):
            mc = add_neuron(neurons, "E", 0.1, -6.0)
            al = add_neuron(neurons, "E", 0.1, -5.5)
            ar = add_neuron(neurons, "E", 0.1, -5.5)
            mRow.append(mc)
            aLRow.append(al)
            aRRow.append(ar)
        mem.append(mRow)
        andL.append(aLRow)
        andR.append(aRRow)

    for m in range(4):
        add_syn(synapses, used[m], used[m], 3.0)
        add_syn(synapses, wAppE[m], used[m], 6.0)
        add_syn(synapses, wAvE[m], used[m], 6.0)
        add_syn(synapses, used[m], usedI[m], 4.0)

        add_syn(synapses, vp[m], vp[m], 3.0)
        add_syn(synapses, wAppE[m], vp[m], 6.0)
        add_syn(synapses, wAvI[m], vp[m], -6.0)

        add_syn(synapses, vm[m], vm[m], 3.0)
        add_syn(synapses, wAvE[m], vm[m], 6.0)
        add_syn(synapses, wAppI[m], vm[m], -6.0)

        add_in(inputs, 72, wAppE[m], 4.0)
        add_syn(synapses, target[m], wAppE[m], 4.0)
        add_in(inputs, 72, wAppI[m], 4.0)
        add_syn(synapses, target[m], wAppI[m], 4.0)

        add_in(inputs, 73, wAvE[m], 4.0)
        add_syn(synapses, target[m], wAvE[m], 4.0)
        add_in(inputs, 73, wAvI[m], 4.0)
        add_syn(synapses, target[m], wAvI[m], 4.0)

        for i in range(36):
            mc = mem[m][i]
            add_syn(synapses, mc, mc, 11.0)
            add_syn(synapses, buf[i], mc, 5.0)
            add_syn(synapses, wAppE[m], mc, 5.0)
            add_syn(synapses, wAvE[m], mc, 5.0)

            al = andL[m][i]
            add_syn(synapses, xL[i], al, 4.0)
            add_syn(synapses, mc, al, 4.0)
            add_syn(synapses, al, matchE[m], 1.0)
            add_syn(synapses, al, matchI[m], 1.0)

            ar = andR[m][i]
            add_syn(synapses, xR[i], ar, 4.0)
            add_syn(synapses, mc, ar, 4.0)

        add_syn(synapses, odorE, firstEmpty[m], 2.0)
        for j in range(m):
            add_syn(synapses, used[j], firstEmpty[m], 2.0)
        add_syn(synapses, usedI[m], firstEmpty[m], -6.0)
        for j in range(4):
            add_syn(synapses, matchI[j], firstEmpty[m], -6.0)

        add_syn(synapses, target[m], target[m], 3.0)
        add_syn(synapses, matchE[m], target[m], 10.0)
        add_syn(synapses, firstEmpty[m], target[m], 10.0)
        add_syn(synapses, odorI, target[m], -5.0)

    thetas = [2, 4, 6, 8]
    sideApp = []
    sideAv = []

    for s in range(2):
        if s == 0:
            andSide = andL
            xSideI = xLI
        else:
            andSide = andR
            xSideI = xRI

        haGrid = []
        hrGrid = []
        for m in range(4):
            haRow = []
            hrRow = []
            for ti in range(4):
                th = thetas[ti]
                d = add_neuron(neurons, "E", 0.1, 2.0 * th - 10.5)
                for i in range(36):
                    add_syn(synapses, andSide[m][i], d, 4.0)
                    add_syn(synapses, xSideI[i], d, -2.0)
                ha = add_neuron(neurons, "E", 0.1, -5.5)
                hr = add_neuron(neurons, "E", 0.1, -5.5)
                add_syn(synapses, d, ha, 4.0)
                add_syn(synapses, vp[m], ha, 4.0)
                add_syn(synapses, d, hr, 4.0)
                add_syn(synapses, vm[m], hr, 4.0)
                haRow.append(ha)
                hrRow.append(hr)
            haGrid.append(haRow)
            hrGrid.append(hrRow)

        any2I = add_neuron(neurons, "I", 0.1, -1.5)
        two2I = add_neuron(neurons, "I", 0.1, -5.5)
        two4I = add_neuron(neurons, "I", 0.1, -5.5)
        app6I = add_neuron(neurons, "I", 0.1, -1.5)
        av6I = add_neuron(neurons, "I", 0.1, -1.5)
        app8I = add_neuron(neurons, "I", 0.1, -1.5)
        av8I = add_neuron(neurons, "I", 0.1, -1.5)

        app2E = add_neuron(neurons, "E", 0.1, -1.5)
        av2E = add_neuron(neurons, "E", 0.1, -1.5)
        app4E = add_neuron(neurons, "E", 0.1, -1.5)
        av4E = add_neuron(neurons, "E", 0.1, -1.5)
        app6E = add_neuron(neurons, "E", 0.1, -5.5)
        av6E = add_neuron(neurons, "E", 0.1, -5.5)
        app8E = add_neuron(neurons, "E", 0.1, -5.5)
        av8E = add_neuron(neurons, "E", 0.1, -5.5)

        for m in range(4):
            add_syn(synapses, haGrid[m][0], any2I, 4.0)
            add_syn(synapses, hrGrid[m][0], any2I, 4.0)
            add_syn(synapses, haGrid[m][0], two2I, 4.0)
            add_syn(synapses, hrGrid[m][0], two2I, 4.0)
            add_syn(synapses, haGrid[m][1], two4I, 4.0)
            add_syn(synapses, hrGrid[m][1], two4I, 4.0)

            add_syn(synapses, haGrid[m][2], app6I, 4.0)
            add_syn(synapses, hrGrid[m][2], av6I, 4.0)
            add_syn(synapses, haGrid[m][3], app8I, 4.0)
            add_syn(synapses, hrGrid[m][3], av8I, 4.0)

            add_syn(synapses, haGrid[m][0], app2E, 4.0)
            add_syn(synapses, hrGrid[m][0], av2E, 4.0)
            add_syn(synapses, haGrid[m][1], app4E, 4.0)
            add_syn(synapses, hrGrid[m][1], av4E, 4.0)
            add_syn(synapses, haGrid[m][2], app6E, 4.0)
            add_syn(synapses, hrGrid[m][2], av6E, 4.0)
            add_syn(synapses, haGrid[m][3], app8E, 4.0)
            add_syn(synapses, hrGrid[m][3], av8E, 4.0)

        appClose = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, app2E, appClose, 4.0)
        add_syn(synapses, two2I, appClose, -10.0)

        avClose = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, av2E, avClose, 4.0)
        add_syn(synapses, two2I, avClose, -10.0)

        appB1 = add_neuron(neurons, "E", 0.1, -7.0)
        add_syn(synapses, ctx, appB1, 3.0)
        add_syn(synapses, app4E, appB1, 3.0)
        add_syn(synapses, app6E, appB1, 3.0)
        add_syn(synapses, any2I, appB1, -8.0)
        add_syn(synapses, two4I, appB1, -8.0)
        add_syn(synapses, av6I, appB1, -8.0)

        avB1 = add_neuron(neurons, "E", 0.1, -7.0)
        add_syn(synapses, ctx, avB1, 3.0)
        add_syn(synapses, av4E, avB1, 3.0)
        add_syn(synapses, av6E, avB1, 3.0)
        add_syn(synapses, any2I, avB1, -8.0)
        add_syn(synapses, two4I, avB1, -8.0)
        add_syn(synapses, app6I, avB1, -8.0)

        appB2 = add_neuron(neurons, "E", 0.1, -7.0)
        add_syn(synapses, ctx, appB2, 3.0)
        add_syn(synapses, app4E, appB2, 3.0)
        add_syn(synapses, app8E, appB2, 3.0)
        add_syn(synapses, any2I, appB2, -8.0)
        add_syn(synapses, two4I, appB2, -8.0)
        add_syn(synapses, av8I, appB2, -8.0)

        avB2 = add_neuron(neurons, "E", 0.1, -7.0)
        add_syn(synapses, ctx, avB2, 3.0)
        add_syn(synapses, av4E, avB2, 3.0)
        add_syn(synapses, av8E, avB2, 3.0)
        add_syn(synapses, any2I, avB2, -8.0)
        add_syn(synapses, two4I, avB2, -8.0)
        add_syn(synapses, app8I, avB2, -8.0)

        sApp = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, appClose, sApp, 4.0)
        add_syn(synapses, appB1, sApp, 4.0)
        add_syn(synapses, appB2, sApp, 4.0)

        sAv = add_neuron(neurons, "E", 0.1, -1.5)
        add_syn(synapses, avClose, sAv, 4.0)
        add_syn(synapses, avB1, sAv, 4.0)
        add_syn(synapses, avB2, sAv, 4.0)

        sideApp.append(sApp)
        sideAv.append(sAv)

    outL = add_neuron(neurons, "E", 0.1, -5.5)
    add_syn(synapses, sideApp[0], outL, 4.0)
    add_syn(synapses, sideAv[1], outL, 4.0)

    outR = add_neuron(neurons, "E", 0.1, -5.5)
    add_syn(synapses, sideApp[1], outR, 4.0)
    add_syn(synapses, sideAv[0], outR, 4.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }