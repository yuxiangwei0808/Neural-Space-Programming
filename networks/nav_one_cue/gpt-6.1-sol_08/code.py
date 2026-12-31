def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)
    interneurons = [int(cell) for cell in context['idx_interneurons']]
    selectable = [cell for cell in interneurons if fixed[cell] != 1 and fixed[cell] != -1]
    inhibitoryPool = ([cell for cell in interneurons if fixed[cell] == -1] + selectable)[:16]
    inhibitorySet = set(inhibitoryPool)
    excitatoryPool = [cell for cell in interneurons if fixed[cell] == 1]
    excitatoryPool = excitatoryPool + [cell for cell in selectable if cell not in inhibitorySet]
    cursor = [0, 0]
    parameters = {
        'tau_m': np.full(n, 80.0, dtype=np.float64),
        'e_leak': np.full(n, -65.0, dtype=np.float64),
        'theta': np.full(n, -35.0, dtype=np.float64),
        'beta': np.full(n, 0.2, dtype=np.float64),
        'input_gain': np.zeros(n, dtype=np.float64),
        'bias': np.zeros(n, dtype=np.float64)
    }
    chemSources = []
    chemDestinations = []
    chemWeights = []

    def takeE(count):
        cells = excitatoryPool[cursor[0]:cursor[0] + count]
        cursor[0] = cursor[0] + count
        return cells

    def takeI(count):
        cells = inhibitoryPool[cursor[1]:cursor[1] + count]
        cursor[1] = cursor[1] + count
        for cell in cells:
            signs[cell] = -1
        return cells

    def configure(cells, leak, threshold, slope, membrane, offset=0.0, gain=0.0):
        for cell in cells:
            parameters['e_leak'][cell] = leak
            parameters['theta'][cell] = threshold
            parameters['beta'][cell] = slope
            parameters['tau_m'][cell] = membrane
            parameters['bias'][cell] = offset
            parameters['input_gain'][cell] = gain

    def wire(sources, destinations, weight):
        for source in sources:
            for destination in destinations:
                chemSources.append(int(source))
                chemDestinations.append(int(destination))
                chemWeights.append(float(weight))

    def ring(cells):
        configure(cells, -65.0, -35.0, 0.8, 20.0)
        for position in range(len(cells)):
            wire([cells[position]], [cells[(position + 1) % len(cells)]], 2.0)

    salt = [int(cell) for cell in context['idx_salt']]
    anterior = [int(cell) for cell in context['idx_ant_touch']]
    posterior = [int(cell) for cell in context['idx_post_touch']]
    cue = [int(cell) for cell in context['idx_cue']]
    forward = [int(cell) for cell in context['idx_motor_fwd']]
    backward = [int(cell) for cell in context['idx_motor_bwd']]
    dorsal = [int(cell) for cell in context['idx_motor_dorsal']]
    ventral = [int(cell) for cell in context['idx_motor_ventral']]
    configure(salt, -60.0, -54.0, 0.05, 20.0, 0.0, 60.0)
    configure(anterior + posterior + cue, -60.0, -30.0, 0.8, 20.0, 0.0, 60.0)
    configure(forward, -40.0, -40.0, 0.2, 50.0, 10.9861228867)
    configure(backward, -40.0, -40.0, 0.2, 50.0, -10.9861228867)
    configure(dorsal, -40.0, -40.0, 0.8, 50.0, 10.8)
    configure(ventral, -40.0, -40.0, 0.8, 50.0, -10.8)

    mirrorAE = takeE(2)
    mirrorAI = takeI(2)
    mirrorBE = takeE(2)
    mirrorBI = takeI(2)
    sensoryGroup = mirrorAE + mirrorAI + mirrorBE + mirrorBI
    configure(sensoryGroup, -60.0, -40.0, 0.15, 20.0)
    wire([salt[0]], mirrorAE + mirrorAI, 1.0)
    wire([salt[1]], mirrorBE + mirrorBI, 1.0)
    wire(mirrorBE, dorsal, 0.5)
    wire(mirrorAI, dorsal, 0.5)
    wire(mirrorAE, ventral, 0.5)
    wire(mirrorBI, ventral, 0.5)

    highMemory = takeE(8)
    lowMemory = takeE(16)
    ring(highMemory)
    ring(lowMemory)
    wire([cue[0]], [highMemory[0]], 2.0)
    wire([cue[1]], [lowMemory[0]], 2.0)
    highInhibition = takeI(1)
    lowInhibition = takeI(1)
    configure(highInhibition + lowInhibition, -65.0, -35.0, 0.8, 20.0)
    wire([highMemory[-1]], highInhibition, 2.0)
    wire([lowMemory[-1]], lowInhibition, 2.0)
    wire(highInhibition, dorsal, 0.167)
    wire([highMemory[-1]], ventral, 0.167)
    wire(lowInhibition, dorsal, 0.375)
    wire([lowMemory[-1]], ventral, 0.375)

    # Cue-free exploration uses faster translation and stronger steering.
    defaultExcitation = takeE(1)
    defaultInhibition = takeI(1)
    configure(defaultExcitation + defaultInhibition, -35.0, -50.0, 0.8, 20.0)
    wire(highInhibition + lowInhibition, defaultExcitation + defaultInhibition, 1.5)
    wire(defaultExcitation, dorsal + ventral, 6.0)
    wire(defaultInhibition, dorsal + ventral, 6.0)
    wire(defaultInhibition, dorsal, 0.05)
    wire(defaultExcitation, ventral, 0.05)
    wire(defaultExcitation, forward, 0.8)
    wire(defaultInhibition, backward, 0.3)

    # The anterior ring retains encounter history; a coincidence gate
    # restricts reversal to the actual anterior touch.
    anteriorPath = takeE(8)
    ring(anteriorPath)
    wire(anterior, [anteriorPath[0]], 0.7)
    anteriorGate = takeE(1)
    configure(anteriorGate, -65.0, -35.0, 0.8, 20.0)
    wire(anterior, anteriorGate, 0.23)
    wire([anteriorPath[-1]], anteriorGate, 0.5)
    wire([anteriorPath[-1]], forward, 0.2)

    posteriorPath = takeE(8)
    configure(posteriorPath, -65.0, -35.0, 0.8, 20.0)
    wire(posterior, [posteriorPath[0]], 1.05)
    for position in range(7):
        wire([posteriorPath[position]], [posteriorPath[position + 1]], 2.0)

    anteriorInhibition = takeI(1)
    posteriorInhibition = takeI(1)
    configure(anteriorInhibition + posteriorInhibition, -65.0, -35.0, 0.8, 20.0)
    wire(anteriorGate, anteriorInhibition, 2.0)
    wire([posteriorPath[-1]], posteriorInhibition, 2.0)
    wire(anteriorInhibition, forward, 2.0)
    wire(anteriorGate, backward, 2.0)
    wire([posteriorPath[-1]], forward, 2.0)
    wire(posteriorInhibition, backward, 2.0)

    # Non-overlapping ON and OFF gates distinguish successive taps.
    slowTouchExcitation = takeE(1)
    slowTouchInhibition = takeI(1)
    configure(slowTouchExcitation + slowTouchInhibition, -65.0, -35.0, 0.15, 150.0)
    wire(anteriorGate, slowTouchExcitation + slowTouchInhibition, 2.0)
    stableOn = takeE(1)
    stableOff = takeE(1)
    configure(stableOn, -65.0, -35.0, 0.8, 20.0)
    configure(stableOff, -35.0, -50.0, 0.8, 20.0)
    wire(anteriorGate, stableOn, 0.6)
    wire(slowTouchExcitation, stableOn, 0.6)
    wire(anteriorInhibition, stableOff, 1.2)
    wire(slowTouchInhibition, stableOff, 1.2)

    # Each transition record has an input cell and an obligatory output
    # cell. Their reciprocal excitation retains the completed transition.
    transitionMemory = takeE(8)
    configure(transitionMemory, -65.0, -35.0, 0.8, 20.0)
    for stage in range(4):
        pair = transitionMemory[2 * stage:2 * stage + 2]
        wire([pair[0]], [pair[1]], 2.0)
        wire([pair[1]], [pair[0]], 2.0)
        if stage == 0:
            wire(stableOn, [pair[0]], 1.5)
        else:
            wire([transitionMemory[2 * stage - 1]], [pair[0]], 0.55)
            if stage % 2 == 0:
                wire(stableOn, [pair[0]], 0.55)
            else:
                wire(stableOff, [pair[0]], 0.55)

    # ON after ON/OFF/ON/OFF selects the alternate target. The associated
    # sustained speed change makes this recurrent state affect locomotion.
    burstMemory = takeE(8)
    ring(burstMemory)
    wire([transitionMemory[-1]], [burstMemory[0]], 0.55)
    wire(stableOn, [burstMemory[0]], 0.55)
    burstInhibition = takeI(1)
    configure(burstInhibition, -65.0, -35.0, 0.8, 20.0)
    wire([burstMemory[-1]], burstInhibition, 2.0)
    wire(burstInhibition, dorsal, 0.235)
    wire([burstMemory[-1]], ventral, 0.235)
    wire(burstInhibition, forward, 0.25)
    wire(posteriorInhibition, transitionMemory + burstMemory, 5.0)

    groups = [
        {'family': 'F1', 'cells': sensoryGroup},
        {'family': 'F2', 'cells': highMemory},
        {'family': 'F3', 'cells': lowMemory[:8]},
        {'family': 'F3', 'cells': lowMemory[8:]},
        {'family': 'F4', 'cells': anteriorPath},
        {'family': 'F4', 'cells': posteriorPath},
        {'family': 'F5', 'cells': transitionMemory},
        {'family': 'F5', 'cells': burstMemory}
    ]
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(chemSources, dtype=np.int32),
        'chem_destinations': np.asarray(chemDestinations, dtype=np.int32),
        'chem_weights': np.asarray(chemWeights, dtype=np.float64),
        'gap_u': np.asarray([], dtype=np.int32),
        'gap_v': np.asarray([], dtype=np.int32),
        'gap_weights': np.asarray([], dtype=np.float64),
        'groups': groups
    }
