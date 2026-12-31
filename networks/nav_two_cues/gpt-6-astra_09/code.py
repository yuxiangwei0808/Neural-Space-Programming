def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'])
    inter = [int(c) for c in context['idx_interneurons']]
    forcedNegative = [c for c in inter if fixed[c] == -1]
    selectable = [c for c in inter if fixed[c] != -1 and fixed[c] != 1]
    inhibitory = (forcedNegative + selectable)[:72]
    inhibitorySet = set(inhibitory)
    excitatory = [c for c in inter if c not in inhibitorySet]
    signs = np.where(fixed == -1, -1, 1).astype(np.int8)

    layout = [
        ('firstL', 14, 1), ('firstR', 14, 1),
        ('blockR', 4, -1), ('blockL', 4, -1),
        ('differentLR', 8, 1), ('differentRL', 8, 1),
        ('differentMemory', 12, 1), ('differentInhibition', 8, -1),
        ('ordinaryAnterior', 8, 1), ('ordinaryPosterior', 8, 1),
        ('swappedPosterior', 8, 1), ('swappedAnterior', 8, 1),
        ('reverseCommand', 8, 1), ('accelerateCommand', 8, 1),
        ('reverseOutput', 8, 1), ('accelerateOutput', 8, 1),
        ('reverseInhibition', 8, -1),
        ('pinchDetector', 12, 1), ('arrestMemory', 12, 1),
        ('arrestOutput', 8, -1), ('releaseDetector', 8, -1),
        ('favourableMatch', 8, 1), ('unfavourableMatch', 8, -1),
        ('favourableDifferent', 8, 1), ('unfavourableDifferent', 8, -1),
        ('runMemory', 12, 1), ('straightOutput', 8, -1),
        ('wordTransition', 8, -1)
    ]
    banks = {}
    positiveCursor = 0
    negativeCursor = 0
    for name, count, sign in layout:
        if sign == 1:
            cells = excitatory[positiveCursor:positiveCursor + count]
            positiveCursor += count
        else:
            cells = inhibitory[negativeCursor:negativeCursor + count]
            negativeCursor += count
        banks[name] = cells
        signs[cells] = sign

    parameters = {
        'tau_m': np.full(n, 60.0, dtype=np.float64),
        'e_leak': np.full(n, -70.0, dtype=np.float64),
        'theta': np.full(n, -35.0, dtype=np.float64),
        'beta': np.full(n, 0.8, dtype=np.float64),
        'input_gain': np.zeros(n, dtype=np.float64),
        'bias': np.zeros(n, dtype=np.float64)
    }
    for name in ['firstL', 'firstR', 'differentMemory', 'arrestMemory', 'runMemory']:
        parameters['tau_m'][banks[name]] = 120.0

    anterior = [int(c) for c in context['idx_ant_touch']]
    posterior = [int(c) for c in context['idx_post_touch']]
    cueL = [int(context['idx_cue'][0])]
    cueR = [int(context['idx_cue'][1])]
    saltL = [int(context['idx_salt'][0])]
    saltR = [int(context['idx_salt'][1])]
    for c in anterior + posterior + cueL + cueR + saltL + saltR:
        parameters['e_leak'][c] = -65.0
        parameters['tau_m'][c] = 20.0
        parameters['input_gain'][c] = 60.0
    parameters['theta'][saltL] = -47.0
    parameters['theta'][saltR] = -57.0

    forward = [int(c) for c in context['idx_motor_fwd']]
    backward = [int(c) for c in context['idx_motor_bwd']]
    dorsal = [int(c) for c in context['idx_motor_dorsal']]
    ventral = [int(c) for c in context['idx_motor_ventral']]
    parameters['e_leak'][forward] = -50.0
    parameters['theta'][forward] = -50.0
    parameters['beta'][forward] = 0.2
    parameters['tau_m'][forward] = 50.0
    parameters['e_leak'][backward] = -65.0
    parameters['theta'][backward] = -35.0
    parameters['beta'][backward] = 0.6
    parameters['tau_m'][backward] = 50.0

    # Search curvature is reduced to limit nose-rotation contamination
    # of the salt derivative before a straight run is selected.
    parameters['e_leak'][dorsal] = -35.0
    parameters['bias'][dorsal] = -1.52702139612797
    parameters['theta'][dorsal] = -45.0
    parameters['beta'][dorsal] = 0.1
    parameters['tau_m'][dorsal] = 80.0
    parameters['e_leak'][ventral] = -45.0
    parameters['theta'][ventral] = -45.0
    parameters['beta'][ventral] = 0.1
    parameters['tau_m'][ventral] = 80.0
    parameters['input_gain'] = np.where(np.asarray(context['input_mask'], dtype=np.bool_), parameters['input_gain'], 0.0)

    sources = []
    destinations = []
    weights = []
    gapU = []
    gapV = []
    gapWeights = []

    def wire(sourceCells, targetCells, conductance):
        for target in targetCells:
            eligible = [source for source in sourceCells if source != target]
            if len(eligible) > 0:
                weight = conductance / len(eligible)
                for source in eligible:
                    sources.append(int(source))
                    destinations.append(int(target))
                    weights.append(float(weight))

    for name, count, sign in layout:
        cells = banks[name]
        for a in range(len(cells)):
            for b in range(a + 1, len(cells)):
                gapU.append(cells[a])
                gapV.append(cells[b])
                gapWeights.append(0.15 / (len(cells) - 1))

    # Persistent first-letter storage with reciprocal exclusion.
    for name in ['firstL', 'firstR', 'differentMemory', 'arrestMemory', 'runMemory']:
        wire(banks[name], banks[name], 1.8)
    wire(cueL, banks['firstL'], 1.8)
    wire(cueR, banks['firstR'], 1.8)
    wire(banks['firstL'], banks['blockR'], 1.8)
    wire(banks['firstR'], banks['blockL'], 1.8)
    wire(banks['blockR'], banks['firstR'], 4.0)
    wire(banks['blockL'], banks['firstL'], 4.0)

    # Detect the opposite second letter and retain the mismatch state.
    wire(banks['firstL'], banks['differentLR'], 0.65)
    wire(cueR, banks['differentLR'], 0.65)
    wire(banks['firstR'], banks['differentRL'], 0.65)
    wire(cueL, banks['differentRL'], 0.65)
    wire(banks['differentLR'], banks['differentMemory'], 1.8)
    wire(banks['differentRL'], banks['differentMemory'], 1.8)
    wire(banks['differentMemory'], banks['differentInhibition'], 1.8)
    wire(banks['differentLR'], banks['wordTransition'], 1.8)
    wire(banks['differentRL'], banks['wordTransition'], 1.8)
    wire(banks['wordTransition'], banks['runMemory'], 3.5)

    # Touch routing depends on the persistent first letter.
    wire(anterior, banks['ordinaryAnterior'], 1.85)
    wire(posterior, banks['ordinaryPosterior'], 1.85)
    wire(banks['blockL'], banks['ordinaryAnterior'], 4.0)
    wire(banks['blockL'], banks['ordinaryPosterior'], 4.0)
    wire(posterior, banks['swappedPosterior'], 0.65)
    wire(banks['firstR'], banks['swappedPosterior'], 0.65)
    wire(anterior, banks['swappedAnterior'], 0.65)
    wire(banks['firstR'], banks['swappedAnterior'], 0.65)
    wire(banks['ordinaryAnterior'], banks['reverseCommand'], 1.8)
    wire(banks['swappedPosterior'], banks['reverseCommand'], 1.8)
    wire(banks['ordinaryPosterior'], banks['accelerateCommand'], 1.8)
    wire(banks['swappedAnterior'], banks['accelerateCommand'], 1.8)
    wire(banks['reverseCommand'], banks['reverseOutput'], 1.8)
    wire(banks['accelerateCommand'], banks['accelerateOutput'], 1.8)
    wire(banks['reverseOutput'], backward, 1.8)
    wire(banks['reverseOutput'], banks['reverseInhibition'], 1.8)
    wire(banks['reverseInhibition'], forward, 1.8)
    wire(banks['accelerateOutput'], forward, 0.7)

    # Coincident touch sets arrest; coincident cues clear arrest.
    wire(anterior, banks['pinchDetector'], 0.65)
    wire(posterior, banks['pinchDetector'], 0.65)
    wire(banks['pinchDetector'], banks['arrestMemory'], 1.8)
    wire(banks['arrestMemory'], banks['arrestOutput'], 1.8)
    wire(banks['arrestOutput'], forward, 5.0)
    wire(banks['arrestOutput'], backward, 5.0)
    wire(cueL, banks['releaseDetector'], 0.65)
    wire(cueR, banks['releaseDetector'], 0.65)
    wire(banks['releaseDetector'], banks['arrestMemory'], 3.5)

    # Word-dependent salt valence controls the recurrent run state.
    # Increased ASER sensitivity ends attractive runs earlier after
    # their closest approach and facilitates outward mismatch runs.
    wire(saltL, banks['favourableMatch'], 1.85)
    wire(saltR, banks['unfavourableMatch'], 1.85)
    wire(banks['differentInhibition'], banks['favourableMatch'], 4.0)
    wire(banks['differentInhibition'], banks['unfavourableMatch'], 4.0)
    wire(saltR, banks['favourableDifferent'], 0.65)
    wire(banks['differentMemory'], banks['favourableDifferent'], 0.65)
    wire(saltL, banks['unfavourableDifferent'], 0.65)
    wire(banks['differentMemory'], banks['unfavourableDifferent'], 0.65)
    wire(banks['favourableMatch'], banks['runMemory'], 1.8)
    wire(banks['favourableDifferent'], banks['runMemory'], 1.8)
    wire(banks['unfavourableMatch'], banks['runMemory'], 3.4)
    wire(banks['unfavourableDifferent'], banks['runMemory'], 3.4)
    wire(banks['runMemory'], banks['straightOutput'], 1.8)
    # Conductance balances dorsal voltage at the ventral midpoint.
    wire(banks['straightOutput'], dorsal, 0.242085102967772)

    groups = [
        {'family': 'B1', 'cells': banks['differentLR'].copy()},
        {'family': 'B1', 'cells': banks['differentRL'].copy()},
        {'family': 'B2', 'cells': banks['reverseCommand'].copy()},
        {'family': 'B2', 'cells': banks['accelerateCommand'].copy()},
        {'family': 'B3', 'cells': banks['arrestMemory'].copy()},
        {'family': 'B3', 'cells': banks['releaseDetector'].copy()},
        {'family': 'B4', 'cells': banks['reverseOutput'].copy()},
        {'family': 'B4', 'cells': banks['accelerateOutput'].copy()}
    ]
    return {
        'parameters': parameters,
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.asarray(gapU, dtype=np.int32),
        'gap_v': np.asarray(gapV, dtype=np.int32),
        'gap_weights': np.asarray(gapWeights, dtype=np.float64),
        'groups': groups
    }
