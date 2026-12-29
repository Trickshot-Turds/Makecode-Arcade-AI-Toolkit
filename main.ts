// ArcadeAI 5.10.0 | Offline learning for MakeCode Arcade
// 5.10: "skip easy examples" (faster training), Adam and AdamW update in one pass.
// 5.9: bigger networks (16384 wide, 64 layers, 4 million weights, 60000 examples), about 1.3x to 2x faster training, ReLU, train-for-time, brain size block.
// Graphs: watch an AI learn on screen. Many AIs at once ("use AI named"), teams of brains that vote (ensembles) and random forests.
// Kids: the "Start here" group (short, plain words). Under "More": only the expert blocks.
// The older "Easy AI" and "Simple" blocks are hidden from the toolbox but still work: you choose optimizer, speed, size and look-ahead;
// learning rates, batches, check sets, early stopping and the DQN loop are handled for you.
// Every detailed block is under "More". Mix freely: a setting you set with an expert
// block is left alone by the Simple blocks until "AI let simple blocks manage all settings".
// Optimizers: SGD, Momentum, Nesterov, Adam, AdamW, RMSProp, Lion
// Mini-batch training, cosine schedule, adaptive descent, validation checkpoints, rollback
// Training, validation and test datasets; tabular Q-learning; Double DQN; character models
// Accuracy is returned as a percentage: 0 to 100.

enum KidAnswer {
    //% block="yes"
    Yes,
    //% block="no"
    No,
    //% block="left"
    Left,
    //% block="right"
    Right,
    //% block="up"
    Up,
    //% block="down"
    Down,
    //% block="fight"
    Fight,
    //% block="run"
    Run,
    //% block="hide"
    Hide,
    //% block="star"
    Star,
    //% block="heart"
    Heart,
    //% block="coin"
    Coin
}

enum KidGoal {
    //% block="catch"
    Catch,
    //% block="run from"
    RunFrom
}

enum GraphKind {
    //% block="learning (mistakes going down)"
    Loss,
    //% block="score (percent right)"
    Score,
    //% block="player game score"
    Player,
    //% block="how sure"
    Sure,
    //% block="my own numbers"
    Custom
}

enum GraphCorner {
    //% block="top right"
    TopRight,
    //% block="top left"
    TopLeft,
    //% block="bottom right"
    BottomRight,
    //% block="bottom left"
    BottomLeft
}

//% color="#3657AD" weight=85 icon="\uf126" block="Arcade AI"
//% groups='["Start here", "Graphs", "Many AIs", "Teams and forests", "Network", "Training", "Datasets", "Prediction", "Vision", "Replay", "Rewards", "Deep RL", "Language", "Storage"]'
namespace ArcadeAI {
    export enum OutputMode {
        //% block="sigmoid + mean squared error"
        Sigmoid,
        //% block="classification + cross entropy"
        Classification,
        Linear
    }
    export enum Activation {
        Sigmoid,
        Tanh,
        LeakyReLU,
        //% block="ReLU (fastest for big networks)"
        ReLU
    }
    let hidden = Activation.Sigmoid
    let outputMode = OutputMode.Sigmoid
    let seed = 0
    let decay = 0
    let normLimit = 0
    let trainingOrder: number[] = []
    let cursor = 0
    let epochLoss = 0
    let epochs = 0
    let stale = 0
    let previousInput = ""
    let cachedInput: number[] = []
    let logit: number[] = []
    let logNorm = 0
    let trueHits: number[] = []
    let actual: number[] = []
    let predicted: number[] = []
    let first: number[] = []
    let second: number[] = []
    let theta: number[] = []
    let best: number[] = []
    let grad: number[] = []
    let offset: number[] = []

    // Learning-rate schedule. scheduleStep counts every optimizer step and is not
    // reset when optimizer moments are reset (rollback, optimizer change), so a
    // rollback late in training does not restart warmup at full rate.
    let scheduleSteps = 0
    let warmSteps = 0
    let scheduleStep = 0
    let currentRate = 0

    // Double DQN state.
    let targetNet: number[] = []
    let states: number[][] = []
    let future: number[][] = []
    let moves: number[] = []
    let rewards: number[] = []
    let terminals: boolean[] = []
    let writeAt = 0
    let capacityD = 0
    let syncPeriod = 0
    let updatesD = 0
    let gammaD = 0.99
    // 0 = copy the target network every syncPeriod updates; above 0 = move it
    // this fraction toward the online network after every update (smoother).
    let softTau = 0

    const MAX_Q_STATES = 20000
    // the most examples one dataset, AI, team or forest keeps
    const MAX_EXAMPLES = 60000

    // When an expert block sets one of these by hand, the Simple blocks stop
    // changing it. "AI let simple blocks manage settings" hands control back.
    let simpleApplying = false
    let ownRate = false
    let ownBatch = false
    let ownDecay = false
    let ownNorm = false
    let ownClip = false
    let ownSchedule = false
    let ownAdaptive = false
    let ownTau = false
    const STORAGE_LIMIT = 7840

    //% advanced=true
    //% group="Network"
    //% block="AI random seed $value (0 random)"
    export function setSeed(value: number) {
        seed = finite(value) ? Math.floor(Math.abs(value)) % 2147483647 : 0
    }

    function random01(): number {
        if (!seed) return Math.random()
        seed = (seed * 16807) % 2147483647
        return seed / 2147483647
    }

    //% advanced=true
    //% group="Network"
    //% block="AI hidden activation $kind"
    export function setActivation(kind: Activation) {
        if (!networkReady) { fail("Create the network before choosing the activation"); return }
        if (kind != Activation.Sigmoid && kind != Activation.Tanh && kind != Activation.LeakyReLU && kind != Activation.ReLU) { fail("Unknown activation"); return }
        if (hidden == kind) return
        flushBatch()
        clearTransitions()
        hidden = kind
        resetOptimizerState()
        clearBestWeights()
        restartProgress()
        markChanged()
    }

    //% advanced=true
    //% group="Training"
    //% block="AI weight decay $amount"
    export function setWeightDecay(amount: number) {
        if (!simpleApplying) ownDecay = true
        if (finite(amount)) decay = Math.max(0, Math.min(1, amount))
    }

    //% advanced=true
    //% group="Training"
    //% block="AI global gradient norm limit $limit"
    export function setNormLimit(limit: number) {
        if (!simpleApplying) ownNorm = true
        if (finite(limit)) normLimit = Math.max(0, limit)
    }

    let lastError = ""
    let totalParameters = 0

    //% advanced=true
    //% group="Network"
    //% block="AI last error"
    export function getLastError(): string { return lastError }

    //% advanced=true
    //% group="Network"
    //% block="AI parameter count"
    export function parameterCount(): number { return totalParameters }

    function fail(message: string): boolean {
        lastError = message
        return false
    }

    function finite(n: number): boolean { return !isNaN(n) && Math.abs(n) <= 3.4e38 }

    // Accept signed decimals and exponents, rejecting numeric prefixes such as 1oops.
    function numberToken(t: string): boolean {
        let a = 0
        let b = t.length
        while (a < b && t.charCodeAt(a) <= 32) a++
        while (b > a && t.charCodeAt(b - 1) <= 32) b--
        let digits = 0
        let point = false
        let exponent = false
        let sign = true
        for (let i = a; i < b; i++) {
            let c = t.charAt(i)
            let code = t.charCodeAt(i)
            if (code >= 48 && code <= 57) digits++
            else if (sign && (c == "+" || c == "-")) { }
            else if (c == "." && !point && !exponent) point = true
            else if ((c == "e" || c == "E") && digits > 0 && !exponent) {
                exponent = true
                digits = 0
                sign = true
                continue
            } else return false
            sign = false
        }
        return digits > 0
    }

    // 4 million: about 160 MB while training with Adam in the browser
    const MAX_PARAMETERS = 4194304

    function countShape(shape: number[]): number {
        if (shape.length < 2 || shape.length > 64) return 0
        let count = 0
        for (let i = 0; i < shape.length; i++) {
            let n = shape[i]
            if (n < 1 || n > 16384 || n != Math.floor(n)) return 0
            if (i > 0) count += n * (1 + shape[i - 1])
        }
        return count <= MAX_PARAMETERS ? count : 0
    }

    export enum AutoSaveMode {
        EveryLearningUpdate,
        EveryInterval
    }

    export enum Optimizer {
        //% block="SGD (slow and steady)"
        SGD,
        //% block="Momentum (builds up speed)"
        Momentum,
        //% block="Adam (best all-rounder)"
        Adam,
        //% block="RMSProp (good for changing goals)"
        RMSProp,
        //% block="AdamW (Adam that generalizes better)"
        AdamW,
        //% block="Lion (small sure steps)"
        Lion,
        //% block="Nesterov (momentum that looks ahead)"
        Nesterov
    }

    let layers: number[] = []
    let learningRate = 0.1
    let networkReady = false

    let batchSize = 8
    let batchCount = 0
    let lastLoss = 0

    let optimizer = Optimizer.Adam
    let momentum = 0.85
    let beta1 = 0.9
    let beta2 = 0.999
    let optimizerEpsilon = 0.000001
    let gradientClip = 1
    let optimizerStepCount = 0


    let lastGradientMagnitude = 0

    let bestScore = 999999999
    let bestModelReady = false

    // Adaptive descent: validation-driven learning-rate control and rollback.
    let adaptiveEnabled = false
    let adaptiveMinRate = 0.00001
    let adaptiveMaxRate = 0.01
    let adaptiveIncrease = 1.04
    let adaptiveDecrease = 0.65
    let adaptivePatience = 3
    let adaptiveCooldown = 2
    let adaptiveBadChecks = 0
    let adaptiveCooldownLeft = 0
    let adaptiveBestLoss = 999999999
    let adaptiveLastStep = -1
    let adaptiveImprovements = 0
    let adaptiveRegressions = 0
    let adaptiveRollbacks = 0

    let activationBuffers: number[][] = []
    let deltaBuffers: number[][] = []

    let trainingInputs: number[][] = []
    let trainingTargets: number[][] = []
    let validationInputs: number[][] = []
    let validationTargets: number[][] = []
    let testInputs: number[][] = []
    let testTargets: number[][] = []

    let validationAccuracyPercent = 0
    let testAccuracyPercent = 0
    let validationLossValue = 0
    let testLossValue = 0

    let saveEnabled = false
    let saveMode = AutoSaveMode.EveryInterval
    let saveInterval = 10
    let elapsedSeconds = 0
    let dirty = false
    let storageKey = "ArcadeAI.Network"

    // Stored already parsed so replay training does not re-parse strings.
    let replayInputs: number[][] = []
    let replayTargets: number[][] = []
    let replayCapacity = 100

    let activeActions: number[] = []
    let qStates: string[] = []
    let qValues: number[][] = []

    function randomWeight(scale: number): number {
        return (random01() * 2 - 1) * scale
    }

    function parseValues(data: string): number[] {
        let result: number[] = []
        if (!data) return []
        let parts = data.split(",")

        for (let i = 0; i < parts.length; i++) {
            // Binary image features and integer labels avoid a floating-point parse.
            if (parts[i].length == 1) {
                let digit = parts[i].charCodeAt(0) - 48
                if (digit < 0 || digit > 9) return []
                result.push(digit)
                continue
            }
            if (!numberToken(parts[i])) return []
            let value = parseFloat(parts[i])
            if (!finite(value)) return []
            result.push(value)
        }

        return result
    }

    function markChanged(): void {
        dirty = true
        if (saveEnabled &&
            saveMode == AutoSaveMode.EveryLearningUpdate) {
            autoSave()
        }
    }

    // Auto save writes full precision when it fits, otherwise falls back to 8-bit.
    function autoSave(): boolean {
        if (!networkReady) return false
        return writeModel(saveBytes() > STORAGE_LIMIT && compactBytes() <= STORAGE_LIMIT)
    }

    // NETWORK CREATION

    //% advanced=true
    //% group="Network"
    //% block="create AI network with layers $sizes"
    //% sizes.defl="2,6,1"
    export function createNetwork(sizes: string): void {
        let newLayers = parseValues(sizes)
        let count = countShape(newLayers)
        if (count == 0) {
            fail("Use 2 to 64 integer widths from 1 to 16384, max " + MAX_PARAMETERS + " parameters")
            return
        }
        lastError = ""
        totalParameters = count
        outputMode = OutputMode.Sigmoid
        resetExamples()
        layers = newLayers
        hidden = Activation.Sigmoid
        theta = []
        for (let l = 1; l < layers.length; l++) {
            let scale = Math.sqrt(6 / (layers[l - 1] + layers[l]))
            for (let n = 0; n < layers[l]; n++) {
                theta.push(0)
                for (let p = 0; p < layers[l - 1]; p++) theta.push(randomWeight(scale))
            }
        }

        networkReady = true
        buildWorkspaces()
        resetBatch()
        resetOptimizerState()
        scheduleStep = 0
        clearBestWeights()
        resetAdaptiveCounters()
        dirty = true
    }

    //% advanced=true
    //% group="Training"
    //% block="set AI learning rate $rate"
    export function setLearningRate(rate: number): void {
        if (!simpleApplying) ownRate = true
        if (!finite(rate)) { fail("Invalid training setting"); return }
        if (adaptiveEnabled)
            learningRate = Math.max(adaptiveMinRate, Math.min(adaptiveMaxRate, rate))
        else
            learningRate = Math.max(0.00001, Math.min(1, rate))
    }

    //% advanced=true
    //% group="Training"
    //% block="choose AI optimizer $method"
    export function chooseOptimizer(method: Optimizer): void {
        setOptimizer(method)
    }

    //% advanced=true
    //% group="Training"
    //% block="set AI optimizer $method"
    export function setOptimizer(method: number): void {
        if (!finite(method) || method!=Math.floor(method) || method<0 || method>6) { fail("Unknown optimizer"); return }
        flushBatch()
        lastError=""
        if (method <= 0) optimizer = Optimizer.SGD
        else if (method == 1) optimizer = Optimizer.Momentum
        else if (method == 2) optimizer = Optimizer.Adam
        else if (method == 4) optimizer = Optimizer.AdamW
        else if (method == 5) optimizer = Optimizer.Lion
        else if (method == 6) optimizer = Optimizer.Nesterov
        else optimizer = Optimizer.RMSProp
        // An optimizer picked with an expert block becomes the Simple choice too.
        if (!simpleApplying) simpleOptimizer = optimizer
        resetOptimizerState()
    }

    //% advanced=true
    //% group="Training"
    //% block="set AI momentum $value"
    export function setMomentum(value: number): void {
        if (!finite(value)) { fail("Invalid training setting"); return }
        momentum = Math.max(0, Math.min(0.99, value))
    }

    //% advanced=true
    //% group="Training"
    //% block="set AI Adam beta one $value"
    export function setBeta1(value: number): void {
        if (!finite(value)) { fail("Invalid training setting"); return }
        beta1 = Math.max(0.5, Math.min(0.9999, value))
    }

    //% advanced=true
    //% group="Training"
    //% block="set AI Adam beta two $value"
    export function setBeta2(value: number): void {
        if (!finite(value)) { fail("Invalid training setting"); return }
        beta2 = Math.max(0.5, Math.min(0.99999, value))
    }

    //% advanced=true
    //% group="Training"
    //% block="set AI optimizer epsilon $value"
    export function setOptimizerEpsilon(value: number): void {
        if (!finite(value)) { fail("Invalid training setting"); return }
        optimizerEpsilon = Math.max(0.000000001, value)
    }

    //% advanced=true
    //% group="Training"
    //% block="set AI gradient clip $value"
    export function setGradientClip(value: number): void {
        if (!simpleApplying) ownClip = true
        if (!finite(value)) { fail("Invalid training setting"); return }
        gradientClip = Math.max(0, value)
    }

    function zeros(size: number): number[] {
        let a: number[] = []
        for (let i = 0; i < size; i++) a.push(0)
        return a
    }

    function cloneNumbers(a: number[]): number[] {
        let result: number[] = []
        for (let v of a) result.push(v)
        return result
    }

    function resetOptimizerState() {
        first = []
        second = []
        optimizerStepCount = 0
        currentRate = 0
    }

    function clearBestWeights() {
        best = []
        bestScore = 999999999
        bestModelReady = false
        stale = 0
        adaptiveBestLoss = 999999999
        adaptiveBadChecks = 0
        adaptiveCooldownLeft = 0
        adaptiveLastStep = -1
    }

    function resetAdaptiveCounters() {
        adaptiveBadChecks = 0
        adaptiveCooldownLeft = 0
        adaptiveBestLoss = bestModelReady ? bestScore : 999999999
        adaptiveLastStep = optimizerStepCount
        adaptiveImprovements = 0
        adaptiveRegressions = 0
        adaptiveRollbacks = 0
    }

    // Called once for each genuinely new optimizer step, not for repeated
    // evaluations of unchanged weights.
    function updateAdaptiveDescent(score: number) {
        if (!adaptiveEnabled || !networkReady || !finite(score)) return
        if (optimizerStepCount == adaptiveLastStep) return
        adaptiveLastStep = optimizerStepCount

        if (adaptiveBestLoss == 999999999) {
            adaptiveBestLoss = score
            adaptiveBadChecks = 0
            return
        }

        let tolerance = Math.max(0.00000001, Math.abs(adaptiveBestLoss) * 0.0001)

        if (score < adaptiveBestLoss - tolerance) {
            adaptiveBestLoss = score
            adaptiveBadChecks = 0
            adaptiveImprovements++
            if (adaptiveCooldownLeft > 0) adaptiveCooldownLeft--
            else learningRate = Math.min(adaptiveMaxRate, learningRate * adaptiveIncrease)
            return
        }

        if (score > adaptiveBestLoss + tolerance) {
            adaptiveRegressions++
            adaptiveBadChecks++
            learningRate = Math.max(adaptiveMinRate, learningRate * adaptiveDecrease)

            if (adaptiveBadChecks >= adaptivePatience &&
                adaptiveCooldownLeft <= 0 && bestModelReady) {
                loadCheckpoint()
                adaptiveLastStep = optimizerStepCount
                adaptiveBadChecks = 0
                adaptiveCooldownLeft = adaptiveCooldown
                adaptiveRollbacks++
                markChanged()
            }
            return
        }

        adaptiveBadChecks = 0
        if (adaptiveCooldownLeft > 0) adaptiveCooldownLeft--
    }

    function restartProgress() {
        cursor = 0
        trainingOrder = []
        epochLoss = 0
        epochs = 0
        stale = 0
        trueHits = []
        actual = []
        predicted = []
    }

    //% advanced=true
    //% group="Training"
    //% block="AI release training memory"
    export function releaseTrainingMemory() {
        flushBatch()
        resetOptimizerState()
        clearBestWeights()
        restartProgress()
        grad = []
        deltaBuffers = []
        clearTransitions()
    }

    //% advanced=true
    //% group="Network"
    //% block="AI allocated parameter slots"
    export function parameterSlots(): number {
        return theta.length + grad.length + first.length + second.length + best.length + targetNet.length
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI consider best weights with score $score"
    export function considerBestWeights(score: number): boolean {
        if (!networkReady || !finite(score) || (bestModelReady && score >= bestScore)) return false
        if (best.length != theta.length) best = cloneNumbers(theta)
        else for (let i = 0; i < theta.length; i++) best[i] = theta[i]
        bestScore = score
        bestModelReady = true
        return true
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI restore best weights"
    export function restoreBestWeights(): boolean {
        if (!networkReady || !bestModelReady) return false
        loadCheckpoint()
        markChanged()
        return true
    }

    // Copy the best weights back. The DQN replay buffer is kept, and the target
    // network is synced so Double DQN stays consistent after a restore.
    function loadCheckpoint() {
        // Discard pending gradients: they were computed for the weights being replaced.
        if (batchCount > 0) grad = []
        batchCount = 0
        for (let i = 0; i < theta.length; i++) theta[i] = best[i]
        if (targetNet.length == theta.length)
            for (let i = 0; i < theta.length; i++) targetNet[i] = theta[i]
        cursor = 0
        epochLoss = 0
        resetOptimizerState()
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI best score"
    export function getBestScore(): number {
        return bestScore
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI has best weights"
    export function hasBestWeights(): boolean {
        return bestModelReady
    }

    //% advanced=true
    //% group="Training"
    //% block="AI last gradient magnitude"
    export function getGradientMagnitude(): number {
        return lastGradientMagnitude
    }

    function resetExamples(): void {
        clearAllDatasets()
        replayInputs = []
        replayTargets = []
        lastLoss = 0
        lastGradientMagnitude = 0
    }

    // Choose before adding examples. Changing the objective clears old examples.
    //% advanced=true
    //% group="Network"
    //% block="set AI output mode $mode"
    export function setOutputMode(mode: OutputMode): void {
        if (!networkReady) { fail("Create the network before choosing the output mode"); return }
        if (mode != OutputMode.Sigmoid && mode != OutputMode.Classification && mode != OutputMode.Linear) { fail("Unknown output mode"); return }
        if (mode == outputMode) return
        flushBatch()
        outputMode = mode
        clearTransitions()
        resetExamples()
        resetOptimizerState()
        clearBestWeights()
        markChanged()
    }

    function validPair(x: number[], y: number[]): boolean {
        if (!networkReady || x.length != layers[0] || y.length != outputCount())
            return fail("Check input and target counts and numbers")
        if (outputMode == OutputMode.Classification) {
            let sum = 0
            for (let v of y) {
                if (v < 0 || v > 1) return fail("Targets must be in 0 to 1")
                sum += v
            }
            if (y.length > 1 && Math.abs(sum - 1) > 0.00001)
                return fail("Class targets must sum to one")
        }
        lastError = ""
        return true
    }

    // Evaluate cross entropy from logits to avoid taking log(0).
    function objective(y: number[], out: number[]): number {
        let loss = 0
        if (outputMode != OutputMode.Classification) {
            for (let j = 0; j < y.length; j++) {
                let d = y[j] - out[j]
                loss += d * d
            }
            return loss / y.length
        }
        if (y.length == 1) {
            let z = logit[0]
            return Math.max(0, z) - z*y[0] + Math.log(1 + Math.exp(-Math.abs(z)))
        }
        for (let j = 0; j < y.length; j++) loss += y[j]*(logNorm - logit[j])
        return loss
    }

    function label(values: number[]): number {
        if (values.length == 1) return values[0] >= 0.5 ? 1 : 0
        let best = 0
        for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i
        return best
    }

    // FORWARD PROPAGATION

    function buildWorkspaces() {
        clearTransitions()
        offset = [0]
        grad = []
        activationBuffers = [[]]
        deltaBuffers = []
        let base = 0
        for (let l = 1; l < layers.length; l++) {
            offset.push(base)
            base += layers[l] * (1 + layers[l - 1])
            activationBuffers.push(zeros(layers[l]))
        }
        logit = zeros(outputCount())
        restartProgress()
    }

    // Indexes of the nonzero values going into each layer. forward() lists them
    // once per layer and every neuron then skips the zeros (picture inputs and
    // ReLU layers are mostly zeros); calculateGradients() reuses the same list.
    let nzIndex: number[][] = []
    let nzCount: number[] = []
    let nzOwner: number[][] = null

    function prepareSparse() {
        nzOwner = activationBuffers
        nzIndex = []
        nzCount = []
        for (let l = 0; l < layers.length - 1; l++) {
            nzIndex.push(zeros(layers[l]))
            nzCount.push(-1)
        }
    }

    // Flat rows are [bias, w0, w1, ...]. Offsets are shared by all passes.
    // Inner loops are unrolled by four: in the simulator every loop turn costs
    // about as much as the multiply-add itself.
    function forward(input: number[], classOnly: boolean, frozen: boolean): number[][] {
        activationBuffers[0] = input
        if (nzOwner != activationBuffers || nzIndex.length != layers.length - 1) prepareSparse()
        let finalLayer = layers.length - 1
        let params = frozen ? targetNet : theta
        for (let l = 1; l <= finalLayer; l++) {
            let prev = activationBuffers[l-1]
            let out = activationBuffers[l]
            let pos = offset[l]
            let width = prev.length
            let count = out.length
            let stride = width + 1
            let list = nzIndex[l-1]
            let used = 0
            let sparse = width >= 24 && count >= 4
            if (sparse) {
                for (let j = 0; j < width; j++) if (prev[j] != 0) { list[used] = j; used++ }
            }
            if (sparse && used * 4 < width * 3) {
                nzCount[l-1] = used
                let used4 = used - 3
                for (let n = 0; n < count; n++) {
                    let z = params[pos]
                    let row = pos + 1
                    let i = 0
                    while (i < used4) {
                        let a = list[i], b = list[i+1], c = list[i+2], d = list[i+3]
                        z += params[row+a]*prev[a] + params[row+b]*prev[b] + params[row+c]*prev[c] + params[row+d]*prev[d]
                        i += 4
                    }
                    while (i < used) {
                        let a = list[i]
                        z += params[row+a]*prev[a]
                        i++
                    }
                    out[n] = z
                    pos += stride
                }
            } else {
                nzCount[l-1] = -1
                let width4 = width - 3
                for (let n = 0; n < count; n++) {
                    let z = params[pos]
                    let row = pos + 1
                    let j = 0
                    while (j < width4) {
                        z += params[row+j]*prev[j] + params[row+j+1]*prev[j+1] + params[row+j+2]*prev[j+2] + params[row+j+3]*prev[j+3]
                        j += 4
                    }
                    while (j < width) {
                        z += params[row+j]*prev[j]
                        j++
                    }
                    out[n] = z
                    pos += stride
                }
            }
            if (l == finalLayer) {
                // A monotonic output transform does not change class rank.
                if (classOnly || outputMode == OutputMode.Linear) continue
                if (outputMode == OutputMode.Classification) {
                    for (let n = 0; n < count; n++) logit[n] = out[n]
                    if (count > 1) {
                        let peak = out[label(out)]
                        let total = 0
                        for (let j = 0; j < count; j++) {
                            out[j] = Math.exp(out[j] - peak)
                            total += out[j]
                        }
                        logNorm = peak + Math.log(total)
                        for (let j = 0; j < count; j++) out[j] /= total
                        continue
                    }
                }
                for (let n = 0; n < count; n++) {
                    let z = out[n]
                    out[n] = 1/(1+Math.exp(z < -20 ? 20 : (z > 20 ? -20 : -z)))
                }
            } else if (hidden == Activation.ReLU) {
                for (let n = 0; n < count; n++) if (out[n] < 0) out[n] = 0
            } else if (hidden == Activation.LeakyReLU) {
                for (let n = 0; n < count; n++) if (out[n] < 0) out[n] *= 0.01
            } else if (hidden == Activation.Tanh) {
                for (let n = 0; n < count; n++) {
                    let z = out[n]
                    out[n] = 2/(1+Math.exp(z < -10 ? 20 : (z > 10 ? -20 : -2*z))) - 1
                }
            } else {
                for (let n = 0; n < count; n++) {
                    let z = out[n]
                    out[n] = 1/(1+Math.exp(z < -20 ? 20 : (z > 20 ? -20 : -z)))
                }
            }
        }
        return activationBuffers
    }

    function readInput(input: string): number[] {
        if (input != previousInput) {
            previousInput = input
            cachedInput = parseValues(input)
        }
        return cachedInput
    }

    //% advanced=true
    //% group="Prediction"
    //% block="AI foreground pixels $picture width $width height $height background $background"
    //% background.defl=0 width.defl=5 height.defl=5
    export function imageMask(picture: Image, width: number, height: number, background: number): number[] {
        if (!picture || width < 1 || height < 1 || width != Math.floor(width) ||
            height != Math.floor(height) || width*height > 16384 || background != Math.floor(background) || background < 0 || background > 15) {
            fail("Invalid image mask size or background")
            return []
        }
        let result: number[] = []
        for (let y = 0; y < height; y++) {
            let top = Math.floor(y*picture.height/height)
            let bottom = Math.max(top+1,Math.floor((y+1)*picture.height/height))
            for (let x = 0; x < width; x++) {
                let left = Math.floor(x*picture.width/width)
                let right = Math.max(left+1,Math.floor((x+1)*picture.width/width))
                let lit = 0
                for (let j = top; j < bottom; j++) {
                    for (let i = left; i < right; i++) {
                        if (picture.getPixel(i,j) != background) lit++
                    }
                }
                result.push(lit / ((bottom-top)*(right-left)))
            }
        }
        lastError = ""
        return result
    }

    //% advanced=true
    //% group="Prediction"
    //% block="AI predict numbers $input"
    export function predictNumbers(input: number[]): number[] {
        if (!networkReady || !input || input.length != inputCount()) {
            fail("Invalid prediction dimensions")
            return []
        }
        for (let v of input) if (!finite(v)) {
            fail("Invalid prediction value")
            return []
        }
        lastError = ""
        let out = forward(input, false, false)[layers.length-1]
        activationBuffers[0] = []
        return cloneNumbers(out)
    }

    //% advanced=true
    //% group="Prediction"
    //% block="AI predict from inputs $input"
    export function predict(input: string): string {
        if (!networkReady) return ""
        let values = readInput(input)
        if (values.length != layers[0]) {
            fail("Invalid prediction input")
            return ""
        }
        lastError = ""
        let result = forward(values, false, false)
        return result[result.length - 1].join(",")
    }

    //% advanced=true
    //% group="Prediction"
    //% block="AI predict highest output from inputs $input"
    export function predictClass(input: string): number {
        if (!networkReady) { fail("Create a network first"); return -1 }
        let values = readInput(input)
        if (values.length != layers[0]) {
            fail("Invalid prediction input")
            return -1
        }
        lastError = ""

        let scores = forward(values, true, false)[layers.length-1]
        if (scores.length == 1) return scores[0] >= (outputMode == OutputMode.Linear ? 0.5 : 0) ? 1 : 0
        return label(scores)
    }

    //% advanced=true
    //% group="Prediction"
    //% block="AI output $index for inputs $input"
    //% index.min=0
    export function predictOutput(index: number, input: string): number {
        let x = readInput(input)
        if (!networkReady || x.length != inputCount() || index < 0 || index != Math.floor(index) || index >= outputCount()) {
            fail("Invalid input or output index")
            return -1
        }
        lastError = ""
        return forward(x, false, false)[layers.length - 1][index]
    }

    // GRADIENT CALCULATION

    function calculateGradients(input: number[], expected: number[], action: number): number {
        let last = layers.length - 1
        if (!grad.length) grad = zeros(totalParameters)
        if (!deltaBuffers.length) {
            deltaBuffers.push([])
            for (let l = 1; l <= last; l++) deltaBuffers.push(zeros(layers[l]))
        }
        let acts = forward(input, false, false)
        let out = acts[last]
        let loss = action < 0 ? objective(expected, out) : 0
        let error = deltaBuffers[last]
        for (let j = 0; j < out.length; j++) {
            let v = out[j]
            if (action >= 0) {
                error[j] = 0
                if (action == j) {
                    let diff = expected[0] - v
                    let a = Math.abs(diff)
                    loss = a <= 1 ? 0.5*diff*diff : a-0.5
                    error[j] = Math.max(-1,Math.min(1,diff))
                }
                continue
            }
            let d = expected[j] - v
            if (outputMode == OutputMode.Linear) {
                error[j] = 2*d/out.length
                continue
            }
            error[j] = outputMode == OutputMode.Classification ? d : 2*d*v*(1-v)/out.length
        }
        // an example the AI already answers right with confidence teaches almost nothing:
        // with "skip easy examples" on, no backward pass for it (only while training epochs)
        if (skipEasyLimit > 0 && inEpoch && action < 0) {
            let worst = 0
            for (let j = 0; j < out.length; j++) {
                let e = expected[j] - out[j]
                if (e < 0) e = -e
                if (e > worst) worst = e
            }
            if (worst < skipEasyLimit) {
                skippedEasy = true
                easySkipped++
                return loss
            }
        }
        let sums = grad
        let params = theta
        for (let l = last; l >= 1; l--) {
            let delta = deltaBuffers[l]
            let back = deltaBuffers[l-1]
            let prev = acts[l-1]
            let width = prev.length
            let stride = width + 1
            let k = offset[l]
            let count = delta.length
            let width4 = width - 3
            if (l == 1) {
                // first layer: no error to send back, and zero inputs give zero gradients
                let used = nzCount[0]
                let list = nzIndex.length ? nzIndex[0] : null
                let used4 = used - 3
                for (let j = 0; j < count; j++) {
                    let d = delta[j]
                    sums[k] += d
                    let row = k + 1
                    k += stride
                    if (d == 0) continue
                    if (used >= 0) {
                        let i = 0
                        while (i < used4) {
                            let a = list[i], b = list[i+1], c = list[i+2], e = list[i+3]
                            sums[row+a] += d*prev[a]
                            sums[row+b] += d*prev[b]
                            sums[row+c] += d*prev[c]
                            sums[row+e] += d*prev[e]
                            i += 4
                        }
                        while (i < used) {
                            let a = list[i]
                            sums[row+a] += d*prev[a]
                            i++
                        }
                    } else {
                        let i = 0
                        while (i < width4) {
                            sums[row+i] += d*prev[i]
                            sums[row+i+1] += d*prev[i+1]
                            sums[row+i+2] += d*prev[i+2]
                            sums[row+i+3] += d*prev[i+3]
                            i += 4
                        }
                        while (i < width) {
                            sums[row+i] += d*prev[i]
                            i++
                        }
                    }
                }
                continue
            }
            for (let i = 0; i < width; i++) back[i] = 0
            let used = nzCount[l-1]
            if (hidden == Activation.ReLU && used >= 0) {
                // ReLU: a unit that gave 0 has no gradient and passes no error back,
                // so only the units that fired are touched
                let list = nzIndex[l-1]
                for (let j = 0; j < count; j++) {
                    let d = delta[j]
                    sums[k] += d
                    let row = k + 1
                    k += stride
                    if (d == 0) continue
                    for (let i = 0; i < used; i++) {
                        let a = list[i]
                        sums[row+a] += d*prev[a]
                        back[a] += d*params[row+a]
                    }
                }
                continue
            }
            for (let j = 0; j < count; j++) {
                let d = delta[j]
                sums[k] += d
                let row = k + 1
                k += stride
                if (d == 0) continue
                let i = 0
                while (i < width4) {
                    sums[row+i] += d*prev[i]
                    back[i] += d*params[row+i]
                    sums[row+i+1] += d*prev[i+1]
                    back[i+1] += d*params[row+i+1]
                    sums[row+i+2] += d*prev[i+2]
                    back[i+2] += d*params[row+i+2]
                    sums[row+i+3] += d*prev[i+3]
                    back[i+3] += d*params[row+i+3]
                    i += 4
                }
                while (i < width) {
                    sums[row+i] += d*prev[i]
                    back[i] += d*params[row+i]
                    i++
                }
            }
            if (hidden == Activation.Sigmoid) {
                for (let i = 0; i < width; i++) { let v = prev[i]; back[i] *= v * (1 - v) }
            } else if (hidden == Activation.Tanh) {
                for (let i = 0; i < width; i++) { let v = prev[i]; back[i] *= 1 - v*v }
            } else if (hidden == Activation.ReLU) {
                for (let i = 0; i < width; i++) if (prev[i] <= 0) back[i] = 0
            } else {
                for (let i = 0; i < width; i++) if (prev[i] < 0) back[i] *= 0.01
            }
        }
        return loss
    }

    function shrinkWeights(step: number) {
        let params = theta
        if (decay > 0) {
            for (let l = 1; l < layers.length; l++) {
                let k = offset[l]
                for (let n = 0; n < layers[l]; n++) {
                    k++
                    for (let i = 0; i < layers[l-1]; i++) {
                        params[k] *= 1-step*decay
                        k++
                    }
                }
            }
        }
    }

    function applyOptimizerStep(count: number) {
        let adam = optimizer == Optimizer.Adam || optimizer == Optimizer.AdamW
        let lion = optimizer == Optimizer.Lion
        let mom = optimizer == Optimizer.Momentum || optimizer == Optimizer.Nesterov
        let rms = optimizer == Optimizer.RMSProp
        if ((adam || mom || lion) && !first.length) first = zeros(totalParameters)
        if ((adam || rms) && !second.length) second = zeros(totalParameters)
        optimizerStepCount++
        let inv1 = adam ? 1/(1-Math.pow(beta1,optimizerStepCount)) : 1
        let inv2 = adam ? 1/(1-Math.pow(beta2,optimizerStepCount)) : 1
        let scale = 1/count
        let sums = grad
        let params = theta
        let m = first
        let v = second
        let squared = 0
        if (normLimit > 0) {
            let norm = 0
            for (let x of sums) norm += x*x
            if (norm*scale*scale > normLimit*normLimit) scale = normLimit / Math.sqrt(norm)
        }
        let clip = gradientClip
        let step = learningRate
        scheduleStep++
        if (scheduleSteps > 0) {
            if (scheduleStep <= warmSteps) step *= scheduleStep / warmSteps
            else {
                let progress = Math.min(1,(scheduleStep-warmSteps)/(scheduleSteps-warmSteps))
                step *= 0.1 + 0.45*(1+Math.cos(Math.PI*progress))
            }
        }
        currentRate = step
        let b1 = beta1
        let b2 = beta2
        // AdamW and Lion shrink weights directly. Every other optimizer gets
        // classic L2: decay * weight is added to the gradient before the
        // optimizer sees it, which is what makes Adam and AdamW differ.
        let decoupled = optimizer == Optimizer.AdamW || lion
        let l2 = !decoupled && decay > 0
        let wd = l2 ? decay : 0
        if (adam && normLimit <= 0) {
            // Adam and AdamW in one pass: shrink (AdamW), average, decay, clip and update
            // each weight right away (the same maths in the same order as two passes)
            let shrink = decoupled && decay > 0 ? 1 - step*decay : 1
            let c1 = 1 - b1, c2 = 1 - b2, eps = optimizerEpsilon
            let s1 = step * inv1
            for (let l = 1; l < layers.length; l++) {
                let width = layers[l-1]
                let k = offset[l]
                for (let n = 0; n < layers[l]; n++) {
                    let end = k + width + 1
                    let bias = k
                    while (k < end) {
                        let p = params[k]
                        if (k != bias && shrink != 1) p *= shrink
                        let g = sums[k] * scale
                        if (wd > 0 && k != bias) g -= wd * p
                        if (g > clip) { if (clip > 0) g = clip }
                        else if (g < -clip && clip > 0) g = -clip
                        squared += g*g
                        sums[k] = 0
                        let vk = b2*v[k] + c2*g*g
                        v[k] = vk
                        let mk = b1*m[k] + c1*g
                        m[k] = mk
                        params[k] = p + s1*mk / (Math.sqrt(vk*inv2) + eps)
                        k++
                    }
                }
            }
            lastGradientMagnitude = Math.sqrt(squared / totalParameters)
            batchCount = 0
            return
        }
        if (decoupled) shrinkWeights(step)
        // Pass 1: average, weight decay (not on biases), clip; the gradient stays in sums.
        for (let l = 1; l < layers.length; l++) {
            let width = layers[l-1]
            let k = offset[l]
            for (let n = 0; n < layers[l]; n++) {
                let end = k + width + 1
                let bias = k
                while (k < end) {
                    let g = sums[k] * scale
                    if (wd > 0 && k != bias) g -= wd * params[k]
                    if (g > clip) { if (clip > 0) g = clip }
                    else if (g < -clip && clip > 0) g = -clip
                    sums[k] = g
                    squared += g*g
                    k++
                }
            }
        }
        // Pass 2: one tight loop for the chosen optimizer.
        let total = params.length
        if (adam) {
            let c1 = 1 - b1, c2 = 1 - b2, eps = optimizerEpsilon
            let s1 = step * inv1
            for (let k = 0; k < total; k++) {
                let g = sums[k]
                sums[k] = 0
                let vk = b2*v[k] + c2*g*g
                v[k] = vk
                let mk = b1*m[k] + c1*g
                m[k] = mk
                params[k] += s1*mk / (Math.sqrt(vk*inv2) + eps)
            }
        } else if (rms) {
            let c2 = 1 - b2, eps = optimizerEpsilon
            for (let k = 0; k < total; k++) {
                let g = sums[k]
                sums[k] = 0
                let vk = b2*v[k] + c2*g*g
                v[k] = vk
                params[k] += step*g / (Math.sqrt(vk) + eps)
            }
        } else if (lion) {
            let c1 = 1 - b1, c2 = 1 - b2
            for (let k = 0; k < total; k++) {
                let g = sums[k]
                sums[k] = 0
                let mk = m[k]
                let sign = b1*mk + c1*g
                if (sign > 0) params[k] += step
                else if (sign < 0) params[k] -= step
                m[k] = b2*mk + c2*g
            }
        } else if (mom) {
            let nesterov = optimizer == Optimizer.Nesterov
            let mu = momentum
            for (let k = 0; k < total; k++) {
                let g = sums[k]
                sums[k] = 0
                let mk = mu*m[k] + g
                m[k] = mk
                params[k] += step*(nesterov ? g + mu*mk : mk)
            }
        } else {
            for (let k = 0; k < total; k++) {
                params[k] += step*sums[k]
                sums[k] = 0
            }
        }
        lastGradientMagnitude = Math.sqrt(squared / totalParameters)
        batchCount = 0
    }

    // TRAINING

    //% advanced=true
    //% group="Training"
    //% block="train AI with inputs $input expected outputs $target"
    export function train(input: string, target: string): void {
        if (!networkReady) return

        let values = parseValues(input)
        let expected = parseValues(target)
        if (!validPair(values, expected)) return

        flushBatch()

        lastLoss = calculateGradients(values, expected, -1)

        applyOptimizerStep(1)
        resetBatch()
        markChanged()
    }

    // MINI-BATCH TRAINING

    function resetBatch() {
        if (batchCount > 0) grad = []
        batchCount = 0
    }

    //% advanced=true
    //% group="Training"
    //% block="AI train number arrays $input target $target"
    export function trainNumbers(input: number[], target: number[]): boolean {
        if (!input || !target) return fail("Missing training array")
        if (!validPair(input, target)) return false
        for (let x of input) if (!finite(x)) return fail("Invalid input")
        for (let y of target) if (!finite(y)) return fail("Invalid target")
        lastLoss = calculateGradients(input, target, -1)
        activationBuffers[0] = []
        batchCount++
        if (batchCount >= batchSize) flushBatch()
        return true
    }

    //% advanced=true
    //% group="Training"
    //% block="set AI batch size $size"
    export function setBatchSize(size: number): void {
        if (!simpleApplying) ownBatch = true
        if (!finite(size)) { fail("Invalid training setting"); return }
        flushBatch()
        batchSize = Math.max(1, Math.min(256, Math.floor(size)))
    }

    //% advanced=true
    //% group="Training"
    //% block="train AI batch example inputs $input expected outputs $target"
    export function trainBatchExample(input: string, target: string): void {
        if (!networkReady) return

        let values = parseValues(input)
        let expected = parseValues(target)
        if (!validPair(values, expected)) return

        lastLoss = calculateGradients(values, expected, -1)

        batchCount++
        if (batchCount >= batchSize) flushBatch()
    }

    //% advanced=true
    //% group="Training"
    //% block="apply AI batch"
    export function flushBatch(): boolean {
        if (!networkReady || batchCount == 0) return false
        applyOptimizerStep(batchCount)
        resetBatch()
        markChanged()
        return true
    }

    //% advanced=true
    //% group="Training"
    //% block="AI current loss"
    export function getLoss(): number {
        return lastLoss
    }

    //% advanced=true
    //% group="Training"
    //% block="AI pending batch examples"
    export function getBatchCount(): number {
        return batchCount
    }

    // IMAGE INPUT

    //% advanced=true
    //% group="Prediction"
    //% block="convert image to AI inputs $picture width $targetWidth height $targetHeight"
    export function imageToInputs(
        picture: Image,
        targetWidth: number,
        targetHeight: number
    ): string {
        let result: number[] = []
        if (!picture || !finite(targetWidth) || !finite(targetHeight)) {
            fail("Invalid image or size")
            return ""
        }
        targetWidth = Math.max(1, Math.min(64, Math.floor(targetWidth)))
        targetHeight = Math.max(1, Math.min(64, Math.floor(targetHeight)))
        // Note: pixel values are palette indexes divided by 15, not brightness.
        // For shapes, "AI foreground pixels" or "AI sprite features" work better.

        for (let y = 0; y < targetHeight; y++) {
            for (let x = 0; x < targetWidth; x++) {
                let sourceX = Math.floor(x * picture.width / targetWidth)
                let sourceY = Math.floor(y * picture.height / targetHeight)
                result.push(picture.getPixel(sourceX, sourceY) / 15)
            }
        }
        return result.join(",")
    }

    // INPUT AUGMENTATION

    //% advanced=true
    //% group="Prediction"
    //% block="augment AI inputs $input noise $noise"
    export function augmentInputs(input: string, noise: number): string {
        let values = parseValues(input)
        if (values.length == 0) return ""

        noise = Math.max(0, Math.min(0.5, noise))
        for (let i = 0; i < values.length; i++) {
            values[i] += (random01() * 2 - 1) * noise
            values[i] = Math.max(0, Math.min(1, values[i]))
        }
        return values.join(",")
    }

    // DATASETS

    function addExample(
        inputs: number[][],
        targets: number[][],
        input: string,
        target: string
    ): boolean {
        if (!networkReady || inputs.length >= MAX_EXAMPLES) return fail("Create the network first, up to " + MAX_EXAMPLES + " examples per dataset")
        let x = parseValues(input)
        let y = parseValues(target)
        if (!validPair(x, y)) return false

        inputs.push(x)
        targets.push(y)
        if (inputs == validationInputs) clearBestWeights()
        if (inputs == trainingInputs && (epochs > 0 || trainingOrder.length > 0)) restartProgress()
        return true
    }

    //% advanced=true
    //% group="Datasets"
    //% block="add AI training example inputs $input target $target"
    export function addTrainingExample(input: string, target: string): boolean {
        return addExample(trainingInputs, trainingTargets, input, target)
    }

    //% advanced=true
    //% group="Datasets"
    //% block="add AI validation example inputs $input target $target"
    export function addValidationExample(input: string, target: string): boolean {
        return addExample(validationInputs, validationTargets, input, target)
    }

    //% advanced=true
    //% group="Datasets"
    //% block="add AI test example inputs $input target $target"
    export function addTestExample(input: string, target: string): boolean {
        return addExample(testInputs, testTargets, input, target)
    }

    //% advanced=true
    //% group="Datasets"
    //% block="clear AI datasets"
    export function clearAllDatasets(): void {
        restartProgress()
        clearBestWeights()
        trainingInputs = []
        trainingTargets = []
        if (activationBuffers.length) activationBuffers[0] = []
        validationInputs = []
        validationTargets = []
        testInputs = []
        testTargets = []
        validationAccuracyPercent = 0
        testAccuracyPercent = 0
        validationLossValue = 0
        testLossValue = 0
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI training example count"
    export function trainingExampleCount(): number {
        return trainingInputs.length
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI validation example count"
    export function validationExampleCount(): number {
        return validationInputs.length
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI test example count"
    export function testExampleCount(): number {
        return testInputs.length
    }

    //% advanced=true
    //% group="Datasets"
    //% block="train AI dataset for one epoch"
    export function trainDatasetEpoch(): number {
        if (!networkReady || trainingInputs.length == 0) {
            fail("Add training examples first")
            return 0
        }

        trainSlice(trainingInputs.length)
        return lastLoss
    }

    let skipEasyLimit = 0       // 0: off
    let inEpoch = false
    let skippedEasy = false
    let easySkipped = 0

    /**
     * Faster training: examples the AI already gets right with confidence (every output
     * within 0.05 of the answer) skip the slow backward pass. Later epochs get much faster.
     */
    //% advanced=true
    //% group="Training"
    //% block="AI skip easy examples $on"
    //% on.shadow=toggleOnOff on.defl=true
    export function setSkipEasy(on: boolean): void {
        skipEasyLimit = on ? 0.05 : 0
    }

    /** How many examples "skip easy examples" has skipped so far. */
    //% advanced=true
    //% group="Training"
    //% block="AI easy examples skipped"
    export function easyExamplesSkipped(): number {
        return easySkipped
    }

    // Processes at most one epoch. Small slices let the game run between calls.
    //% advanced=true
    //% group="Datasets"
    //% block="AI train up to $examples examples | epoch complete"
    //% examples.min=1 examples.defl=4
    export function trainSlice(examples: number): boolean {
        let size = trainingInputs.length
        if (!networkReady || !size) return fail("Add training examples first")
        if (!finite(examples) || examples < 1) return fail("Invalid slice size")
        if (!cursor) {
            flushBatch()
            if (trainingOrder.length != size) {
                trainingOrder = []
                for (let i = 0; i < size; i++) trainingOrder.push(i)
            }
            for (let i = size-1; i > 0; i--) {
                let j = Math.floor(random01()*(i+1))
                let temp = trainingOrder[i]
                trainingOrder[i] = trainingOrder[j]
                trainingOrder[j] = temp
            }
            epochLoss = 0
        }
        let end = Math.min(size, cursor + Math.floor(examples))
        inEpoch = true
        while (cursor < end) {
            let idx = trainingOrder[cursor++]
            epochLoss += calculateGradients(trainingInputs[idx], trainingTargets[idx], -1)
            if (skippedEasy) { skippedEasy = false; continue }
            batchCount++
            if (batchCount >= batchSize) flushBatch()
        }
        inEpoch = false
        lastLoss = epochLoss / cursor
        lastError = ""
        if (cursor < size) return false
        flushBatch()
        cursor = 0
        epochs++
        return true
    }

    /**
     * Trains for about this many milliseconds, then stops so the game keeps running.
     * Put it in "on game update" to learn in the background at full speed.
     */
    //% advanced=true
    //% group="Datasets"
    //% block="AI train for $ms ms | epoch complete"
    //% ms.min=1 ms.max=1000 ms.defl=10
    export function trainFor(ms: number): boolean {
        if (!networkReady || !trainingInputs.length) return fail("Add training examples first")
        if (!finite(ms) || ms <= 0) return fail("Invalid time")
        const stopAt = control.millis() + ms
        let done = false
        do {
            done = trainSlice(1)
        } while (!done && control.millis() < stopAt)
        return done
    }

    let practiceMs = 8

    /** How many milliseconds of each frame "keep practicing" may use (all AIs together). */
    //% advanced=true
    //% group="Datasets"
    //% block="AI practice time per frame $ms ms"
    //% ms.min=1 ms.max=100 ms.defl=8
    export function setPracticeTime(ms: number): void {
        if (!finite(ms) || ms < 1) { fail("Invalid time"); return }
        practiceMs = Math.min(1000, ms)
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI finished epochs"
    export function epochCount(): number { return epochs }

    //% advanced=true
    //% group="Datasets"
    //% block="AI train slice $examples until $maxEpochs epochs or $patience stale checks"
    //% examples.defl=4 maxEpochs.defl=100 patience.defl=10
    export function fitStep(examples: number, maxEpochs: number, patience: number): boolean {
        if (!trainingInputs.length || !validationInputs.length) {
            fail("Fit needs both training and validation sets")
            return true
        }
        if (maxEpochs < 1 || examples < 1 || patience < 0 || !finite(maxEpochs) || !finite(examples) || !finite(patience)) {
            fail("Invalid training limits")
            return true
        }
        if (epochs >= maxEpochs || (patience > 0 && stale >= patience)) return true
        if (!trainSlice(examples)) return false
        let old = bestScore
        let hadBest = bestModelReady
        let score = evaluateValidation()
        stale = !hadBest || score < old ? 0 : stale+1
        if (epochs >= maxEpochs || (patience > 0 && stale >= patience)) {
            restoreBestWeights()
            evaluateValidation()
            return true
        }
        return false
    }

    function evaluateDataset(inputs: number[][], targets: number[][]): number[] {
        if (!inputs.length) return [0, 0]
        let total = 0
        let correct = 0
        let classes = Math.max(2, outputCount())
        actual = zeros(classes)
        predicted = zeros(classes)
        trueHits = zeros(classes)
        for (let i = 0; i < inputs.length; i++) {
            let out = forward(inputs[i], false, false)[layers.length - 1]
            let y = targets[i]
            total += objective(y, out)
            let a = label(y)
            let b = label(out)
            actual[a]++
            predicted[b]++
            if (a == b) {
                correct++
                trueHits[a]++
            }
        }
        return [total/inputs.length, correct*100/inputs.length]
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI last evaluation precision percent for class $index"
    export function precision(index: number): number {
        if (index < 0 || index >= predicted.length || !predicted[index]) return 0
        return 100*trueHits[index]/predicted[index]
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI last evaluation recall percent for class $index"
    export function recall(index: number): number {
        if (index < 0 || index >= actual.length || !actual[index]) return 0
        return 100*trueHits[index]/actual[index]
    }

    //% advanced=true
    //% group="Datasets"
    //% block="AI last evaluation F1 percent for class $index"
    export function f1(index: number): number {
        let p = precision(index)
        let r = recall(index)
        return p+r > 0 ? 2*p*r/(p+r) : 0
    }

    //% advanced=true
    //% group="Datasets"
    //% block="evaluate AI validation dataset"
    export function evaluateValidation(): number {
        if (!networkReady || validationInputs.length == 0) return 0

        let result = evaluateDataset(validationInputs, validationTargets)
        validationLossValue = result[0]
        validationAccuracyPercent = result[1]

        considerBestWeights(validationLossValue)
        updateAdaptiveDescent(validationLossValue)
        return validationLossValue
    }

    //% advanced=true
    //% group="Datasets"
    //% block="get AI validation accuracy percent"
    export function getValidationAccuracy(): number {
        return validationAccuracyPercent
    }

    //% advanced=true
    //% group="Datasets"
    //% block="get AI validation loss"
    export function getValidationLoss(): number {
        return validationLossValue
    }

    //% advanced=true
    //% group="Datasets"
    //% block="evaluate AI test dataset"
    export function evaluateTest(): number {
        if (!networkReady || testInputs.length == 0) return 0

        let result = evaluateDataset(testInputs, testTargets)
        testLossValue = result[0]
        testAccuracyPercent = result[1]
        return testLossValue
    }

    //% advanced=true
    //% group="Datasets"
    //% block="get AI test accuracy percent"
    export function getTestAccuracy(): number {
        return testAccuracyPercent
    }

    //% advanced=true
    //% group="Datasets"
    //% block="get AI test loss"
    export function getTestLoss(): number {
        return testLossValue
    }

    // EXPERIENCE REPLAY

    //% advanced=true
    //% group="Replay"
    //% block="set AI replay capacity $capacity"
    export function setReplayCapacity(capacity: number): void {
        if (!finite(capacity)) { fail("Invalid replay capacity"); return }
        replayCapacity = Math.max(1, Math.min(500, Math.floor(capacity)))
        while (replayInputs.length > replayCapacity) {
            replayInputs.shift()
            replayTargets.shift()
        }
    }

    //% advanced=true
    //% group="Replay"
    //% block="remember AI example inputs $input target $target"
    export function rememberExample(input: string, target: string): void {
        let x = parseValues(input)
        let y = parseValues(target)
        if (!validPair(x, y)) return
        if (replayInputs.length >= replayCapacity) {
            replayInputs.shift()
            replayTargets.shift()
        }
        replayInputs.push(x)
        replayTargets.push(y)
    }

    //% advanced=true
    //% group="Replay"
    //% block="train AI from replay memory examples $amount"
    export function replayTrain(amount: number): void {
        if (!networkReady || !finite(amount) || replayInputs.length == 0) return
        amount = Math.max(0, Math.min(100, Math.floor(amount)))

        for (let i = 0; i < amount; i++) {
            let index = Math.floor(random01() * replayInputs.length)
            lastLoss = calculateGradients(replayInputs[index], replayTargets[index], -1)
            batchCount++
            if (batchCount >= batchSize) flushBatch()
        }
        activationBuffers[0] = []
        flushBatch()
    }

    //% advanced=true
    //% group="Replay"
    //% block="AI replay memory size"
    export function replaySize(): number {
        return replayInputs.length
    }

    // REINFORCEMENT LEARNING

    function getStateIndex(state: string, actions: number): number {
        for (let i = 0; i < qStates.length; i++) {
            if (qStates[i] == state) return i
        }
        // Unbounded tables eventually exhaust device memory; stop adding states.
        if (qStates.length >= MAX_Q_STATES) {
            fail("Reward table full; simplify the state text")
            return -1
        }

        qStates.push(state)
        activeActions.push(actions)
        let values: number[] = []
        for (let i = 0; i < actions; i++) values.push(0)
        qValues.push(values)
        return qStates.length - 1
    }

    //% advanced=true
    //% group="Rewards"
    //% block="AI choose action in state $state actions $actions exploration $epsilon"
    export function chooseAction(
        state: string,
        actions: number,
        epsilon: number
    ): number {
        if (!finite(actions) || !finite(epsilon)) return -1
        actions = Math.max(1, Math.min(32, Math.floor(actions)))
        epsilon = Math.max(0, Math.min(1, epsilon))

        let index = getStateIndex(state, actions)
        if (index < 0) return Math.floor(random01() * actions)
        while (qValues[index].length < actions) qValues[index].push(0)
        activeActions[index] = actions

        if (random01() < epsilon) return Math.floor(random01() * actions)

        let best = 0
        for (let i = 1; i < actions; i++) {
            if (qValues[index][i] > qValues[index][best]) best = i
        }
        return best
    }

    //% advanced=true
    //% group="Rewards"
    //% block="AI learn reward state $state action $action reward $reward next state $nextState alpha $alpha gamma $gamma"
    export function learnReward(
        state: string,
        action: number,
        reward: number,
        nextState: string,
        alpha: number,
        gamma: number
    ): void {
        if (!finite(alpha) || !finite(gamma)) return
        if (action < 0 || action >= 32 || action != Math.floor(action) || !finite(reward)) return
        let current = getStateIndex(state, Math.max(4, action + 1))
        if (current < 0 || action >= activeActions[current]) return
        let next = getStateIndex(nextState, activeActions[current])
        if (next < 0) return
        let actions = activeActions[next]

        let bestNext = qValues[next][0]
        for (let i = 1; i < actions; i++) {
            if (qValues[next][i] > bestNext) bestNext = qValues[next][i]
        }

        alpha = Math.max(0, Math.min(1, alpha))
        gamma = Math.max(0, Math.min(1, gamma))

        let oldValue = qValues[current][action]
        qValues[current][action] =
            oldValue + alpha * (reward + gamma * bestNext - oldValue)
    }

    //% advanced=true
    //% group="Rewards"
    //% block="AI clear reward table"
    export function clearQTable(): void {
        activeActions = []
        qStates = []
        qValues = []
    }

    // AUTO SAVE

    //% advanced=true
    //% group="Storage"
    //% block="enable AI auto save mode $mode interval $seconds seconds"
    export function enableAutoSave(
        mode: AutoSaveMode,
        seconds: number
    ): void {
        if (!finite(seconds)) { fail("Invalid auto save interval"); return }
        saveEnabled = true
        saveMode = mode
        saveInterval = Math.max(1, Math.min(3600, Math.floor(seconds)))
        elapsedSeconds = 0
    }

    //% advanced=true
    //% group="Storage"
    //% block="disable AI auto save"
    export function disableAutoSave(): void {
        saveEnabled = false
    }

    //% advanced=true
    //% group="Storage"
    //% block="set AI save storage key $key"
    export function setStorageKey(key: string): void {
        if (!key || key.length > 45 || key.charAt(0) == "#") {
            fail("Choose a nonempty user key up to 45 characters")
            return
        }
        // A new key has nothing saved under it yet, so auto save should write.
        if (storageKey != key) dirty = networkReady
        storageKey = key
        lastError = ""
    }

    // Use the status-returning settings primitive so a failed write can be reported.
    //% shim=settings::_set
    declare function storeModel(key: string, data: Buffer): int32

    function checksum(data: Buffer): number {
        let h = 17
        for (let i = 0; i < data.length - 2; i++) h = (h * 257 + data[i]) % 65521
        return h
    }

    //% advanced=true
    //% group="Storage"
    //% block="AI model save bytes"
    export function saveBytes(): number {
        return networkReady ? 8 + layers.length * 2 + totalParameters * 4 : 0
    }

    //% advanced=true
    //% group="Storage"
    //% block="AI compact save bytes"
    export function compactBytes(): number {
        return networkReady ? 8 + layers.length*2 + 4*(layers.length-1) + totalParameters : 0
    }

    // AI4 preserves the AI3 row order. Header byte 5 selects activation and packing.
    function encode(packed: boolean, maxSize: number): Buffer {
        if (!networkReady) return badBuffer("Create a network first")
        let size = packed ? compactBytes() : saveBytes()
        if (size > maxSize) return badBuffer("Model exceeds the "+maxSize+" byte limit")
        if (batchCount > 0) {
            applyOptimizerStep(batchCount)
            dirty = true
        }
        let b = control.createBuffer(size)
        b[0] = 65
        b[1] = 73
        b[2] = 52
        b[3] = outputMode
        b[4] = layers.length
        b[5] = hidden*2 + (packed ? 1 : 0)
        let pos = 6
        for (let n of layers) {
            b.setNumber(NumberFormat.UInt16LE,pos,n)
            pos += 2
        }
        for (let l = 1; l < layers.length; l++) {
            let end = offset[l] + layers[l]*(layers[l-1]+1)
            let scale = 1
            if (packed) {
                let peak = 0
                for (let i = offset[l]; i < end; i++) peak = Math.max(peak,Math.abs(theta[i]))
                scale = peak == 0 ? 1 : Math.max(1e-30,peak/127)
                b.setNumber(NumberFormat.Float32LE,pos,scale)
                pos += 4
            }
            for (let i = offset[l]; i < end; i++) {
                let x = theta[i]
                if (!finite(x)) return badBuffer("Nonfinite model parameter")
                if (packed) b[pos++] = Math.max(0, Math.min(254,127+Math.round(x/scale)))
                else {
                    b.setNumber(NumberFormat.Float32LE,pos,x)
                    pos += 4
                }
            }
        }
        b.setNumber(NumberFormat.UInt16LE,pos,checksum(b))
        lastError = ""
        return b
    }

    function badBuffer(message: string): Buffer {
        fail(message)
        return null
    }

    function writeModel(packed: boolean): boolean {
        let b = encode(packed, STORAGE_LIMIT)
        if (!b) return false
        if (storeModel(storageKey,b) != 0) return fail("Storage write failed")
        dirty = false
        lastError = ""
        return true
    }

    //% advanced=true
    //% group="Storage"
    //% block="save AI now"
    export function saveAI(): boolean { return writeModel(false) }

    //% advanced=true
    //% group="Storage"
    //% block="save AI compact 8 bit now"
    export function saveCompact(): boolean { return writeModel(true) }

    //% advanced=true
    //% group="Storage"
    //% block="load saved AI"
    export function loadAI(): boolean {
        return decode(settings.readBuffer(storageKey))
    }

    //% advanced=true
    //% group="Storage"
    //% block="AI export model text compact $compact"
    export function exportModel(compact: boolean): string {
        let b = encode(compact, 262144)
        if (!b) return ""
        return b.toHex()
    }

    //% advanced=true
    //% group="Storage"
    //% block="AI import model text $text"
    export function importModel(text: string): boolean {
        if (!text || text.length < 20 || text.length > 524288 || text.length%2)
            return fail("Invalid model text length")
        for (let i = 0; i < text.length; i++) {
            let n = text.charCodeAt(i)
            if (!((n>=48 && n<=57) || (n>=65 && n<=70) || (n>=97 && n<=102)))
                return fail("Use hexadecimal model text")
        }
        return decode(Buffer.fromHex(text))
    }

    function decode(b: Buffer): boolean {
        if (!b || b.length < 10 || b.length > 262144) return fail("No usable saved model")
        let shape: number[] = []
        let values: number[] = []
        let mode = OutputMode.Sigmoid
        let act = Activation.Sigmoid
        if (b[0] == 65 && b[1] == 73 && (b[2] == 51 || b[2] == 52)) {
            let old = b[2] == 51
            if (b[3] > (old ? 1 : 2) || b[4] < 2 || b[4] > 64 || (old ? b[5]!=1 : b[5]>7) ||
                b.length < 8+2*b[4] || checksum(b) != b.getNumber(NumberFormat.UInt16LE,b.length-2))
                return fail("Damaged model")
            let packed = !old && (b[5]&1)!=0
            if (!old) act = Math.idiv(b[5],2)
            mode = b[3]
            let pos = 6
            for (let i = 0; i < b[4]; i++) {
                shape.push(b.getNumber(NumberFormat.UInt16LE,pos))
                pos += 2
            }
            let count = countShape(shape)
            let bytes = packed ? count+4*(shape.length-1) : count*4
            if (!count || pos+bytes+2 != b.length) return fail("Wrong model length")
            for (let l = 1; l < shape.length; l++) {
                let scale = 1
                if (packed) {
                    scale = b.getNumber(NumberFormat.Float32LE,pos)
                    if (!finite(scale) || scale <= 0) return fail("Invalid scale")
                    pos += 4
                }
                let n = (shape[l-1]+1)*shape[l]
                for (let i = 0; i < n; i++) {
                    let x = packed ? (b[pos]-127)*scale : b.getNumber(NumberFormat.Float32LE,pos)
                    if (!finite(x)) return fail("Invalid parameter")
                    values.push(x)
                    pos += packed ? 1 : 4
                }
            }
        } else {
            let sections = b.toString().split("|")
            if (sections.length != 3 || sections[0] != "ARCADEAI2") return fail("Unknown save format")
            shape = parseValues(sections[1])
            let csv = sections[2]
            if (csv.charAt(csv.length-1) == ",") csv = csv.substr(0,csv.length-1)
            values = parseValues(csv)
        }
        let total = countShape(shape)
        if (!total || values.length != total) return fail("Invalid model dimensions")
        if (mode != outputMode || !networkReady || shape[0]!=inputCount() ||
            shape[shape.length-1]!=outputCount()) resetExamples()
        lastLoss = 0
        lastGradientMagnitude = 0
        validationLossValue = 0
        validationAccuracyPercent = 0
        testLossValue = 0
        testAccuracyPercent = 0
        layers = shape
        totalParameters = total
        outputMode = mode
        hidden = act
        theta = values
        networkReady = true
        dirty = false
        buildWorkspaces()
        resetBatch()
        resetOptimizerState()
        scheduleStep = 0
        clearBestWeights()
        resetAdaptiveCounters()
        lastError = ""
        return true
    }

    //% advanced=true
    //% group="Storage"
    //% block="AI has saved data"
    export function hasSavedAI(): boolean {
        return settings.exists(storageKey)
    }

    // INFORMATION

    //% advanced=true
    //% group="Network"
    //% block="AI is ready"
    export function isReady(): boolean {
        return networkReady
    }

    //% advanced=true
    //% group="Network"
    //% block="AI input count"
    export function inputCount(): number {
        return networkReady ? layers[0] : 0
    }

    //% advanced=true
    //% group="Network"
    //% block="AI output count"
    export function outputCount(): number {
        return networkReady ? layers[layers.length - 1] : 0
    }

    //% advanced=true
    //% group="Network"
    //% block="AI layer count"
    export function layerCount(): number {
        return layers.length
    }

    //% advanced=true
    //% group="Training"
    //% block="AI optimizer step count"
    export function getOptimizerStepCount(): number {
        return optimizerStepCount
    }

    //% advanced=true
    //% group="Training"
    //% block="AI cosine schedule total steps $steps warmup $warmup"
    export function cosineSchedule(steps: number, warmup: number) {
        if (!simpleApplying) ownSchedule = true
        if (!finite(steps) || !finite(warmup)) { fail("Invalid schedule"); return }
        scheduleSteps = Math.max(0,Math.floor(steps))
        warmSteps = Math.max(0,Math.min(scheduleSteps-1,Math.floor(warmup)))
        scheduleStep = 0
        lastError = ""
    }

    //% advanced=true
    //% group="Training"
    //% block="AI last effective rate"
    export function effectiveRate(): number { return currentRate }

    //% advanced=true
    //% group="Training"
    //% block="configure adaptive descent minimum rate $minimum maximum rate $maximum"
    export function configureAdaptiveDescent(minimum: number, maximum: number): void {
        if (!simpleApplying) ownAdaptive = true
        if (!finite(minimum) || !finite(maximum)) {
            fail("Invalid adaptive learning-rate limits")
            return
        }
        minimum = Math.max(0.00001, Math.min(1, minimum))
        maximum = Math.max(0.00001, Math.min(1, maximum))
        if (minimum > maximum) {
            let swap = minimum
            minimum = maximum
            maximum = swap
        }
        adaptiveMinRate = minimum
        adaptiveMaxRate = maximum
        learningRate = Math.max(adaptiveMinRate, Math.min(adaptiveMaxRate, learningRate))
        lastError = ""
    }

    //% advanced=true
    //% group="Training"
    //% block="set adaptive descent patience $checks cooldown $cooldown"
    export function setAdaptivePatience(checks: number, cooldown: number): void {
        if (!finite(checks) || !finite(cooldown)) {
            fail("Invalid adaptive patience")
            return
        }
        adaptivePatience = Math.max(1, Math.min(100, Math.floor(checks)))
        adaptiveCooldown = Math.max(0, Math.min(100, Math.floor(cooldown)))
        adaptiveBadChecks = 0
        adaptiveCooldownLeft = 0
        lastError = ""
    }

    //% advanced=true
    //% group="Training"
    //% block="set adaptive descent increase factor $increase decrease factor $decrease"
    export function setAdaptiveFactors(increase: number, decrease: number): void {
        if (!finite(increase) || !finite(decrease)) {
            fail("Invalid adaptive factors")
            return
        }
        adaptiveIncrease = Math.max(1.001, Math.min(2, increase))
        adaptiveDecrease = Math.max(0.05, Math.min(0.95, decrease))
        lastError = ""
    }

    //% advanced=true
    //% group="Training"
    //% block="enable adaptive descent"
    export function enableAdaptiveDescent(): void {
        if (!simpleApplying) ownAdaptive = true
        adaptiveEnabled = true
        // Bring the current rate inside the adaptive range now, rather than
        // jumping (for example from 0.1 to 0.01) at the first improvement.
        learningRate = Math.max(adaptiveMinRate, Math.min(adaptiveMaxRate, learningRate))
        resetAdaptiveCounters()
        lastError = ""
    }

    //% advanced=true
    //% group="Training"
    //% block="disable adaptive descent"
    export function disableAdaptiveDescent(): void {
        if (!simpleApplying) ownAdaptive = true
        adaptiveEnabled = false
        adaptiveBadChecks = 0
        adaptiveCooldownLeft = 0
    }

    //% advanced=true
    //% group="Training"
    //% block="AI adaptive descent enabled"
    export function isAdaptiveDescentEnabled(): boolean {
        return adaptiveEnabled
    }

    //% advanced=true
    //% group="Training"
    //% block="AI adaptive learning rate"
    export function getAdaptiveRate(): number {
        return learningRate
    }

    //% advanced=true
    //% group="Training"
    //% block="AI adaptive best validation loss"
    export function getAdaptiveBestLoss(): number {
        return adaptiveBestLoss
    }

    //% advanced=true
    //% group="Training"
    //% block="AI adaptive improvement count"
    export function getAdaptiveImprovementCount(): number {
        return adaptiveImprovements
    }

    //% advanced=true
    //% group="Training"
    //% block="AI adaptive regression count"
    export function getAdaptiveRegressionCount(): number {
        return adaptiveRegressions
    }

    //% advanced=true
    //% group="Training"
    //% block="AI adaptive rollback count"
    export function getAdaptiveRollbackCount(): number {
        return adaptiveRollbacks
    }

    //% advanced=true
    //% group="Network"
    //% block="AI check parameter count $sizes"
    export function estimateParameters(sizes: string): number {
        return countShape(parseValues(sizes))
    }

    //% advanced=true
    //% group="Network"
    //% block="AI initialize deep classifier $sizes"
    export function deepClassifier(sizes: string): boolean {
        if (!estimateParameters(sizes)) return fail("Invalid network dimensions or parameter budget")
        let automatic = saveEnabled
        let applying = simpleApplying
        saveEnabled = false
        simpleApplying = true
        createNetwork(sizes)
        setActivation(Activation.LeakyReLU)
        setOutputMode(OutputMode.Classification)
        for (let l=1;l<layers.length-1;l++) {
            let scale = Math.sqrt(6/layers[l-1])
            let pos = offset[l]
            for (let j=0;j<layers[l];j++) {
                pos++
                for (let i=0;i<layers[l-1];i++) theta[pos++] = randomWeight(scale)
            }
        }
        chooseOptimizer(Optimizer.AdamW)
        setLearningRate(0.003)
        setWeightDecay(0.01)
        setNormLimit(5)
        setBatchSize(8)
        cosineSchedule(0,0)
        simpleApplying = applying
        // Used directly as an expert preset: its AdamW choice becomes the Simple choice.
        if (!applying) simpleOptimizer = optimizer
        saveEnabled = automatic
        markChanged()
        return true
    }

    function hot(index: number, size: number): number[] {
        let row = zeros(size)
        row[index] = 1
        return row
    }

    //% advanced=true
    //% group="Vision"
    //% block="AI sprite features $picture grid $side background $bg include colors $colors"
    export function spriteFeatures(picture: Image, side: number, bg: number, colors: boolean): number[] {
        if (!picture || side<2 || side>32 || side!=Math.floor(side) || bg<0 || bg>15 || bg!=Math.floor(bg)) {
            fail("Use grid 2 to 32 and background 0 to 15")
            return []
        }
        let x0=picture.width
        let y0=picture.height
        let x1=-1
        let y1=-1
        let hist=zeros(16)
        let count=0
        for (let y=0;y<picture.height;y++) for (let x=0;x<picture.width;x++) {
            let c=picture.getPixel(x,y)
            if (c==bg) continue
            x0=Math.min(x0,x)
            x1=Math.max(x1,x)
            y0=Math.min(y0,y)
            y1=Math.max(y1,y)
            hist[c]++
            count++
        }
        if (!count) { fail("Blank image"); return [] }
        let w=x1-x0+1
        let h=y1-y0+1
        let span=Math.max(w,h)
        let square=image.create(span,span)
        let dx=Math.idiv(span-w,2)
        let dy=Math.idiv(span-h,2)
        for (let y=0;y<h;y++) for (let x=0;x<w;x++)
            if (picture.getPixel(x+x0,y+y0)!=bg) square.setPixel(x+dx,y+dy,1)
        let features=imageMask(square,side,side,0)
        // Horizontal and vertical edge strength on the normalized silhouette.
        for (let i=0;i<side*side;i++) {
            let f=features[i]
            features.push(i%side==0 ? f : Math.abs(f-features[i-1]))
            features.push(i<side ? f : Math.abs(f-features[i-side]))
        }
        if (colors) for (let n of hist) features.push(n/count)
        return features
    }

    // The network's first layer must have exactly this many inputs.
    //% advanced=true
    //% group="Vision"
    //% block="AI sprite feature count grid $side include colors $colors"
    //% side.defl=8
    export function spriteFeatureCount(side: number, colors: boolean): number {
        if (!finite(side) || side < 2 || side > 64 || side != Math.floor(side)) return 0
        return 3 * side * side + (colors ? 16 : 0)
    }

    // Teaching is batched: changes reach the model after "apply AI batch"
    // or once the batch size is reached.
    //% advanced=true
    //% group="Vision"
    //% block="AI teach sprite $picture class $index grid $side background $bg colors $colors"
    export function teachSprite(picture: Image,index: number,side: number,bg: number,colors: boolean): boolean {
        if (outputMode!=OutputMode.Classification || outputCount()<2 || index<0 || index>=outputCount() || index!=Math.floor(index))
            return fail("Use a multiclass network and a valid class index")
        let x=spriteFeatures(picture,side,bg,colors)
        return x.length>0 && trainNumbers(x,hot(index,outputCount()))
    }

    //% advanced=true
    //% group="Vision"
    //% block="AI recognize sprite $picture grid $side background $bg colors $colors min probability $threshold"
    export function recognizeSprite(picture: Image,side: number,bg: number,colors: boolean,threshold: number): number {
        if (outputMode!=OutputMode.Classification || outputCount()<2 || !finite(threshold) || threshold<0 || threshold>1) {
            fail("Check multiclass model and threshold")
            return -1
        }
        let x=spriteFeatures(picture,side,bg,colors)
        if (!x.length) return -1
        let y=predictNumbers(x)
        if (!y.length) return -1
        let index=label(y)
        return y[index]>=threshold ? index : -1
    }

    //% advanced=true
    //% group="Deep RL"
    //% block="AI clear deep replay and target"
    export function clearTransitions() {
        states=[]
        future=[]
        moves=[]
        rewards=[]
        terminals=[]
        targetNet=[]
        writeAt=0
        updatesD=0
        capacityD=0
    }

    //% advanced=true
    //% group="Deep RL"
    //% block="AI enable Double DQN capacity $capacity discount $discount sync steps $period"
    export function enableDQN(capacity: number,discount: number,period: number): boolean {
        if (!networkReady || outputCount()<2 || capacity<1 || capacity>200000 || capacity!=Math.floor(capacity) ||
            !finite(discount) || discount<0 || discount>1 || !finite(period) || period<1 || period!=Math.floor(period))
            return fail("Check model, actions, capacity, discount and sync period")
        flushBatch()
        setOutputMode(OutputMode.Linear)
        clearTransitions()
        targetNet=cloneNumbers(theta)
        capacityD=capacity
        gammaD=discount
        syncPeriod=period
        if (!ownTau) softTau=0
        lastError=""
        return true
    }

    function validState(x: number[]): boolean {
        if (!x || x.length!=inputCount()) return false
        for (let n of x) if (!finite(n)) return false
        return true
    }

    //% advanced=true
    //% group="Deep RL"
    //% block="AI choose deep action $state exploration $epsilon"
    export function deepAction(state: number[],epsilon: number): number {
        if (outputMode!=OutputMode.Linear || outputCount()<2 || !validState(state) || !finite(epsilon) || epsilon<0 || epsilon>1) {
            fail("Check linear network, state or exploration")
            return -1
        }
        lastError=""
        if (epsilon>0 && random01()<epsilon) return Math.floor(random01()*outputCount())
        return label(predictNumbers(state))
    }

    //% advanced=true
    //% group="Deep RL"
    //% block="AI remember state $state action $action reward $reward next $nextState terminal $terminal"
    export function rememberTransition(state: number[],action: number,reward: number,nextState: number[],terminal: boolean): boolean {
        if (!capacityD || !validState(state) || (!terminal && !validState(nextState)) || !finite(reward) ||
            action<0 || action>=outputCount() || action!=Math.floor(action)) return fail("Check DQN and transition")
        let current=cloneNumbers(state)
        let next:number[]=[]
        if(!terminal)next=cloneNumbers(nextState)
        if(writeAt==moves.length){
            states.push(current)
            future.push(next)
            rewards.push(reward)
            moves.push(action)
            terminals.push(terminal)
        }else{
            states[writeAt]=current
            future[writeAt]=next
            rewards[writeAt]=reward
            moves[writeAt]=action
            terminals[writeAt]=terminal
        }
        writeAt=(writeAt+1)%capacityD
        lastError=""
        return true
    }

    /**
     * How the target network follows the main one. 0 copies it every sync period.
     * A small value such as 0.01 moves it a little after every update, which is smoother.
     */
    //% advanced=true
    //% group="Deep RL"
    //% block="AI DQN soft target update rate $tau"
    //% tau.defl=0.01
    export function setSoftTargetUpdate(tau: number): void {
        if (!finite(tau)) { fail("Invalid soft update rate"); return }
        softTau = Math.max(0, Math.min(1, tau))
        ownTau = true
        lastError = ""
    }

    //% advanced=true
    //% group="Deep RL"
    //% block="AI deep replay size"
    export function transitionCount(): number { return moves.length }

    //% advanced=true
    //% group="Deep RL"
    //% block="AI train Double DQN samples $samples"
    export function trainDQN(samples: number): boolean {
        if (!capacityD || outputMode!=OutputMode.Linear || targetNet.length!=theta.length) return fail("Enable Double DQN first")
        if (!moves.length || samples<1 || samples>128 || samples!=Math.floor(samples)) return fail("Need replay and 1 to 128 samples")
        flushBatch()
        let loss=0
        let last=layers.length-1
        for (let n=0;n<samples;n++) {
            let i=Math.floor(random01()*moves.length)
            let y=rewards[i]
            if (!terminals[i]) {
                let chosen=label(forward(future[i],true, false)[last])
                y+=gammaD*forward(future[i],true,true)[last][chosen]
            }
            loss+=calculateGradients(states[i],[y],moves[i])
        }
        lastLoss=loss/samples
        activationBuffers[0]=[]
        applyOptimizerStep(samples)
        updatesD++
        if (softTau>0) for (let j=0;j<theta.length;j++) targetNet[j]+=softTau*(theta[j]-targetNet[j])
        else if (updatesD%syncPeriod==0) for (let j=0;j<theta.length;j++) targetNet[j]=theta[j]
        lastError=""
        markChanged()
        return true
    }

    function languageOK(alphabet: string,context: number): boolean {
        if (!alphabet || alphabet.length<2 || alphabet.length>96 || context<1 || context>32 || context!=Math.floor(context)) return false
        for (let i=0;i<alphabet.length;i++) if (alphabet.indexOf(alphabet.charAt(i))!=i) return false
        return true
    }

    //% advanced=true
    //% group="Language"
    //% block="AI new character model alphabet $alphabet context $context hidden $width"
    export function characterModel(alphabet: string,context: number,width: number): boolean {
        if (!languageOK(alphabet,context)) return fail("Use 2 to 96 unique characters and context 1 to 32")
        return deepClassifier(""+(alphabet.length*context)+","+width+","+alphabet.length)
    }

    function contextRow(text: string,end: number,alphabet: string,context: number): number[] {
        let row=zeros(inputCount())
        for (let i=0;i<context;i++) {
            let p=end-context+i
            if (p<0) continue
            let token=alphabet.indexOf(text.charAt(p))
            if (token>=0) row[i*alphabet.length+token]=1
        }
        return row
    }

    function languageReady(alphabet: string,context: number): boolean {
        return languageOK(alphabet,context) && outputMode==OutputMode.Classification &&
            outputCount()==alphabet.length && inputCount()==alphabet.length*context
    }

    //% advanced=true
    //% group="Language"
    //% block="AI train characters in $text alphabet $alphabet context $context start $start count $count"
    export function trainText(text: string,alphabet: string,context: number,start: number,count: number): boolean {
        if (!text || !languageReady(alphabet,context) || start<0 || start>=text.length || start!=Math.floor(start) ||
            count<1 || count!=Math.floor(count) || !finite(count)) return fail("Check text, model and training range")
        let end=Math.min(text.length,start+count)
        for (let i=Math.max(0,start-context);i<end;i++)
            if (alphabet.indexOf(text.charAt(i))<0) return fail("Character outside alphabet")
        for (let i=start;i<end;i++) {
            let next=alphabet.indexOf(text.charAt(i))
            if (!trainNumbers(contextRow(text,i,alphabet,context),hot(next,alphabet.length))) return false
        }
        return true
    }

    //% advanced=true
    //% group="Language"
    //% block="AI continue $prompt alphabet $alphabet context $context characters $count temperature $temperature"
    export function generateText(prompt: string,alphabet: string,context: number,count: number,temperature: number): string {
        if (!languageReady(alphabet,context) || count<0 || count>512 || count!=Math.floor(count) ||
            !finite(temperature) || temperature<0) {
            fail("Check language model, count or temperature")
            return ""
        }
        let text=prompt
        for (let i=0;i<count;i++) {
            let scores=forward(contextRow(text,text.length,alphabet,context),true, false)[layers.length-1]
            let chosen=label(scores)
            if (temperature>0) {
                let peak=scores[chosen]
                let total=0
                for (let j=0;j<scores.length;j++) {
                    scores[j]=Math.exp((scores[j]-peak)/temperature)
                    total+=scores[j]
                }
                let r=random01()*total
                for (let j=0;j<scores.length;j++) {
                    r-=scores[j]
                    if (r<0) { chosen=j; break }
                }
            }
            text+=alphabet.charAt(chosen)
        }
        activationBuffers[0]=[]
        lastError=""
        return text
    }

    // =====================================================================
    // SIMPLE BLOCKS
    // You choose the important things: optimizer, learning speed, brain size,
    // and how far a player plans ahead. The fiddly parts are done for you:
    // a learning rate matched to the optimizer, batch size, gradient limits,
    // weight decay, a set of check examples kept aside automatically, early
    // stopping, going back to the best version, adaptive learning rate, and
    // the whole Double DQN loop (memory, exploration, target network) for players.
    // Everything outside this section is under "More" in the toolbox.
    // =====================================================================

    export enum LearningSpeed {
        //% block="careful"
        Careful,
        //% block="normal"
        Normal,
        //% block="fast"
        Fast
    }

    export enum BrainSize {
        //% block="small"
        Small,
        //% block="medium"
        Medium,
        //% block="large"
        Large,
        //% block="huge (too big to save)"
        Huge,
        //% block="giant (slow to learn, too big to save)"
        Giant
    }

    export enum LookAhead {
        //% block="short (rewards now matter most)"
        Short,
        //% block="medium"
        Medium,
        //% block="long (plans far ahead)"
        Long
    }

    let simpleOptimizer = Optimizer.Adam
    let simpleSpeed = LearningSpeed.Normal
    let simpleLookAhead = LookAhead.Medium
    let simplePlayer = false
    let simpleTaught = 0
    let simplePracticing = false
    let showProblems = true
    let lastShown = ""
    const PICTURE_GRID = 6
    const SHARP_GRID = 12

    // Player (reinforcement learning) state.
    let playerState: number[] = []
    let playerAction = -1
    let playerPendingReward = 0
    let playerDecisions = 0
    let playerExploreFor = 3000
    let playerLearning = true
    let playerGameScore = 0
    let playerLastScore = 0
    let playerAverage = 0
    let playerGames = 0

    // ---------------- Helpers ----------------

    // Report a problem in plain words: in the console, and once on screen.
    function simpleFail(message: string): void {
        lastError = message
        console.log("Arcade AI: " + message)
        if (showProblems && message != lastShown) {
            lastShown = message
            control.runInParallel(function () {
                game.showLongText("Arcade AI problem:\n" + message, DialogLayout.Bottom)
            })
        }
    }

    function simpleOk(): void {
        lastError = ""
        lastShown = ""
    }

    function wholeIn(n: number, low: number, high: number): boolean {
        return finite(n) && n == Math.floor(n) && n >= low && n <= high
    }

    function brainReady(): boolean {
        if (!networkReady || outputMode != OutputMode.Classification) {
            simpleFail("Make an AI brain first with 'make AI brain' in 'on start'.")
            return false
        }
        return true
    }

    function playerReady(): boolean {
        if (!networkReady || outputMode != OutputMode.Linear || !capacityD) {
            simpleFail("Make an AI player first with 'make AI player' in 'on start'.")
            return false
        }
        return true
    }

    function inputsOk(values: number[], what: string): boolean {
        if (!values || values.length != inputCount()) {
            simpleFail("This AI needs exactly " + inputCount() + " " + what + " numbers, but it got " +
                (values ? values.length : 0) + ".")
            return false
        }
        for (let v of values) if (!finite(v)) {
            simpleFail("Every " + what + " value must be a number.")
            return false
        }
        return true
    }

    // Learning rates that work well for each optimizer on small networks.
    function baseRate(method: Optimizer): number {
        if (method == Optimizer.SGD) return 0.1
        if (method == Optimizer.Momentum || method == Optimizer.Nesterov) return 0.03
        if (method == Optimizer.RMSProp) return 0.005
        if (method == Optimizer.Lion) return 0.002
        return 0.01 // Adam and AdamW
    }

    function lookAheadValue(): number {
        if (simpleLookAhead == LookAhead.Short) return 0.9
        if (simpleLookAhead == LookAhead.Long) return 0.99
        return 0.97
    }

    // Turn the simple choices into all the detailed training settings.
    function applySimpleSettings(): void {
        if (!networkReady) return
        // Works for expert-built networks too: a linear network with DQN is a player.
        simplePlayer = outputMode == OutputMode.Linear && capacityD > 0
        let rate = baseRate(simpleOptimizer)
        if (simpleSpeed == LearningSpeed.Careful) rate *= 0.3
        else if (simpleSpeed == LearningSpeed.Fast) rate *= 3
        // Reinforcement learning chases moving targets, so it needs smaller steps.
        if (simplePlayer) rate *= 0.3
        simpleApplying = true
        setOptimizer(simpleOptimizer)
        if (!ownDecay) setWeightDecay(simpleOptimizer == Optimizer.AdamW || simpleOptimizer == Optimizer.Lion ? 0.01 : 0)
        if (!ownNorm) setNormLimit(5)
        if (!ownClip) setGradientClip(1)
        if (!ownSchedule) cosineSchedule(0, 0)
        if (!ownAdaptive) {
            if (simplePlayer) disableAdaptiveDescent()
            else {
                // the speed may drop to a third, not lower: a lower floor stalled learning on noisy checks
                configureAdaptiveDescent(rate / 3, Math.min(1, rate * 2))
                enableAdaptiveDescent()
            }
        }
        if (!ownRate) setLearningRate(rate)
        simpleApplying = false
    }

    // Pick layer widths for the chosen size that still fit in the save space.
    function simpleShape(inputs: number, outputs: number, size: BrainSize, player: boolean): string {
        let wide = Math.max(inputs, outputs)
        // Wide enough to learn curved shapes (8 was too few); small stays smaller.
        let least = player ? 16 : (size == BrainSize.Small ? 16 : 32)
        let first = Math.max(least, Math.min(32, 2 * wide))
        if (size == BrainSize.Small) first = Math.max(least, Math.min(16, 2 * wide))
        else if (size == BrainSize.Large) first = Math.max(least * 2, Math.min(64, 4 * wide))
        // huge and giant: wide layers and no limit from the save space
        if (size == BrainSize.Huge) {
            first = Math.max(64, Math.min(512, 8 * wide))
            return inputs + "," + first + "," + first + "," + Math.idiv(first, 2) + "," + outputs
        }
        if (size == BrainSize.Giant) {
            first = Math.max(128, Math.min(1024, 16 * wide))
            return inputs + "," + first + "," + first + "," + Math.idiv(first, 2) + "," + Math.idiv(first, 4) + "," + outputs
        }
        let two = size == BrainSize.Large
        let second = 0
        while (first > 4) {
            second = two ? Math.max(4, Math.idiv(first, 2)) : 0
            let params = two ? first * (inputs + 1) + second * (first + 1) + outputs * (second + 1)
                : first * (inputs + 1) + outputs * (first + 1)
            if (4 + 6 * (two ? 4 : 3) + params <= STORAGE_LIMIT) break
            first--
        }
        return two ? inputs + "," + first + "," + second + "," + outputs : inputs + "," + first + "," + outputs
    }

    function resetPlayer(): void {
        playerState = []
        playerAction = -1
        playerPendingReward = 0
        playerDecisions = 0
        playerGameScore = 0
        playerLastScore = 0
        playerAverage = 0
        playerGames = 0
    }

    function startPlayerMemory(): boolean {
        // Up to 50000 memories for small inputs, fewer for big ones
        let capacity = Math.max(1000, Math.min(50000, Math.floor(2000000 / (2 * inputCount() + 4))))
        if (!enableDQN(capacity, lookAheadValue(), 200)) return false
        if (!ownTau) softTau = 0.01
        return true
    }

    function simpleBuild(inputs: number, outputs: number, size: BrainSize, player: boolean): void {
        simplePracticing = false
        simplePlayer = player
        simpleTaught = 0
        resetPlayer()
        simpleApplying = true
        let built = deepClassifier(simpleShape(inputs, outputs, size, player))
        // huge and giant brains use ReLU: most of their units are 0 at a time, which makes them about twice as fast
        if (built && size >= BrainSize.Huge) setActivation(Activation.ReLU)
        built = built && (!player || startPlayerMemory())
        simpleApplying = false
        if (!built) {
            simpleFail("Could not make the AI. Try a smaller size or fewer inputs.")
            return
        }
        applySimpleSettings()
        simpleOk()
    }

    function simpleBatch(): void {
        if (ownBatch) return
        simpleApplying = true
        setBatchSize(Math.max(4, Math.min(16, Math.floor(trainingInputs.length / 10))))
        simpleApplying = false
    }

    // ---------------- Settings ----------------

    /**
     * Choose how the AI learns. You can use this before or after making the brain.
     * Adam: a great all-rounder, start here.
     * AdamW: like Adam, but keeps the brain simpler so it guesses better on new things.
     * SGD: the classic, slow and steady.
     * Momentum / Nesterov: SGD that builds up speed downhill.
     * RMSProp: good for players and changing goals.
     * Lion: new and light, takes small sure steps.
     * The learning rate and other details are set to match.
     */
    //% blockHidden=true
    //% group="Simple settings" weight=100
    //% block="AI learn using $method"
    //% method.defl=ArcadeAI.Optimizer.Adam
    export function simpleUseOptimizer(method: Optimizer): void {
        if (!wholeIn(method, 0, 6)) { simpleFail("Unknown optimizer."); return }
        simpleOptimizer = method
        applySimpleSettings()
        simpleOk()
    }

    /**
     * How big each learning step is. Careful is slower but steadier.
     * Fast learns quickly but can wobble. Normal suits most games.
     */
    //% blockHidden=true
    //% group="Simple settings" weight=95
    //% block="AI learning speed $speed"
    //% speed.defl=ArcadeAI.LearningSpeed.Normal
    export function simpleLearningSpeed(speed: LearningSpeed): void {
        simpleSpeed = speed
        applySimpleSettings()
    }

    /**
     * The learning rate the AI is using right now. It changes by itself:
     * it goes up while the AI keeps improving and down when it gets worse.
     */
    //% blockHidden=true
    //% group="Simple settings" weight=90
    //% block="AI current learning rate"
    export function simpleCurrentRate(): number {
        return learningRate
    }

    /**
     * Expert blocks under "More" (learning rate, batch size, weight decay, gradient limits,
     * schedule, adaptive descent, soft target update) take over a setting when you use them,
     * and the Simple blocks then leave it alone. This hands every setting back.
     */
    //% blockHidden=true
    //% group="Simple settings" weight=88
    //% block="AI let simple blocks manage all settings"
    export function simpleManageAll(): void {
        ownRate = false
        ownBatch = false
        ownDecay = false
        ownNorm = false
        ownClip = false
        ownSchedule = false
        ownAdaptive = false
        ownTau = false
        if (capacityD > 0 && outputMode == OutputMode.Linear) softTau = 0.01
        applySimpleSettings()
    }

    /**
     * How many settings you have set by hand with expert blocks (0 means Simple manages everything).
     */
    //% blockHidden=true
    //% group="Simple settings" weight=87
    //% block="AI number of hand-set settings"
    export function simpleHandSetCount(): number {
        let n = 0
        if (ownRate) n++
        if (ownBatch) n++
        if (ownDecay) n++
        if (ownNorm) n++
        if (ownClip) n++
        if (ownSchedule) n++
        if (ownAdaptive) n++
        if (ownTau) n++
        return n
    }

    /**
     * The last problem the AI had, in plain words. Empty when everything is fine.
     */
    //% blockHidden=true
    //% group="Simple settings" weight=85
    //% block="AI problem message"
    export function simpleProblem(): string {
        return lastError
    }

    /**
     * Choose whether problems pop up on screen. They always appear in the console.
     */
    //% blockHidden=true
    //% group="Simple settings" weight=80
    //% block="AI show problems on screen $on"
    //% on.shadow="toggleOnOff" on.defl=true
    export function simpleShowProblems(on: boolean): void {
        showProblems = on
    }

    // ---------------- Brain (learning from examples) ----------------

    /**
     * Make a new AI brain that learns from examples you give it.
     * @param inputs how many numbers you give it each time, eg: 2
     * @param choices how many answers it can pick from (at least 2), eg: 2
     * @param size bigger brains can learn harder things but need more examples
     */
    //% blockHidden=true
    //% group="Simple brain" weight=100
    //% block="make AI brain with $inputs inputs and $choices choices || size $size"
    //% inputs.defl=2 choices.defl=2 inputs.min=1 inputs.max=4096 choices.min=2 choices.max=64
    //% size.defl=ArcadeAI.BrainSize.Medium
    export function simpleMakeBrain(inputs: number, choices: number, size: BrainSize = BrainSize.Medium): void {
        if (!wholeIn(inputs, 1, 4096)) { simpleFail("Inputs must be a whole number from 1 to 4096."); return }
        if (!wholeIn(choices, 2, 64)) { simpleFail("Choices must be a whole number from 2 to 64. For yes/no, use 2."); return }
        simpleBuild(inputs, choices, size, false)
    }

    /**
     * Give the brain one example: these inputs should give this choice (counted from 0).
     * Every 5th example is kept aside to check the brain fairly, on examples it never practiced.
     */
    //% blockHidden=true
    //% group="Simple brain" weight=95
    //% block="teach AI: inputs $values mean choice $choice"
    //% values.shadow="lists_create_with" values.defl="math_number"
    export function simpleTeach(values: number[], choice: number): void {
        if (!brainReady() || !inputsOk(values, "input")) return
        if (!wholeIn(choice, 0, outputCount() - 1)) {
            simpleFail("The choice must be a whole number from 0 to " + (outputCount() - 1) + ". Choices start at 0.")
            return
        }
        simpleTaught++
        let check = simpleTaught % 5 == 0 && trainingInputs.length >= 8
        let inputs = check ? validationInputs : trainingInputs
        let targets = check ? validationTargets : trainingTargets
        if (inputs.length >= MAX_EXAMPLES) { simpleFail("The AI already has " + MAX_EXAMPLES + " examples. That is the most it can keep."); return }
        inputs.push(cloneNumbers(values))
        targets.push(hot(choice, outputCount()))
        if (check) clearBestWeights()
        else if (epochs > 0 || trainingOrder.length > 0) restartProgress()
        simpleOk()
    }

    /**
     * Let the brain study its examples. It stops early when it stops getting better
     * on the check examples, and goes back to its best version. The game waits until it is done.
     * @param rounds the most times to study every example, eg: 100
     */
    //% blockHidden=true
    //% group="Simple brain" weight=90
    //% block="AI practice up to $rounds rounds"
    //% rounds.defl=100 rounds.min=1 rounds.max=1000
    export function simplePractice(rounds: number): void {
        if (!brainReady()) return
        if (!trainingInputs.length) { simpleFail("Teach the AI some examples before it practices."); return }
        if (!wholeIn(rounds, 1, 1000)) { simpleFail("Rounds must be a whole number from 1 to 1000."); return }
        simpleBatch()
        let checking = validationInputs.length > 0
        let patience = Math.max(10, Math.floor(rounds / 4))
        let noProgress = 0
        for (let r = 0; r < rounds; r++) {
            trainSlice(trainingInputs.length)
            if (!checking) continue
            let had = bestModelReady
            let before = bestScore
            evaluateValidation()
            noProgress = !had || validationLossValue < before ? 0 : noProgress + 1
            if (noProgress >= patience) break
        }
        if (checking) restoreBestWeights()
        simpleOk()
    }

    /**
     * Practice a little every frame while the game runs, so it never freezes.
     * When you turn it off, the brain goes back to its best version.
     */
    //% blockHidden=true
    //% group="Simple brain" weight=85
    //% block="AI keep practicing while the game runs $on"
    //% on.shadow="toggleOnOff" on.defl=true
    export function simpleKeepPracticing(on: boolean): void {
        if (on) {
            if (!brainReady()) return
            simpleBatch()
        } else if (simplePracticing && validationInputs.length && bestModelReady) {
            restoreBestWeights()
        }
        simplePracticing = on
    }

    /**
     * Ask the brain which choice it thinks is right. Gives -1 if something is wrong.
     */
    //% blockHidden=true
    //% group="Simple brain" weight=80
    //% block="AI best guess for inputs $values"
    //% values.shadow="lists_create_with" values.defl="math_number"
    export function simpleGuess(values: number[]): number {
        if (!brainReady() || !inputsOk(values, "input")) return -1
        let answer = predictNumbers(values)
        simpleOk()
        return label(answer)
    }

    /**
     * How sure the brain is about its best guess, from 0 to 100.
     */
    //% blockHidden=true
    //% group="Simple brain" weight=75
    //% block="how sure the AI is (0 to 100) about inputs $values"
    //% values.shadow="lists_create_with" values.defl="math_number"
    export function simpleSure(values: number[]): number {
        if (!brainReady() || !inputsOk(values, "input")) return 0
        let answer = predictNumbers(values)
        simpleOk()
        return Math.round(answer[label(answer)] * 100)
    }

    /**
     * Percent right on the check examples it never practiced on. This is the fair score.
     * Until there are enough examples for a check set, it uses the practice examples.
     */
    //% blockHidden=true
    //% group="Simple brain" weight=70
    //% block="AI score (percent right on new examples)"
    export function simpleScore(): number {
        if (!networkReady || outputMode != OutputMode.Classification) return 0
        let inputs = validationInputs.length ? validationInputs : trainingInputs
        let targets = validationInputs.length ? validationTargets : trainingTargets
        if (!inputs.length) return 0
        let result = evaluateDataset(inputs, targets)
        activationBuffers[0] = []
        return Math.round(result[1])
    }

    /**
     * Percent right on the examples it practiced. If this is high but the
     * normal score is low, the brain memorized instead of learning:
     * teach more varied examples or choose a smaller brain.
     */
    //% blockHidden=true
    //% group="Simple brain" weight=68
    //% block="AI practice score (percent right on practiced examples)"
    export function simplePracticeScore(): number {
        if (!networkReady || outputMode != OutputMode.Classification || !trainingInputs.length) return 0
        let result = evaluateDataset(trainingInputs, trainingTargets)
        activationBuffers[0] = []
        return Math.round(result[1])
    }

    /**
     * How many examples the brain has, practice and check examples together.
     */
    //% blockHidden=true
    //% group="Simple brain" weight=66
    //% block="AI number of examples"
    export function simpleExampleCount(): number {
        return trainingInputs.length + validationInputs.length
    }

    /**
     * Forget every example, but keep what the brain has learned.
     */
    //% blockHidden=true
    //% group="Simple brain" weight=64
    //% block="AI forget all examples"
    export function simpleForgetExamples(): void {
        simplePracticing = false
        simpleTaught = 0
        clearAllDatasets()
    }

    // ---------------- Pictures ----------------

    function pictureReady(): boolean {
        if (!brainReady()) return false
        if (inputCount() != spriteFeatureCount(PICTURE_GRID, true) && inputCount() != spriteFeatureCount(SHARP_GRID, true)) {
            simpleFail("This brain is for numbers. Use 'make AI brain that tells apart pictures' first.")
            return false
        }
        return true
    }

    function pictureInputs(picture: Image): number[] {
        if (!picture) { simpleFail("No picture was given."); return [] }
        let x = spriteFeatures(picture, inputCount() == spriteFeatureCount(SHARP_GRID, true) ? SHARP_GRID : PICTURE_GRID, 0, true)
        if (!x.length) simpleFail("The picture is empty. Draw something in it first.")
        return x
    }

    /**
     * Make a brain that learns to tell kinds of pictures apart, like ghosts and coins.
     * Then teach it pictures and use "AI practice".
     * @param kinds how many kinds of pictures, eg: 2
     */
    //% blockHidden=true
    //% group="Simple pictures" weight=100
    //% block="make AI brain that tells apart $kinds kinds of pictures || size $size"
    //% kinds.defl=2 kinds.min=2 kinds.max=16
    //% size.defl=ArcadeAI.BrainSize.Medium
    export function simpleMakePictureBrain(kinds: number, size: BrainSize = BrainSize.Medium): void {
        if (!wholeIn(kinds, 2, 16)) { simpleFail("Kinds must be a whole number from 2 to 16."); return }
        // huge and giant brains look at the picture in more detail (12x12 instead of 6x6)
        simpleBuild(spriteFeatureCount(size >= BrainSize.Huge ? SHARP_GRID : PICTURE_GRID, true), kinds, size, false)
    }

    /**
     * Show the brain a picture and say which kind it is (counted from 0).
     */
    //% blockHidden=true
    //% group="Simple pictures" weight=95
    //% block="teach AI: picture $picture is kind $kind"
    //% picture.shadow=screen_image_picker
    export function simpleTeachPicture(picture: Image, kind: number): void {
        if (!pictureReady()) return
        let x = pictureInputs(picture)
        if (x.length) simpleTeach(x, kind)
    }

    /**
     * Ask which kind of picture this is. Gives -1 if the brain is less than
     * half sure, or if something is wrong.
     */
    //% blockHidden=true
    //% group="Simple pictures" weight=90
    //% block="AI guess kind of picture $picture"
    //% picture.shadow=screen_image_picker
    export function simpleGuessPicture(picture: Image): number {
        if (!pictureReady()) return -1
        let x = pictureInputs(picture)
        if (!x.length) return -1
        let answer = predictNumbers(x)
        let kind = label(answer)
        simpleOk()
        return answer[kind] >= 0.5 ? kind : -1
    }

    /**
     * How sure the brain is about a picture, from 0 to 100.
     */
    //% blockHidden=true
    //% group="Simple pictures" weight=85
    //% block="how sure the AI is (0 to 100) about picture $picture"
    //% picture.shadow=screen_image_picker
    export function simpleSurePicture(picture: Image): number {
        if (!pictureReady()) return 0
        let x = pictureInputs(picture)
        if (!x.length) return 0
        let answer = predictNumbers(x)
        simpleOk()
        return Math.round(answer[label(answer)] * 100)
    }

    // ---------------- Player (reinforcement learning) ----------------

    // Exploration starts at 100% random moves and falls to 5%.
    function exploration(): number {
        if (!playerLearning) return 0
        return 1 - 0.95 * Math.min(1, playerDecisions / playerExploreFor)
    }

    function playerTrain(samples: number): void {
        if (playerLearning && transitionCount() >= 32) trainDQN(samples)
    }

    /**
     * Make an AI player that learns by playing, from rewards you give it.
     * Each turn: give it what it sees, it picks an action, then reward it.
     * @param inputs how many numbers describe what the player sees, eg: 4
     * @param actions how many different things it can do, eg: 3
     * @param size bigger players can learn harder games but learn slower
     */
    //% blockHidden=true
    //% group="Simple player" weight=100
    //% block="make AI player that sees $inputs numbers and has $actions actions || size $size"
    //% inputs.defl=4 actions.defl=3 inputs.min=1 inputs.max=256 actions.min=2 actions.max=32
    //% size.defl=ArcadeAI.BrainSize.Medium
    export function simpleMakePlayer(inputs: number, actions: number, size: BrainSize = BrainSize.Medium): void {
        if (!wholeIn(inputs, 1, 256)) { simpleFail("What the player sees must be a whole number of values from 1 to 256."); return }
        if (!wholeIn(actions, 2, 32)) { simpleFail("Actions must be a whole number from 2 to 32."); return }
        simpleBuild(inputs, actions, size, true)
    }

    /**
     * Give the player what it sees now, and get back the action it picks (counted from 0).
     * It learns from the last turn at the same time.
     * Tip: keep each value roughly between -1 and 1, for example divide distances by the screen width.
     */
    //% blockHidden=true
    //% group="Simple player" weight=95
    //% block="AI player choose action seeing $state"
    //% state.shadow="lists_create_with" state.defl="math_number"
    export function simplePlayerChoose(state: number[]): number {
        if (!playerReady() || !inputsOk(state, "seen")) return -1
        if (playerLearning && playerAction >= 0) {
            rememberTransition(playerState, playerAction, playerPendingReward, state, false)
            playerTrain(16)
        }
        let action = deepAction(state, exploration())
        playerState = cloneNumbers(state)
        playerAction = action
        playerPendingReward = 0
        playerDecisions++
        simpleOk()
        return action
    }

    /**
     * Reward the player for what just happened. Use positive numbers for good things
     * and negative numbers for bad things. Rewards between -1 and 1 work best.
     */
    //% blockHidden=true
    //% group="Simple player" weight=90
    //% block="AI player reward $amount"
    //% amount.defl=1
    export function simplePlayerReward(amount: number): void {
        if (!playerReady()) return
        if (!finite(amount)) { simpleFail("The reward must be a number."); return }
        playerPendingReward += amount
        playerGameScore += amount
    }

    /**
     * Tell the player the game (or round) is over, so it learns how it ended.
     */
    //% blockHidden=true
    //% group="Simple player" weight=85
    //% block="AI player game over"
    export function simplePlayerGameOver(): void {
        if (!playerReady()) return
        if (playerLearning && playerAction >= 0) {
            rememberTransition(playerState, playerAction, playerPendingReward, [], true)
            playerTrain(32)
        }
        playerState = []
        playerAction = -1
        playerPendingReward = 0
        playerLastScore = playerGameScore
        playerAverage = playerGames == 0 ? playerGameScore : 0.9 * playerAverage + 0.1 * playerGameScore
        playerGames++
        playerGameScore = 0
    }

    /**
     * How far ahead the player thinks. Short: it grabs rewards right away.
     * Long: it will accept a small loss now to win a big reward later.
     */
    //% blockHidden=true
    //% group="Simple player" weight=80
    //% block="AI player looks ahead $level"
    //% level.defl=ArcadeAI.LookAhead.Medium
    export function simplePlayerLookAhead(level: LookAhead): void {
        simpleLookAhead = level
        gammaD = lookAheadValue()
    }

    /**
     * How long the player tries random moves to discover what works.
     * It starts fully random and slowly trusts what it learned, until only 5% of moves are random.
     * @param decisions how many decisions to spend exploring, eg: 3000
     */
    //% blockHidden=true
    //% group="Simple player" weight=75
    //% block="AI player explores for $decisions decisions"
    //% decisions.defl=3000 decisions.min=1
    export function simplePlayerExploreFor(decisions: number): void {
        if (!wholeIn(decisions, 1, 1000000)) { simpleFail("Decisions must be a whole number of at least 1."); return }
        playerExploreFor = decisions
    }

    /**
     * Turn off to show what the player has learned: no random moves, no more learning.
     */
    //% blockHidden=true
    //% group="Simple player" weight=70
    //% block="AI player keep learning $on"
    //% on.shadow="toggleOnOff" on.defl=true
    export function simplePlayerKeepLearning(on: boolean): void {
        playerLearning = on
    }

    /**
     * Percent of moves that are random right now, from 100 down to 5.
     */
    //% blockHidden=true
    //% group="Simple player" weight=65
    //% block="AI player exploring (percent)"
    export function simplePlayerExploring(): number {
        return Math.round(exploration() * 100)
    }

    /**
     * Total reward the player got in its last game.
     */
    //% blockHidden=true
    //% group="Simple player" weight=60
    //% block="AI player last game score"
    export function simplePlayerLastScore(): number {
        return playerLastScore
    }

    /**
     * Average reward over recent games. If this goes up, the player is learning.
     */
    //% blockHidden=true
    //% group="Simple player" weight=55
    //% block="AI player average game score"
    export function simplePlayerAverageScore(): number {
        return playerAverage
    }

    /**
     * How many games the player has finished.
     */
    //% blockHidden=true
    //% group="Simple player" weight=50
    //% block="AI player games played"
    export function simplePlayerGames(): number {
        return playerGames
    }

    // ---------------- Saving ----------------

    /**
     * Save the brain or player so it remembers what it learned next time.
     */
    //% blockHidden=true
    //% group="Easy AI" weight=60
    //% block="save what the AI learned"
    export function simpleSave(): void {
        if (!networkReady) { simpleFail("There is no AI to save yet."); return }
        if (!autoSave()) simpleFail("Could not save. Try a smaller brain size.")
        else simpleOk()
    }

    /**
     * True if an AI was saved before.
     */
    //% blockHidden=true
    //% group="Easy AI" weight=59
    //% block="AI has learned before"
    export function simpleHasSaved(): boolean {
        return settings.exists(storageKey)
    }

    /**
     * Load the AI that was saved before. A loaded player starts with
     * little exploring, because it has already learned.
     */
    //% blockHidden=true
    //% group="Easy AI" weight=58
    //% block="load what the AI learned"
    export function simpleLoad(): void {
        if (!settings.exists(storageKey)) { simpleFail("There is no saved AI yet. Use 'save AI' first."); return }
        simplePracticing = false
        simpleTaught = 0
        if (!loadAI()) { simpleFail("The saved AI could not be loaded. It may be damaged, so make a new one."); return }
        simplePlayer = outputMode == OutputMode.Linear && outputCount() >= 2
        resetPlayer()
        if (simplePlayer) {
            simpleApplying = true
            let ready = startPlayerMemory()
            simpleApplying = false
            if (!ready) { simpleFail("The saved AI could not be set up as a player."); return }
            playerDecisions = playerExploreFor
        }
        applySimpleSettings()
        simpleOk()
    }

    // ---- generated: everything one AI owns (see MANY AIS) ----
    class AISlot {
        name: string
        hidden: Activation
        outputMode: OutputMode
        decay: number
        normLimit: number
        trainingOrder: number[]
        cursor: number
        epochLoss: number
        epochs: number
        stale: number
        logit: number[]
        logNorm: number
        trueHits: number[]
        actual: number[]
        predicted: number[]
        first: number[]
        second: number[]
        theta: number[]
        best: number[]
        grad: number[]
        offset: number[]
        scheduleSteps: number
        warmSteps: number
        scheduleStep: number
        currentRate: number
        targetNet: number[]
        states: number[][]
        future: number[][]
        moves: number[]
        rewards: number[]
        terminals: boolean[]
        writeAt: number
        capacityD: number
        syncPeriod: number
        updatesD: number
        gammaD: number
        softTau: number
        ownRate: boolean
        ownBatch: boolean
        ownDecay: boolean
        ownNorm: boolean
        ownClip: boolean
        ownSchedule: boolean
        ownAdaptive: boolean
        ownTau: boolean
        totalParameters: number
        layers: number[]
        learningRate: number
        networkReady: boolean
        batchSize: number
        batchCount: number
        lastLoss: number
        optimizer: Optimizer
        momentum: number
        beta1: number
        beta2: number
        optimizerEpsilon: number
        gradientClip: number
        optimizerStepCount: number
        lastGradientMagnitude: number
        bestScore: number
        bestModelReady: boolean
        adaptiveEnabled: boolean
        adaptiveMinRate: number
        adaptiveMaxRate: number
        adaptiveIncrease: number
        adaptiveDecrease: number
        adaptivePatience: number
        adaptiveCooldown: number
        adaptiveBadChecks: number
        adaptiveCooldownLeft: number
        adaptiveBestLoss: number
        adaptiveLastStep: number
        adaptiveImprovements: number
        adaptiveRegressions: number
        adaptiveRollbacks: number
        activationBuffers: number[][]
        deltaBuffers: number[][]
        trainingInputs: number[][]
        trainingTargets: number[][]
        validationInputs: number[][]
        validationTargets: number[][]
        testInputs: number[][]
        testTargets: number[][]
        validationAccuracyPercent: number
        testAccuracyPercent: number
        validationLossValue: number
        testLossValue: number
        dirty: boolean
        storageKey: string
        replayInputs: number[][]
        replayTargets: number[][]
        replayCapacity: number
        activeActions: number[]
        qStates: string[]
        qValues: number[][]
        simpleOptimizer: Optimizer
        simpleSpeed: LearningSpeed
        simpleLookAhead: LookAhead
        simplePlayer: boolean
        simpleTaught: number
        simplePracticing: boolean
        playerState: number[]
        playerAction: number
        playerPendingReward: number
        playerDecisions: number
        playerExploreFor: number
        playerLearning: boolean
        playerGameScore: number
        playerLastScore: number
        playerAverage: number
        playerGames: number
        kidAi: Sprite
        kidTarget: Sprite
        kidChase: boolean
        kidLastDist: number
        kidSteps: number
        easyInputs: number[][]
        easyPics: Image[]
        easyAnswers: number[]
        easyPictures: boolean
        easyBurstDone: boolean
        lastSure: number
        constructor(name: string) {
            this.name = name
        }
    }

    function captureState(s: AISlot): void {
        s.hidden = hidden
        s.outputMode = outputMode
        s.decay = decay
        s.normLimit = normLimit
        s.trainingOrder = trainingOrder
        s.cursor = cursor
        s.epochLoss = epochLoss
        s.epochs = epochs
        s.stale = stale
        s.logit = logit
        s.logNorm = logNorm
        s.trueHits = trueHits
        s.actual = actual
        s.predicted = predicted
        s.first = first
        s.second = second
        s.theta = theta
        s.best = best
        s.grad = grad
        s.offset = offset
        s.scheduleSteps = scheduleSteps
        s.warmSteps = warmSteps
        s.scheduleStep = scheduleStep
        s.currentRate = currentRate
        s.targetNet = targetNet
        s.states = states
        s.future = future
        s.moves = moves
        s.rewards = rewards
        s.terminals = terminals
        s.writeAt = writeAt
        s.capacityD = capacityD
        s.syncPeriod = syncPeriod
        s.updatesD = updatesD
        s.gammaD = gammaD
        s.softTau = softTau
        s.ownRate = ownRate
        s.ownBatch = ownBatch
        s.ownDecay = ownDecay
        s.ownNorm = ownNorm
        s.ownClip = ownClip
        s.ownSchedule = ownSchedule
        s.ownAdaptive = ownAdaptive
        s.ownTau = ownTau
        s.totalParameters = totalParameters
        s.layers = layers
        s.learningRate = learningRate
        s.networkReady = networkReady
        s.batchSize = batchSize
        s.batchCount = batchCount
        s.lastLoss = lastLoss
        s.optimizer = optimizer
        s.momentum = momentum
        s.beta1 = beta1
        s.beta2 = beta2
        s.optimizerEpsilon = optimizerEpsilon
        s.gradientClip = gradientClip
        s.optimizerStepCount = optimizerStepCount
        s.lastGradientMagnitude = lastGradientMagnitude
        s.bestScore = bestScore
        s.bestModelReady = bestModelReady
        s.adaptiveEnabled = adaptiveEnabled
        s.adaptiveMinRate = adaptiveMinRate
        s.adaptiveMaxRate = adaptiveMaxRate
        s.adaptiveIncrease = adaptiveIncrease
        s.adaptiveDecrease = adaptiveDecrease
        s.adaptivePatience = adaptivePatience
        s.adaptiveCooldown = adaptiveCooldown
        s.adaptiveBadChecks = adaptiveBadChecks
        s.adaptiveCooldownLeft = adaptiveCooldownLeft
        s.adaptiveBestLoss = adaptiveBestLoss
        s.adaptiveLastStep = adaptiveLastStep
        s.adaptiveImprovements = adaptiveImprovements
        s.adaptiveRegressions = adaptiveRegressions
        s.adaptiveRollbacks = adaptiveRollbacks
        s.activationBuffers = activationBuffers
        s.deltaBuffers = deltaBuffers
        s.trainingInputs = trainingInputs
        s.trainingTargets = trainingTargets
        s.validationInputs = validationInputs
        s.validationTargets = validationTargets
        s.testInputs = testInputs
        s.testTargets = testTargets
        s.validationAccuracyPercent = validationAccuracyPercent
        s.testAccuracyPercent = testAccuracyPercent
        s.validationLossValue = validationLossValue
        s.testLossValue = testLossValue
        s.dirty = dirty
        s.storageKey = storageKey
        s.replayInputs = replayInputs
        s.replayTargets = replayTargets
        s.replayCapacity = replayCapacity
        s.activeActions = activeActions
        s.qStates = qStates
        s.qValues = qValues
        s.simpleOptimizer = simpleOptimizer
        s.simpleSpeed = simpleSpeed
        s.simpleLookAhead = simpleLookAhead
        s.simplePlayer = simplePlayer
        s.simpleTaught = simpleTaught
        s.simplePracticing = simplePracticing
        s.playerState = playerState
        s.playerAction = playerAction
        s.playerPendingReward = playerPendingReward
        s.playerDecisions = playerDecisions
        s.playerExploreFor = playerExploreFor
        s.playerLearning = playerLearning
        s.playerGameScore = playerGameScore
        s.playerLastScore = playerLastScore
        s.playerAverage = playerAverage
        s.playerGames = playerGames
        s.kidAi = kidAi
        s.kidTarget = kidTarget
        s.kidChase = kidChase
        s.kidLastDist = kidLastDist
        s.kidSteps = kidSteps
        s.easyInputs = easyInputs
        s.easyPics = easyPics
        s.easyAnswers = easyAnswers
        s.easyPictures = easyPictures
        s.easyBurstDone = easyBurstDone
        s.lastSure = lastSure
    }

    function restoreState(s: AISlot): void {
        hidden = s.hidden
        outputMode = s.outputMode
        decay = s.decay
        normLimit = s.normLimit
        trainingOrder = s.trainingOrder
        cursor = s.cursor
        epochLoss = s.epochLoss
        epochs = s.epochs
        stale = s.stale
        logit = s.logit
        logNorm = s.logNorm
        trueHits = s.trueHits
        actual = s.actual
        predicted = s.predicted
        first = s.first
        second = s.second
        theta = s.theta
        best = s.best
        grad = s.grad
        offset = s.offset
        scheduleSteps = s.scheduleSteps
        warmSteps = s.warmSteps
        scheduleStep = s.scheduleStep
        currentRate = s.currentRate
        targetNet = s.targetNet
        states = s.states
        future = s.future
        moves = s.moves
        rewards = s.rewards
        terminals = s.terminals
        writeAt = s.writeAt
        capacityD = s.capacityD
        syncPeriod = s.syncPeriod
        updatesD = s.updatesD
        gammaD = s.gammaD
        softTau = s.softTau
        ownRate = s.ownRate
        ownBatch = s.ownBatch
        ownDecay = s.ownDecay
        ownNorm = s.ownNorm
        ownClip = s.ownClip
        ownSchedule = s.ownSchedule
        ownAdaptive = s.ownAdaptive
        ownTau = s.ownTau
        totalParameters = s.totalParameters
        layers = s.layers
        learningRate = s.learningRate
        networkReady = s.networkReady
        batchSize = s.batchSize
        batchCount = s.batchCount
        lastLoss = s.lastLoss
        optimizer = s.optimizer
        momentum = s.momentum
        beta1 = s.beta1
        beta2 = s.beta2
        optimizerEpsilon = s.optimizerEpsilon
        gradientClip = s.gradientClip
        optimizerStepCount = s.optimizerStepCount
        lastGradientMagnitude = s.lastGradientMagnitude
        bestScore = s.bestScore
        bestModelReady = s.bestModelReady
        adaptiveEnabled = s.adaptiveEnabled
        adaptiveMinRate = s.adaptiveMinRate
        adaptiveMaxRate = s.adaptiveMaxRate
        adaptiveIncrease = s.adaptiveIncrease
        adaptiveDecrease = s.adaptiveDecrease
        adaptivePatience = s.adaptivePatience
        adaptiveCooldown = s.adaptiveCooldown
        adaptiveBadChecks = s.adaptiveBadChecks
        adaptiveCooldownLeft = s.adaptiveCooldownLeft
        adaptiveBestLoss = s.adaptiveBestLoss
        adaptiveLastStep = s.adaptiveLastStep
        adaptiveImprovements = s.adaptiveImprovements
        adaptiveRegressions = s.adaptiveRegressions
        adaptiveRollbacks = s.adaptiveRollbacks
        activationBuffers = s.activationBuffers
        deltaBuffers = s.deltaBuffers
        trainingInputs = s.trainingInputs
        trainingTargets = s.trainingTargets
        validationInputs = s.validationInputs
        validationTargets = s.validationTargets
        testInputs = s.testInputs
        testTargets = s.testTargets
        validationAccuracyPercent = s.validationAccuracyPercent
        testAccuracyPercent = s.testAccuracyPercent
        validationLossValue = s.validationLossValue
        testLossValue = s.testLossValue
        dirty = s.dirty
        storageKey = s.storageKey
        replayInputs = s.replayInputs
        replayTargets = s.replayTargets
        replayCapacity = s.replayCapacity
        activeActions = s.activeActions
        qStates = s.qStates
        qValues = s.qValues
        simpleOptimizer = s.simpleOptimizer
        simpleSpeed = s.simpleSpeed
        simpleLookAhead = s.simpleLookAhead
        simplePlayer = s.simplePlayer
        simpleTaught = s.simpleTaught
        simplePracticing = s.simplePracticing
        playerState = s.playerState
        playerAction = s.playerAction
        playerPendingReward = s.playerPendingReward
        playerDecisions = s.playerDecisions
        playerExploreFor = s.playerExploreFor
        playerLearning = s.playerLearning
        playerGameScore = s.playerGameScore
        playerLastScore = s.playerLastScore
        playerAverage = s.playerAverage
        playerGames = s.playerGames
        kidAi = s.kidAi
        kidTarget = s.kidTarget
        kidChase = s.kidChase
        kidLastDist = s.kidLastDist
        kidSteps = s.kidSteps
        easyInputs = s.easyInputs
        easyPics = s.easyPics
        easyAnswers = s.easyAnswers
        easyPictures = s.easyPictures
        easyBurstDone = s.easyBurstDone
        lastSure = s.lastSure
    }

    // An AI with nothing learned: every value as it is when the game starts
    function resetState(): void {
        hidden = Activation.Sigmoid
        outputMode = OutputMode.Sigmoid
        decay = 0
        normLimit = 0
        trainingOrder = []
        cursor = 0
        epochLoss = 0
        epochs = 0
        stale = 0
        logit = []
        logNorm = 0
        trueHits = []
        actual = []
        predicted = []
        first = []
        second = []
        theta = []
        best = []
        grad = []
        offset = []
        scheduleSteps = 0
        warmSteps = 0
        scheduleStep = 0
        currentRate = 0
        targetNet = []
        states = []
        future = []
        moves = []
        rewards = []
        terminals = []
        writeAt = 0
        capacityD = 0
        syncPeriod = 0
        updatesD = 0
        gammaD = 0.99
        softTau = 0
        ownRate = false
        ownBatch = false
        ownDecay = false
        ownNorm = false
        ownClip = false
        ownSchedule = false
        ownAdaptive = false
        ownTau = false
        totalParameters = 0
        layers = []
        learningRate = 0.1
        networkReady = false
        batchSize = 8
        batchCount = 0
        lastLoss = 0
        optimizer = Optimizer.Adam
        momentum = 0.85
        beta1 = 0.9
        beta2 = 0.999
        optimizerEpsilon = 0.000001
        gradientClip = 1
        optimizerStepCount = 0
        lastGradientMagnitude = 0
        bestScore = 999999999
        bestModelReady = false
        adaptiveEnabled = false
        adaptiveMinRate = 0.00001
        adaptiveMaxRate = 0.01
        adaptiveIncrease = 1.04
        adaptiveDecrease = 0.65
        adaptivePatience = 3
        adaptiveCooldown = 2
        adaptiveBadChecks = 0
        adaptiveCooldownLeft = 0
        adaptiveBestLoss = 999999999
        adaptiveLastStep = -1
        adaptiveImprovements = 0
        adaptiveRegressions = 0
        adaptiveRollbacks = 0
        activationBuffers = []
        deltaBuffers = []
        trainingInputs = []
        trainingTargets = []
        validationInputs = []
        validationTargets = []
        testInputs = []
        testTargets = []
        validationAccuracyPercent = 0
        testAccuracyPercent = 0
        validationLossValue = 0
        testLossValue = 0
        dirty = false
        storageKey = "ArcadeAI.Network"
        replayInputs = []
        replayTargets = []
        replayCapacity = 100
        activeActions = []
        qStates = []
        qValues = []
        simpleOptimizer = Optimizer.Adam
        simpleSpeed = LearningSpeed.Normal
        simpleLookAhead = LookAhead.Medium
        simplePlayer = false
        simpleTaught = 0
        simplePracticing = false
        playerState = []
        playerAction = -1
        playerPendingReward = 0
        playerDecisions = 0
        playerExploreFor = 3000
        playerLearning = true
        playerGameScore = 0
        playerLastScore = 0
        playerAverage = 0
        playerGames = 0
        kidAi = null
        kidTarget = null
        kidChase = true
        kidLastDist = -1
        kidSteps = 0
        easyInputs = []
        easyPics = []
        easyAnswers = []
        easyPictures = false
        easyBurstDone = false
        lastSure = 0
    }

    // =====================================================================
    // MANY AIS
    // Every AI has its own brain, examples, settings and player. All the
    // other blocks work on the AI in use; "use AI named" switches.
    // =====================================================================

    let slots: AISlot[] = []
    let currentSlot: AISlot = null

    function ensureSlots(): void {
        if (currentSlot) return
        currentSlot = new AISlot("main")
        slots.push(currentSlot)
    }

    function findSlot(name: string): AISlot {
        ensureSlots()
        for (const s of slots) if (s.name == name) return s
        return null
    }

    function switchTo(s: AISlot): void {
        ensureSlots()
        if (!s || s == currentSlot) return
        captureState(currentSlot)
        restoreState(s)
        currentSlot = s
        previousInput = ""
    }

    // Makes a new AI with nothing learned yet, and uses it
    function newSlot(name: string): AISlot {
        ensureSlots()
        captureState(currentSlot)
        resetState()
        const s = new AISlot(name)
        slots.push(s)
        currentSlot = s
        previousInput = ""
        storageKey = ("ArcadeAI." + name).substr(0, 45)
        captureState(s)
        return s
    }


    /**
     * Use the AI with this name; the blocks after this one teach, ask and
     * train it. A new name makes a new AI. The first AI is called "main".
     */
    //% group="Many AIs" weight=100
    //% block="use AI named $name"
    //% name.defl="enemy"
    export function useAI(name: string): void {
        if (!name) { simpleFail("Give the AI a name."); return }
        const s = findSlot(name)
        if (s) switchTo(s)
        else newSlot(name)
        simpleOk()
    }

    /** The name of the AI in use. */
    //% group="Many AIs" weight=99
    //% block="name of AI in use"
    export function aiName(): string {
        ensureSlots()
        return currentSlot.name
    }

    /** Forget an AI and everything it learned. "main" is made empty instead. */
    //% group="Many AIs" weight=98
    //% block="forget AI named $name"
    //% name.defl="enemy"
    export function forgetAI(name: string): void {
        const s = findSlot(name)
        if (!s) return
        if (s.name == "main") {
            const home = currentSlot
            switchTo(s)
            resetState()
            captureState(s)
            switchTo(home == s ? s : home)
            if (home == s) restoreState(s)
            return
        }
        if (s == currentSlot) switchTo(slots[0])
        slots.removeElement(s)
    }

    /** How many AIs there are. */
    //% group="Many AIs" weight=97
    //% block="number of AIs"
    export function aiCount(): number {
        ensureSlots()
        return slots.length
    }

    // =====================================================================
    // TEAMS (ENSEMBLES)
    // Several brains of different sizes. Each one learns from its own random
    // sample of the examples (bagging), then they vote. A team makes fewer
    // mistakes than one brain, and is more honest about how sure it is.
    // =====================================================================

    let nextTeam = 1

    /** A team of brains that vote together. */
    //% blockNamespace=ArcadeAI
    export class AITeam {
        _members: AISlot[]
        _inputs: number[][]
        _answers: number[]
        _trained: boolean
        _sure: number

        constructor(size: number) {
            this._members = []
            this._inputs = []
            this._answers = []
            this._trained = false
            this._sure = 0
            ensureSlots()
            const home = currentSlot
            const id = nextTeam++
            for (let i = 0; i < size; i++) this._members.push(newSlot("team" + id + "." + i))
            switchTo(home)
        }

        /** Show the team an example: these numbers have this answer (0, 1, 2...). */
        //% block="$this(team) learn $values is answer $answer"
        //% values.shadow="lists_create_with" values.defl="math_number"
        //% group="Teams and forests" weight=90
        learn(values: number[], answer: number): void {
            if (!values || !values.length) { simpleFail("Give the team at least one number."); return }
            if (this._inputs.length && values.length != this._inputs[0].length) {
                simpleFail("Always give the team the same amount of numbers.")
                return
            }
            if (!wholeIn(answer, 0, 63)) { simpleFail("The answer must be a whole number from 0 to 63."); return }
            for (const v of values) if (!finite(v)) { simpleFail("Every value must be a number."); return }
            if (this._inputs.length >= MAX_EXAMPLES) { simpleFail("The team already knows " + MAX_EXAMPLES + " examples."); return }
            this._inputs.push(cloneNumbers(values))
            this._answers.push(answer)
            this._trained = false
        }

        /** Show the team a picture and its answer. */
        //% block="$this(team) learn picture $picture is answer $answer"
        //% picture.shadow=screen_image_picker
        //% group="Teams and forests" weight=89
        learnPicture(picture: Image, answer: number): void {
            const x = picture ? spriteFeatures(picture, PICTURE_GRID, 0, true) : []
            if (!x.length) { simpleFail("The picture is empty."); return }
            this.learn(x, answer)
        }

        /**
         * Every brain in the team practices on its own random sample of the
         * examples, then keeps practicing while the game runs.
         */
        //% block="$this(team) practice $rounds rounds"
        //% rounds.defl=60
        //% group="Teams and forests" weight=88
        practice(rounds: number): void {
            if (!this._inputs.length) { simpleFail("Teach the team some examples first."); return }
            let most = 1
            for (const a of this._answers) most = Math.max(most, a)
            const n = this._inputs.length
            ensureSlots()
            const home = currentSlot
            // three sizes around the chosen brain size, so the members make different mistakes
            const middle = Math.max(1, Math.min(2, brainSizeChoice))
            for (let i = 0; i < this._members.length; i++) {
                switchTo(this._members[i])
                simpleMakeBrain(this._inputs[0].length, Math.max(2, most + 1), middle - 1 + i % 3)
                // bagging: n examples drawn at random, some twice, some not at all
                for (let k = 0; k < n; k++) {
                    const j = Math.floor(random01() * n)
                    simpleTeach(this._inputs[j], this._answers[j])
                }
                simplePractice(Math.max(1, Math.min(1000, Math.floor(rounds))))
                simpleKeepPracticing(true)
            }
            switchTo(home)
            this._trained = true
        }

        /** The answer most of the team agrees on. */
        //% block="$this(team) answer for $values"
        //% values.shadow="lists_create_with" values.defl="math_number"
        //% group="Teams and forests" weight=87
        answer(values: number[]): number {
            if (!this._inputs.length) { simpleFail("Teach the team first."); return -1 }
            if (!this._trained) this.practice(40)
            if (!values || values.length != this._inputs[0].length) {
                simpleFail("The team needs exactly " + this._inputs[0].length + " numbers.")
                return -1
            }
            ensureSlots()
            const home = currentSlot
            let votes: number[] = []
            let count = 0
            for (const m of this._members) {
                switchTo(m)
                if (!networkReady || inputCount() != values.length) continue
                const p = predictNumbers(values)
                for (let k = 0; k < p.length; k++) votes[k] = (votes[k] || 0) + p[k]
                count++
            }
            switchTo(home)
            if (!count) return -1
            const best = label(votes)
            this._sure = Math.round(votes[best] / count * 100)
            return best
        }

        /** The answer for a picture. */
        //% block="$this(team) answer for picture $picture"
        //% picture.shadow=screen_image_picker
        //% group="Teams and forests" weight=86
        answerPicture(picture: Image): number {
            const x = picture ? spriteFeatures(picture, PICTURE_GRID, 0, true) : []
            if (!x.length) { simpleFail("The picture is empty."); return -1 }
            return this.answer(x)
        }

        /** How much the team agreed on its last answer, from 0 to 100. */
        //% block="how sure $this(team) was"
        //% group="Teams and forests" weight=85
        sure(): number {
            return this._sure
        }
    }

    /** A team of brains that learn separately and vote. 5 to 9 is a good size. */
    //% block="new team of $size AIs"
    //% blockSetVariable=team size.defl=5
    //% group="Teams and forests" weight=100
    export function newTeam(size: number): AITeam {
        return new AITeam(Math.max(2, Math.min(50, Math.floor(size) || 5)))
    }

    // =====================================================================
    // RANDOM FORESTS
    // Many decision trees. Each tree asks yes/no questions about the numbers
    // ("is number 2 more than 4.5?"), learned from its own random sample of
    // the examples and only some of the numbers at each question. They vote.
    // No training settings, and it can say how well it will do on new examples.
    // =====================================================================

    /** A random forest: many decision trees that vote. */
    //% blockNamespace=ArcadeAI
    export class AIForest {
        _trees: number[][]      // per tree, 4 numbers per node: feature (-1 leaf), threshold or leaf value, left, right
        _leaves: number[][]     // per tree: class counts of each leaf, one row after another
        _inputs: number[][]
        _answers: number[]
        _size: number
        _built: boolean
        _classes: number
        _classify: boolean
        _oob: number
        _sure: number

        constructor(size: number) {
            this._size = size
            this._trees = []
            this._leaves = []
            this._inputs = []
            this._answers = []
            this._built = false
            this._classes = 0
            this._classify = true
            this._oob = 0
            this._sure = 0
        }

        /** Show the forest an example. The answer can be any number. */
        //% block="$this(forest) learn $values is answer $answer"
        //% values.shadow="lists_create_with" values.defl="math_number"
        //% group="Teams and forests" weight=80
        learn(values: number[], answer: number): void {
            if (!values || !values.length) { simpleFail("Give the forest at least one number."); return }
            if (this._inputs.length && values.length != this._inputs[0].length) {
                simpleFail("Always give the forest the same amount of numbers.")
                return
            }
            if (!finite(answer)) { simpleFail("The answer must be a number."); return }
            for (const v of values) if (!finite(v)) { simpleFail("Every value must be a number."); return }
            if (this._inputs.length >= MAX_EXAMPLES) { simpleFail("The forest already knows " + MAX_EXAMPLES + " examples."); return }
            this._inputs.push(cloneNumbers(values))
            this._answers.push(answer)
            this._built = false
        }

        /** Show the forest a picture and its answer. */
        //% block="$this(forest) learn picture $picture is answer $answer"
        //% picture.shadow=screen_image_picker
        //% group="Teams and forests" weight=79
        learnPicture(picture: Image, answer: number): void {
            const x = picture ? spriteFeatures(picture, PICTURE_GRID, 0, true) : []
            if (!x.length) { simpleFail("The picture is empty."); return }
            this.learn(x, answer)
        }

        /** Grows all the trees now (it also happens by itself at the first question). */
        //% block="grow $this(forest)"
        //% group="Teams and forests" weight=78
        grow(): void {
            const n = this._inputs.length
            if (!n) { simpleFail("Teach the forest some examples first."); return }
            // whole answers 0 to 63: answers are kinds (classes); otherwise numbers to guess
            this._classify = true
            this._classes = 1
            for (const a of this._answers) {
                if (a != Math.floor(a) || a < 0 || a > 63) this._classify = false
                else this._classes = Math.max(this._classes, a + 1)
            }
            if (!this._classify) this._classes = 1
            this._trees = []
            this._leaves = []
            const oobVotes: number[][] = []
            const oobSum: number[] = []
            const oobCount: number[] = []
            for (let i = 0; i < n; i++) { oobVotes.push([]); oobSum.push(0); oobCount.push(0) }
            for (let t = 0; t < this._size; t++) {
                const inBag: boolean[] = []
                const sample: number[] = []
                for (let i = 0; i < n; i++) inBag.push(false)
                for (let i = 0; i < n; i++) {
                    const j = Math.floor(random01() * n)
                    sample.push(j)
                    inBag[j] = true
                }
                const nodes: number[] = []
                const leaves: number[] = []
                this._grow(sample, 0, nodes, leaves)
                this._trees.push(nodes)
                this._leaves.push(leaves)
                // out of bag: examples this tree never saw are an honest test
                for (let i = 0; i < n; i++) {
                    if (inBag[i]) continue
                    const at = this._leafOf(nodes, this._inputs[i])
                    if (this._classify) {
                        const row = nodes[at + 2]
                        for (let k = 0; k < this._classes; k++) oobVotes[i][k] = (oobVotes[i][k] || 0) + leaves[row + k]
                    } else oobSum[i] += nodes[at + 1]
                    oobCount[i]++
                }
            }
            let right = 0, seen = 0, error = 0
            for (let i = 0; i < n; i++) {
                if (!oobCount[i]) continue
                seen++
                if (this._classify) { if (label(oobVotes[i]) == this._answers[i]) right++ }
                else { const d = oobSum[i] / oobCount[i] - this._answers[i]; error += d * d }
            }
            this._oob = !seen ? 0 : this._classify ? Math.round(right * 100 / seen) : Math.sqrt(error / seen)
            this._built = true
        }

        // Grows one tree from these examples; returns where its node starts
        _grow(idx: number[], depth: number, nodes: number[], leaves: number[]): number {
            const at = nodes.length
            nodes.push(-1); nodes.push(0); nodes.push(0); nodes.push(0)
            const n = idx.length
            const d = this._inputs[0].length
            // is it already pure, too small or too deep?
            let pure = true
            for (const i of idx) if (this._answers[i] != this._answers[idx[0]]) { pure = false; break }
            let split = -1, cut = 0, bestScore = 1e30
            if (!pure && n >= 2 && depth < 32) {
                const tries = Math.max(1, Math.round(this._classify ? Math.sqrt(d) : d / 3))
                for (let t = 0; t < tries; t++) {
                    const f = Math.floor(random01() * d)
                    const order = idx.slice()
                    const rows = this._inputs
                    order.sort((a, b) => rows[a][f] - rows[b][f])
                    const r = this._scan(order, f)
                    if (r[0] < bestScore) { bestScore = r[0]; split = f; cut = r[1] }
                }
            }
            if (split < 0) {
                // a leaf: the mean answer, and the count of each class
                let sum = 0
                for (const i of idx) sum += this._answers[i]
                nodes[at + 1] = sum / n
                nodes[at + 2] = leaves.length
                for (let k = 0; k < this._classes; k++) leaves.push(0)
                if (this._classify) for (const i of idx) leaves[nodes[at + 2] + this._answers[i]] += 1 / n
                return at
            }
            const lo: number[] = [], hi: number[] = []
            for (const i of idx) {
                if (this._inputs[i][split] <= cut) lo.push(i)
                else hi.push(i)
            }
            nodes[at] = split
            nodes[at + 1] = cut
            nodes[at + 2] = this._grow(lo, depth + 1, nodes, leaves)
            nodes[at + 3] = this._grow(hi, depth + 1, nodes, leaves)
            return at
        }

        // The best place to cut examples sorted by one number: [score, cut]
        _scan(order: number[], f: number): number[] {
            const n = order.length
            let best = 1e30, cut = 0
            if (this._classify) {
                const left: number[] = [], right: number[] = []
                for (let k = 0; k < this._classes; k++) { left.push(0); right.push(0) }
                for (const i of order) right[this._answers[i]]++
                let leftSq = 0, rightSq = 0
                for (const c of right) rightSq += c * c
                for (let p = 0; p < n - 1; p++) {
                    const a = this._answers[order[p]]
                    leftSq += 2 * left[a] + 1; left[a]++
                    rightSq -= 2 * right[a] - 1; right[a]--
                    const x = this._inputs[order[p]][f], y = this._inputs[order[p + 1]][f]
                    if (x == y) continue
                    const nl = p + 1, nr = n - nl
                    // weighted Gini impurity (lower is better)
                    const score = nl - leftSq / nl + nr - rightSq / nr
                    if (score < best) { best = score; cut = (x + y) / 2 }
                }
            } else {
                let total = 0, totalSq = 0
                for (const i of order) { total += this._answers[i]; totalSq += this._answers[i] * this._answers[i] }
                let ls = 0, lsq = 0
                for (let p = 0; p < n - 1; p++) {
                    const a = this._answers[order[p]]
                    ls += a; lsq += a * a
                    const x = this._inputs[order[p]][f], y = this._inputs[order[p + 1]][f]
                    if (x == y) continue
                    const nl = p + 1, nr = n - nl
                    // squared error left and right (lower is better)
                    const score = lsq - ls * ls / nl + (totalSq - lsq) - (total - ls) * (total - ls) / nr
                    if (score < best) { best = score; cut = (x + y) / 2 }
                }
            }
            return [best, cut]
        }

        _leafOf(nodes: number[], x: number[]): number {
            let at = 0
            while (nodes[at] >= 0) at = x[nodes[at]] <= nodes[at + 1] ? nodes[at + 2] : nodes[at + 3]
            return at
        }

        _ready(values: number[]): boolean {
            if (!this._inputs.length) { simpleFail("Teach the forest first."); return false }
            if (!values || values.length != this._inputs[0].length) {
                simpleFail("The forest needs exactly " + this._inputs[0].length + " numbers.")
                return false
            }
            if (!this._built) this.grow()
            return true
        }

        /** The answer most trees agree on. */
        //% block="$this(forest) answer for $values"
        //% values.shadow="lists_create_with" values.defl="math_number"
        //% group="Teams and forests" weight=77
        answer(values: number[]): number {
            if (!this._ready(values)) return -1
            if (!this._classify) return Math.round(this.guessNumber(values))
            const votes: number[] = []
            for (let k = 0; k < this._classes; k++) votes.push(0)
            for (let t = 0; t < this._trees.length; t++) {
                const at = this._leafOf(this._trees[t], values)
                const row = this._trees[t][at + 2]
                for (let k = 0; k < this._classes; k++) votes[k] += this._leaves[t][row + k]
            }
            const best = label(votes)
            this._sure = Math.round(votes[best] / this._trees.length * 100)
            return best
        }

        /** The answer for a picture. */
        //% block="$this(forest) answer for picture $picture"
        //% picture.shadow=screen_image_picker
        //% group="Teams and forests" weight=76
        answerPicture(picture: Image): number {
            const x = picture ? spriteFeatures(picture, PICTURE_GRID, 0, true) : []
            if (!x.length) { simpleFail("The picture is empty."); return -1 }
            return this.answer(x)
        }

        /** A number the forest guesses, like a score or a distance (the average of its trees). */
        //% block="$this(forest) number for $values"
        //% values.shadow="lists_create_with" values.defl="math_number"
        //% group="Teams and forests" weight=75
        guessNumber(values: number[]): number {
            if (!this._ready(values)) return 0
            let sum = 0
            for (const nodes of this._trees) sum += nodes[this._leafOf(nodes, values) + 1]
            return sum / this._trees.length
        }

        /** How many trees agreed on the last answer, from 0 to 100. */
        //% block="how sure $this(forest) was"
        //% group="Teams and forests" weight=74
        sure(): number {
            return this._sure
        }

        /**
         * How well it will do on new examples: percent right (for answers that
         * are kinds), or the usual size of its mistakes (for numbers). Each
         * tree is tested on the examples it never saw.
         */
        //% block="$this(forest) score on new examples"
        //% group="Teams and forests" weight=73
        score(): number {
            if (!this._built && this._inputs.length) this.grow()
            return this._oob
        }
    }

    /** A random forest of decision trees. 25 to 100 trees is a good size. */
    //% block="new forest of $trees trees"
    //% blockSetVariable=forest trees.defl=50
    //% group="Teams and forests" weight=81
    export function newForest(trees: number): AIForest {
        return new AIForest(Math.max(1, Math.min(1000, Math.floor(trees) || 50)))
    }

    // =====================================================================
    // GRAPHS: watch an AI learn, in a corner of the screen
    // =====================================================================

    const GRAPH_POINTS = 80
    let graphOn = false
    let graphKind = GraphKind.Score
    let graphData: number[] = []
    let graphSlot: AISlot = null
    let graphCorner = GraphCorner.TopRight
    let graphBig = false
    let graphTitle = ""
    let graphPainting = false
    // the graph keeps its whole history: when it is full, pairs of points
    // become one, and new points are taken half as often
    let graphEvery = 1
    let graphTick = 0

    function graphPush(value: number): void {
        graphData.push(value)
        if (graphData.length < GRAPH_POINTS) return
        const half: number[] = []
        for (let i = 0; i < graphData.length; i += 2)
            half.push(i + 1 < graphData.length ? (graphData[i] + graphData[i + 1]) / 2 : graphData[i])
        graphData = half
        graphEvery *= 2
    }

    function startGraphs(): void {
        if (graphPainting) return
        graphPainting = true
        game.onPaint(paintGraph)
        game.onUpdateInterval(500, sampleGraph)
    }

    /**
     * Shows a live graph of the AI in use: how it learns, its score,
     * how a player is doing, or how sure it is. It shows everything from
     * the start (left) until now (right).
     */
    //% group="Graphs" weight=100
    //% block="show graph of $kind"
    export function showGraph(kind: GraphKind): void {
        startGraphs()
        ensureSlots()
        graphSlot = currentSlot
        graphKind = kind
        graphData = []
        graphEvery = 1
        graphTick = 0
        graphOn = true
        if (kind == GraphKind.Loss) graphTitle = "mistakes"
        else if (kind == GraphKind.Score) graphTitle = "score %"
        else if (kind == GraphKind.Player) graphTitle = "game score"
        else if (kind == GraphKind.Sure) graphTitle = "sure %"
        else graphTitle = "my graph"
    }

    /** Puts your own number on the graph, for example the score of each round. */
    //% group="Graphs" weight=95
    //% block="add $value to graph"
    export function graphAdd(value: number): void {
        if (!finite(value)) return
        startGraphs()
        if (!graphOn || graphKind != GraphKind.Custom) {
            graphKind = GraphKind.Custom
            graphData = []
            graphEvery = 1
            graphTitle = "my graph"
            graphOn = true
        }
        graphPush(value)
    }

    /** The words at the top of the graph. */
    //% group="Graphs" weight=90
    //% block="graph title $title"
    //% title.defl="score"
    export function graphTitleSet(title: string): void {
        graphTitle = title || ""
    }

    /** Where the graph is, and how big. */
    //% group="Graphs" weight=85
    //% block="put graph $corner || big $big"
    //% big.shadow=toggleOnOff
    export function graphPlace(corner: GraphCorner, big?: boolean): void {
        graphCorner = corner
        graphBig = !!big
    }

    //% group="Graphs" weight=80
    //% block="hide graph"
    export function hideGraph(): void {
        graphOn = false
    }

    /** Empties the graph; it starts again from now. */
    //% group="Graphs" weight=75
    //% block="clear graph"
    export function clearGraph(): void {
        graphData = []
        graphEvery = 1
        graphTick = 0
    }

    // Twice a second, the AI the graph follows gives a new point
    function sampleGraph(): void {
        if (!graphOn || graphKind == GraphKind.Custom || !graphSlot) return
        graphTick++
        if (graphTick % graphEvery != 0) return
        const home = currentSlot
        switchTo(graphSlot)
        let value = 0
        let ok = networkReady
        if (graphKind == GraphKind.Loss) value = lastLoss
        else if (graphKind == GraphKind.Score) {
            if (outputMode == OutputMode.Linear) value = playerAverage
            else if (validationInputs.length && bestModelReady) value = validationAccuracyPercent
            else if (trainingInputs.length) {
                const n = Math.min(200, trainingInputs.length)
                value = evaluateDataset(trainingInputs.slice(0, n), trainingTargets.slice(0, n))[1]
                activationBuffers[0] = []
            } else ok = false
        }
        else if (graphKind == GraphKind.Player) value = playerAverage
        else value = lastSure
        switchTo(home)
        if (!ok || !finite(value)) return
        graphPush(value)
    }

    function shortNumber(v: number): string {
        if (Math.abs(v) >= 100) return "" + Math.round(v)
        if (Math.abs(v) >= 10) return "" + Math.round(v * 10) / 10
        return "" + Math.round(v * 100) / 100
    }

    function paintGraph(): void {
        if (!graphOn) return
        const w = graphBig ? 104 : 66
        const h = graphBig ? 64 : 42
        const left = graphCorner == GraphCorner.TopLeft || graphCorner == GraphCorner.BottomLeft
        const top = graphCorner == GraphCorner.TopLeft || graphCorner == GraphCorner.TopRight
        const x = left ? 2 : screen.width - w - 2
        const y = top ? 2 : screen.height - h - 2
        screen.fillRect(x, y, w, h, 15)
        screen.drawRect(x, y, w, h, 11)
        screen.print(graphTitle, x + 3, y + 3, 1, image.font5)
        const n = graphData.length
        if (n) {
            const last = shortNumber(graphData[n - 1])
            screen.print(last, x + w - 3 - last.length * 6, y + 3, 5, image.font5)
        }
        // the drawing area
        const ax = x + 3, ay = y + 11, aw = w - 6, ah = h - 14
        let low = 1e30, high = -1e30
        for (const v of graphData) { low = Math.min(low, v); high = Math.max(high, v) }
        if (graphKind == GraphKind.Score || graphKind == GraphKind.Sure) { low = 0; high = 100 }
        if (!n) { low = 0; high = 1 }
        if (high - low < 0.000001) { high += 0.5; low -= 0.5 }
        // a line at zero, when the numbers go below and above it
        if (low < 0 && high > 0) {
            const zy = ay + ah - Math.round((0 - low) / (high - low) * ah)
            screen.drawLine(ax, zy, ax + aw, zy, 12)
        }
        const color = graphKind == GraphKind.Loss ? 2 : graphKind == GraphKind.Player ? 5 : graphKind == GraphKind.Custom ? 9 : 7
        let px = -1, py = -1
        for (let i = 0; i < n; i++) {
            // from the start (left) to now (right)
            const gx = ax + Math.round(i * aw / Math.max(1, n - 1))
            const gy = ay + ah - Math.round((graphData[i] - low) / (high - low) * ah)
            if (px >= 0) screen.drawLine(px, py, gx, gy, color)
            else screen.setPixel(gx, gy, color)
            px = gx
            py = gy
        }
        if (n < 2) screen.print(n ? "" : "waiting...", ax + 2, ay + Math.idiv(ah, 2) - 2, 11, image.font5)
    }

    // =====================================================================
    // START HERE: for kids. Short, plain words.
    // =====================================================================

    let kidAi: Sprite = null
    let kidTarget: Sprite = null
    let kidChase = true
    let kidLastDist = -1
    let kidSteps = 0
    let kidRunning = false

    /** A menu of answers in words, so nobody has to remember what 0 or 1 means. */
    function kidValue(answer: KidAnswer): number {
        return answer
    }

    /**
     * How big the AI's brain is. Bigger brains learn harder things, but slower.
     * Huge and giant brains are too big to save. Use it before teaching, or it starts over with all it was taught.
     */
    //% group="Start here" weight=67
    //% block="AI brain size $size"
    //% size.defl=ArcadeAI.BrainSize.Medium
    export function kidBrainSize(size: BrainSize): void {
        if (!wholeIn(size, 0, 4)) { simpleFail("Unknown brain size."); return }
        if (size == brainSizeChoice) return
        brainSizeChoice = size
        // rebuild the brain the easy blocks already made, keeping every example
        if (easyInputs.length) easyRebuild()
    }

    /** Show the AI an example. */
    //% group="Start here" weight=100
    //% block="AI learn $values is $answer"
    //% values.shadow="lists_create_with" values.defl="math_number"
    export function kidLearn(values: number[], answer: KidAnswer): void {
        easyTeach(values, kidValue(answer))
    }

    /** Does the AI think this? */
    //% group="Start here" weight=95
    //% block="AI thinks $values is $answer"
    //% values.shadow="lists_create_with" values.defl="math_number"
    export function kidThinks(values: number[], answer: KidAnswer): boolean {
        return easyAsk(values) == kidValue(answer)
    }

    /** Show the AI a picture. */
    //% group="Start here" weight=90
    //% block="AI learn picture $picture is $answer"
    //% picture.shadow=screen_image_picker
    export function kidLearnPicture(picture: Image, answer: KidAnswer): void {
        easyTeachPicture(picture, kidValue(answer))
    }

    /** Does the AI think this picture is that? */
    //% group="Start here" weight=85
    //% block="AI thinks picture $picture is $answer"
    //% picture.shadow=screen_image_picker
    export function kidThinksPicture(picture: Image, answer: KidAnswer): boolean {
        return easyAskPicture(picture) == kidValue(answer)
    }

    /**
     * This sprite learns by itself to catch (or run from) another sprite.
     * Put it in "on start" and watch: it is clumsy at first and gets better.
     */
    //% group="Start here" weight=80
    //% block="$ai learns to $goal $target"
    //% ai.shadow=variables_get ai.defl=mySprite
    //% target.shadow=variables_get target.defl=otherSprite
    export function kidPlayer(ai: Sprite, goal: KidGoal, target: Sprite): void {
        if (!ai || !target) { simpleFail("Pick two sprites."); return }
        kidAi = ai
        kidTarget = target
        kidChase = goal == KidGoal.Catch
        kidLastDist = -1
        kidSteps = 0
        ai.setStayInScreen(true)
        // catching and escaping are about the next few steps: a short look-ahead learns them fastest
        simplePlayerLookAhead(LookAhead.Short)
        simpleMakePlayer(4, 5, brainSizeChoice)
        simplePlayerExploreFor(1200)
        if (!kidRunning) {
            kidRunning = true
            game.onUpdateInterval(100, kidStepAll)
        }
    }

    /** Good job! The AI does that more. */
    //% group="Start here" weight=75
    //% block="AI good"
    export function kidGood(): void {
        if (capacityD) simplePlayerReward(1)
    }

    /** No! The AI does that less. */
    //% group="Start here" weight=74
    //% block="AI bad"
    export function kidBad(): void {
        if (capacityD) simplePlayerReward(-1)
    }

    /** Keep what the AI learned for next time. */
    //% group="Start here" weight=70
    //% block="AI save"
    export function kidSave(): void {
        simpleSave()
    }

    /** Bring back what the AI learned last time. */
    //% group="Start here" weight=69
    //% block="AI load"
    export function kidLoad(): void {
        if (settings.exists(storageKey)) simpleLoad()
    }

    // Every AI that controls a sprite takes its step
    function kidStepAll() {
        ensureSlots()
        const home = currentSlot
        for (const s of slots) {
            switchTo(s)
            kidStep()
        }
        switchTo(home)
    }

    // Ten times a second: look, get rewarded for getting closer (or further), move
    function kidStep() {
        if (!kidAi || !kidTarget || !capacityD) return
        const w = scene.screenWidth(), h = scene.screenHeight()
        const dx = (kidTarget.x - kidAi.x) / w, dy = (kidTarget.y - kidAi.y) / h
        const dist = Math.sqrt(dx * dx + dy * dy)
        if (kidLastDist >= 0) simplePlayerReward((kidLastDist - dist) * 5 * (kidChase ? 1 : -1))
        kidLastDist = dist
        kidSteps++
        if (kidAi.overlapsWith(kidTarget) || kidSteps > 300) {
            if (kidAi.overlapsWith(kidTarget)) simplePlayerReward(kidChase ? 1 : -1)
            simplePlayerGameOver()
            // a new round: the AI sprite starts somewhere else
            kidAi.setPosition(randint(10, w - 10), randint(10, h - 10))
            kidLastDist = -1
            kidSteps = 0
            return
        }
        const move = simplePlayerChoose([dx, dy, kidAi.x / w - 0.5, kidAi.y / h - 0.5])
        const speed = 60
        kidAi.vx = move == 1 ? -speed : (move == 2 ? speed : 0)
        kidAi.vy = move == 3 ? -speed : (move == 4 ? speed : 0)
    }

    // =====================================================================
    // EASY AI: the fewest blocks possible, nothing to set up.
    // Teach it, ask it. The brain makes itself, grows when you use a new
    // answer, and practices by itself while the game runs.
    // =====================================================================

    let easyInputs: number[][] = []
    // the pictures themselves, so a new brain size can look at them in more or less detail
    let easyPics: Image[] = []
    let easyAnswers: number[] = []
    let brainSizeChoice = BrainSize.Medium
    let easyPictures = false
    let easyBurstDone = false
    let lastSure = 0

    // Makes a brain that fits every example taught so far, and teaches it all of them
    function easyRebuild(): void {
        let most = 1
        for (let a of easyAnswers) most = Math.max(most, a)
        if (easyPictures && easyPics.length == easyInputs.length && easyInputs[0].length != spriteFeatureCount(easyGrid(), true)) {
            for (let i = 0; i < easyPics.length; i++) easyInputs[i] = spriteFeatures(easyPics[i], easyGrid(), 0, true)
        }
        if (easyPictures) simpleMakePictureBrain(Math.max(2, most + 1), brainSizeChoice)
        else simpleMakeBrain(easyInputs[0].length, Math.max(2, most + 1), brainSizeChoice)
        if (!networkReady) return
        for (let i = 0; i < easyInputs.length; i++) simpleTeach(easyInputs[i], easyAnswers[i])
        simpleKeepPracticing(true)
        easyBurstDone = false
    }

    // huge and giant brains look at pictures in more detail
    function easyGrid(): number {
        return brainSizeChoice >= BrainSize.Huge ? SHARP_GRID : PICTURE_GRID
    }

    function easyLearn(x: number[], answer: number, pictures: boolean, pic: Image = null): void {
        let highest = pictures ? 15 : 63
        if (!wholeIn(answer, 0, highest)) { simpleFail("The answer must be a whole number from 0 to " + highest + "."); return }
        if (easyInputs.length) {
            if (pictures != easyPictures) { simpleFail("Teach the AI numbers or pictures, not both in one game."); return }
            if (x.length != easyInputs[0].length) {
                simpleFail("Always give the AI the same amount of numbers. Before it got " + easyInputs[0].length + ", now " + x.length + ".")
                return
            }
        }
        for (let v of x) if (!finite(v)) { simpleFail("Every value must be a number."); return }
        if (easyInputs.length >= MAX_EXAMPLES) { simpleFail("The AI already knows " + MAX_EXAMPLES + " examples. That is the most."); return }
        easyPictures = pictures
        easyInputs.push(cloneNumbers(x))
        if (pictures) easyPics.push(pic)
        easyAnswers.push(answer)
        let fits = networkReady && outputMode == OutputMode.Classification && inputCount() == x.length && answer < outputCount()
        if (fits) {
            simpleTeach(x, answer)
            simplePracticing = true
        } else easyRebuild()
        simpleOk()
    }

    function easyAnswer(x: number[]): number {
        if (!networkReady || outputMode != OutputMode.Classification) {
            simpleFail("Teach the AI first, with 'teach AI'.")
            return -1
        }
        if (!inputsOk(x, "")) return -1
        // the first question after teaching: a quick practice, so it already knows something
        // (at most 40 rounds or about 1.5 seconds, so a giant brain does not freeze the game)
        if (!easyBurstDone && trainingInputs.length) {
            easyBurstDone = true
            simpleBatch()
            const stopAt = control.millis() + 1500
            let rounds = 0
            while (rounds < 40 && control.millis() < stopAt) if (trainSlice(1)) rounds++
            simplePracticing = true
        }
        let out = predictNumbers(x)
        let answer = label(out)
        lastSure = Math.round(out[answer] * 100)
        simpleOk()
        return answer
    }

    /**
     * Show the AI an example: these numbers have this answer.
     * Answers are numbers too, starting at 0 (for example 0 = run, 1 = attack).
     */
    //% blockHidden=true
    //% group="Easy AI" weight=100
    //% block="teach AI: $values is answer $answer"
    //% values.shadow="lists_create_with" values.defl="math_number"
    export function easyTeach(values: number[], answer: number): void {
        if (!values || !values.length) { simpleFail("Give the AI at least one number."); return }
        easyLearn(values, answer, false)
    }

    /** The answer the AI thinks fits these numbers. -1 if it has not been taught yet. */
    //% blockHidden=true
    //% group="Easy AI" weight=95
    //% block="AI answer for $values"
    //% values.shadow="lists_create_with" values.defl="math_number"
    export function easyAsk(values: number[]): number {
        return easyAnswer(values)
    }

    /** Show the AI a picture and its answer, starting at 0 (for example 0 = ghost, 1 = coin). */
    //% blockHidden=true
    //% group="Easy AI" weight=90
    //% block="teach AI: picture $picture is answer $answer"
    //% picture.shadow=screen_image_picker
    export function easyTeachPicture(picture: Image, answer: number): void {
        if (!picture) { simpleFail("No picture was given."); return }
        let x = spriteFeatures(picture, easyGrid(), 0, true)
        if (!x.length) { simpleFail("The picture is empty. Draw something in it first."); return }
        easyLearn(x, answer, true, picture.clone())
    }

    /** The answer the AI thinks fits this picture. */
    //% blockHidden=true
    //% group="Easy AI" weight=85
    //% block="AI answer for picture $picture"
    //% picture.shadow=screen_image_picker
    export function easyAskPicture(picture: Image): number {
        if (!picture) { simpleFail("No picture was given."); return -1 }
        let x = spriteFeatures(picture, networkReady && inputCount() == spriteFeatureCount(SHARP_GRID, true) ? SHARP_GRID : PICTURE_GRID, 0, true)
        if (!x.length) { simpleFail("The picture is empty."); return -1 }
        return easyAnswer(x)
    }

    /** How sure the AI was about its last answer, from 0 to 100. */
    //% blockHidden=true
    //% group="Easy AI" weight=80
    //% block="how sure the AI was (0 to 100)"
    export function easySure(): number {
        return lastSure
    }

    /**
     * An AI that learns to play by itself. Give it what it sees as numbers,
     * and it picks a move: 0, 1, 2... Then tell it if that was good or bad.
     */
    //% blockHidden=true
    //% group="Easy AI" weight=75
    //% block="AI pick 1 of $moves moves seeing $values"
    //% moves.defl=3 values.shadow="lists_create_with" values.defl="math_number"
    export function easyPick(moves: number, values: number[]): number {
        if (!wholeIn(moves, 2, 32)) { simpleFail("The number of moves must be a whole number from 2 to 32."); return -1 }
        if (!values || !values.length) { simpleFail("Give the AI at least one number about what it sees."); return -1 }
        if (!networkReady || outputMode != OutputMode.Linear || !capacityD || inputCount() != values.length || outputCount() != moves)
            simpleMakePlayer(values.length, moves, brainSizeChoice)
        return simplePlayerChoose(values)
    }

    /** That move was good. The AI will do more of it. */
    //% blockHidden=true
    //% group="Easy AI" weight=70
    //% block="AI did good"
    export function easyGood(): void {
        simplePlayerReward(1)
    }

    /** That move was bad. The AI will do less of it. */
    //% blockHidden=true
    //% group="Easy AI" weight=69
    //% block="AI did bad"
    export function easyBad(): void {
        simplePlayerReward(-1)
    }

    /** The round is over (won, lost or time up). The AI learns how it ended. */
    //% blockHidden=true
    //% group="Easy AI" weight=68
    //% block="AI round over"
    export function easyRoundOver(): void {
        simplePlayerGameOver()
    }

    // Background practice for brains: a few examples per frame keeps the game smooth.
    // Every AI, not only the one in use.
    function practiceAll() {
        ensureSlots()
        const home = currentSlot
        for (const s of slots) {
            switchTo(s)
            if (simplePracticing && networkReady && outputMode == OutputMode.Classification && trainingInputs.length > 0) {
                // a share of the time each frame, so small brains learn fast and big ones never freeze the game
                const stopAt = control.millis() + Math.max(1, practiceMs / practicingCount())
                let done = false
                do {
                    done = trainSlice(1)
                } while (!done && control.millis() < stopAt)
                if (done && validationInputs.length > 0) evaluateValidation()
            }
        }
        switchTo(home)
    }

    function practicingCount(): number {
        let n = 0
        for (const s of slots) if (s.simplePracticing) n++
        return Math.max(1, n)
    }

    function autoSaveAll() {
        if (!saveEnabled || saveMode != AutoSaveMode.EveryInterval) return
        ensureSlots()
        const home = currentSlot
        let waiting = false
        for (const s of slots) {
            switchTo(s)
            if (dirty && networkReady) waiting = true
        }
        switchTo(home)
        if (!waiting) return
        elapsedSeconds++
        if (elapsedSeconds < saveInterval) return
        elapsedSeconds = 0
        for (const s of slots) {
            switchTo(s)
            if (dirty && networkReady) autoSave()
        }
        switchTo(home)
    }

    game.onUpdate(practiceAll)
    game.onUpdateInterval(1000, autoSaveAll)
}
