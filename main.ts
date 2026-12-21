 
// ArcadeAI 5.0.2 | Offline learning for MakeCode Arcade
// SGD, Momentum, Adam, RMSProp
// Mini-batch training, adaptive descent, validation checkpoints, rollback
// Training, validation and test datasets
// Accuracy is returned as a percentage: 0 to 100.

//% color="#3657AD" weight=85 icon="\uf126" block="Arcade AI"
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
        LeakyReLU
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

    //% group="Network"
    //% block="AI hidden activation $kind"
    export function setActivation(kind: Activation) {
        if (!networkReady || hidden == kind) return
        if (kind != Activation.Sigmoid && kind != Activation.Tanh && kind != Activation.LeakyReLU) return
        flushBatch()
        clearTransitions()
        hidden = kind
        resetOptimizerState()
        clearBestWeights()
        restartProgress()
        markChanged()
    }

    //% group="Training"
    //% block="AI weight decay $amount"
    export function setWeightDecay(amount: number) {
        if (finite(amount)) decay = Math.max(0, Math.min(1, amount))
    }

    //% group="Training"
    //% block="AI global gradient norm limit $limit"
    export function setNormLimit(limit: number) {
        if (finite(limit)) normLimit = Math.max(0, limit)
    }

    let lastError = ""
    let totalParameters = 0

    //% group="Network"
    //% block="AI last error"
    export function getLastError(): string { return lastError }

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

    function countShape(shape: number[]): number {
        if (shape.length < 2 || shape.length > 32) return 0
        let count = 0
        for (let i = 0; i < shape.length; i++) {
            let n = shape[i]
            if (n < 1 || n > 4096 || n != Math.floor(n)) return 0
            if (i > 0) count += n * (1 + shape[i - 1])
        }
        return count <= 1048576 ? count : 0
    }

    export enum AutoSaveMode {
        EveryLearningUpdate,
        EveryInterval
    }

    export enum Optimizer {
        SGD,
        Momentum,
        Adam,
        RMSProp,
        AdamW,
        Lion,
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

    let replayInputs: string[] = []
    let replayTargets: string[] = []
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
            saveAI()
        }
    }

    // NETWORK CREATION

    //% group="Network"
    //% block="create AI network with layers $sizes"
    //% sizes.defl="2,6,1"
    export function createNetwork(sizes: string): void {
        let newLayers = parseValues(sizes)
        let count = countShape(newLayers)
        if (count == 0) {
            fail("Use 2 to 32 integer widths from 1 to 4096, max 1048576 parameters")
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
        clearBestWeights()
        resetAdaptiveCounters()
        dirty = true
    }

    //% group="Training"
    //% block="set AI learning rate $rate"
    export function setLearningRate(rate: number): void {
        if (!finite(rate)) { fail("Invalid training setting"); return }
        if (adaptiveEnabled)
            learningRate = Math.max(adaptiveMinRate, Math.min(adaptiveMaxRate, rate))
        else
            learningRate = Math.max(0.00001, Math.min(1, rate))
    }

    //% group="Training"
    //% block="choose AI optimizer $method"
    export function chooseOptimizer(method: Optimizer): void {
        setOptimizer(method)
    }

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
        resetOptimizerState()
    }

    //% group="Training"
    //% block="set AI momentum $value"
    export function setMomentum(value: number): void {
        if (!finite(value)) { fail("Invalid training setting"); return }
        momentum = Math.max(0, Math.min(0.99, value))
    }

    //% group="Training"
    //% block="set AI Adam beta one $value"
    export function setBeta1(value: number): void {
        if (!finite(value)) { fail("Invalid training setting"); return }
        beta1 = Math.max(0.5, Math.min(0.9999, value))
    }

    //% group="Training"
    //% block="set AI Adam beta two $value"
    export function setBeta2(value: number): void {
        if (!finite(value)) { fail("Invalid training setting"); return }
        beta2 = Math.max(0.5, Math.min(0.99999, value))
    }

    //% group="Training"
    //% block="set AI optimizer epsilon $value"
    export function setOptimizerEpsilon(value: number): void {
        if (!finite(value)) { fail("Invalid training setting"); return }
        optimizerEpsilon = Math.max(0.000000001, value)
    }

    //% group="Training"
    //% block="set AI gradient clip $value"
    export function setGradientClip(value: number): void {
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
                // Restore the supervised checkpoint without clearing the DQN
                // replay buffer. Keep the target network consistent if DQN is active.
                theta = cloneNumbers(best)
                if (targetNet.length == theta.length) {
                    for (let i = 0; i < theta.length; i++) targetNet[i] = theta[i]
                }
                cursor = 0
                epochLoss = 0
                resetBatch()
                resetOptimizerState()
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

    //% group="Network"
    //% block="AI allocated parameter slots"
    export function parameterSlots(): number {
        return theta.length + grad.length + first.length + second.length + best.length + targetNet.length
    }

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

    //% group="Datasets"
    //% block="AI restore best weights"
    export function restoreBestWeights(): boolean {
        if (!networkReady || !bestModelReady) return false
        clearTransitions()
        theta = cloneNumbers(best)
        cursor = 0
        epochLoss = 0
        resetBatch()
        resetOptimizerState()
        markChanged()
        return true
    }

    //% group="Datasets"
    //% block="AI best score"
    export function getBestScore(): number {
        return bestScore
    }

    //% group="Datasets"
    //% block="AI has best weights"
    export function hasBestWeights(): boolean {
        return bestModelReady
    }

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
    //% group="Network"
    //% block="set AI output mode $mode"
    export function setOutputMode(mode: OutputMode): void {
        if (!networkReady || mode == outputMode) return
        if (mode != OutputMode.Sigmoid && mode != OutputMode.Classification && mode != OutputMode.Linear) return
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

    // Flat rows are [bias, w0, w1, ...]. Offsets are shared by all passes.
    function forward(input: number[], classOnly: boolean, frozen: boolean): number[][] {
        activationBuffers[0] = input
        let finalLayer = layers.length - 1
        let params = frozen ? targetNet : theta
        for (let l = 1; l <= finalLayer; l++) {
            let prev = activationBuffers[l-1]
            let out = activationBuffers[l]
            let pos = offset[l]
            let width = prev.length
            let classification = l == finalLayer && outputMode == OutputMode.Classification
            let soft = classification && out.length > 1
            for (let n = 0; n < out.length; n++) {
                let z = params[pos]
                pos++
                for (let j = 0; j < width; j++) z += params[pos + j] * prev[j]
                pos += width
                // A monotonic output transform does not change class rank.
                if (classOnly && l == finalLayer) {
                    out[n] = z
                    continue
                }
                if (classification) logit[n] = z
                if (soft || (l == finalLayer && outputMode == OutputMode.Linear)) out[n] = z
                else if (l == finalLayer || hidden == Activation.Sigmoid) out[n] = 1/(1+Math.exp(z < -20 ? 20 : (z > 20 ? -20 : -z)))
                else if (hidden == Activation.Tanh) out[n] = 2/(1+Math.exp(z < -10 ? 20 : (z > 10 ? -20 : -2*z))) - 1
                else out[n] = z >= 0 ? z : 0.01*z
            }
            if (soft && !classOnly) {
                let peak = out[label(out)]
                let total = 0
                for (let j = 0; j < out.length; j++) {
                    out[j] = Math.exp(out[j] - peak)
                    total += out[j]
                }
                logNorm = peak + Math.log(total)
                for (let j = 0; j < out.length; j++) out[j] /= total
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

    //% group="Prediction"
    //% block="AI foreground pixels $picture width $width height $height background $background"
    //% background.defl=0 width.defl=5 height.defl=5
    export function imageMask(picture: Image, width: number, height: number, background: number): number[] {
        if (!picture || width < 1 || height < 1 || width != Math.floor(width) ||
            height != Math.floor(height) || width*height > 4096 || background != Math.floor(background) || background < 0 || background > 15) {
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
        let sums = grad
        let params = theta
        for (let l = last; l >= 1; l--) {
            let delta = deltaBuffers[l]
            let back = deltaBuffers[l-1]
            let prev = acts[l-1]
            let width = prev.length
            let k = offset[l]
            if (l > 1) for (let i = 0; i < width; i++) back[i] = 0
            for (let j = 0; j < delta.length; j++) {
                let d = delta[j]
                sums[k] += d
                k++
                for (let i = 0; i < width; i++) {
                    sums[k] += d * prev[i]
                    if (l > 1) back[i] += d * params[k]
                    k++
                }
            }
            if (l > 1) for (let i = 0; i < width; i++) {
                let v = prev[i]
                if (hidden == Activation.Sigmoid) back[i] *= v * (1 - v)
                else if (hidden == Activation.Tanh) back[i] *= 1 - v*v
                else if (v < 0) back[i] *= 0.01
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
        if (scheduleSteps > 0) {
            if (optimizerStepCount <= warmSteps) step *= optimizerStepCount / warmSteps
            else {
                let progress = Math.min(1,(optimizerStepCount-warmSteps)/(scheduleSteps-warmSteps))
                step *= 0.1 + 0.45*(1+Math.cos(Math.PI*progress))
            }
        }
        currentRate = step
        let b1 = beta1
        let b2 = beta2
        let decoupled = optimizer == Optimizer.AdamW || lion
        if (decoupled) shrinkWeights(step)
        for (let k = 0; k < params.length; k++) {
            let g = sums[k] * scale
            sums[k] = 0
            if (clip > 0) {
                if (g > clip) g = clip
                else if (g < -clip) g = -clip
            }
            squared += g*g
            let direction = g
            if (adam || rms) {
                v[k] = b2*v[k] + (1-b2)*g*g
                if (adam) {
                    m[k] = b1*m[k] + (1-b1)*g
                    direction = m[k]*inv1
                }
                direction /= Math.sqrt(v[k]*inv2) + optimizerEpsilon
            } else if (lion) {
                let sign = b1*m[k]+(1-b1)*g
                direction = sign > 0 ? 1 : (sign < 0 ? -1 : 0)
                m[k] = b2*m[k]+(1-b2)*g
            } else if (mom) {
                m[k] = momentum*m[k] + g
                direction = optimizer == Optimizer.Nesterov ? g+momentum*m[k] : m[k]
            }
            params[k] += step*direction
        }
        if (!decoupled) shrinkWeights(step)
        lastGradientMagnitude = Math.sqrt(squared / totalParameters)
        batchCount = 0
    }

    // TRAINING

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

    //% group="Training"
    //% block="set AI batch size $size"
    export function setBatchSize(size: number): void {
        if (!finite(size)) { fail("Invalid training setting"); return }
        flushBatch()
        batchSize = Math.max(1, Math.min(64, Math.floor(size)))
    }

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

    //% group="Training"
    //% block="apply AI batch"
    export function flushBatch(): boolean {
        if (!networkReady || batchCount == 0) return false
        applyOptimizerStep(batchCount)
        resetBatch()
        markChanged()
        return true
    }

    //% group="Training"
    //% block="AI current loss"
    export function getLoss(): number {
        return lastLoss
    }

    //% group="Training"
    //% block="AI pending batch examples"
    export function getBatchCount(): number {
        return batchCount
    }

    // IMAGE INPUT

    //% group="Prediction"
    //% block="convert image to AI inputs $picture width $targetWidth height $targetHeight"
    export function imageToInputs(
        picture: Image,
        targetWidth: number,
        targetHeight: number
    ): string {
        let result: number[] = []
        targetWidth = Math.max(1, Math.min(32, targetWidth))
        targetHeight = Math.max(1, Math.min(32, targetHeight))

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
        if (!networkReady || inputs.length >= 2000) return fail("Create the network first, up to 2000 examples per dataset")
        let x = parseValues(input)
        let y = parseValues(target)
        if (!validPair(x, y)) return false

        inputs.push(x)
        targets.push(y)
        if (inputs == validationInputs) clearBestWeights()
        if (inputs == trainingInputs && (epochs > 0 || trainingOrder.length > 0)) restartProgress()
        return true
    }

    //% group="Datasets"
    //% block="add AI training example inputs $input target $target"
    export function addTrainingExample(input: string, target: string): boolean {
        return addExample(trainingInputs, trainingTargets, input, target)
    }

    //% group="Datasets"
    //% block="add AI validation example inputs $input target $target"
    export function addValidationExample(input: string, target: string): boolean {
        return addExample(validationInputs, validationTargets, input, target)
    }

    //% group="Datasets"
    //% block="add AI test example inputs $input target $target"
    export function addTestExample(input: string, target: string): boolean {
        return addExample(testInputs, testTargets, input, target)
    }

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

    //% group="Datasets"
    //% block="AI training example count"
    export function trainingExampleCount(): number {
        return trainingInputs.length
    }

    //% group="Datasets"
    //% block="AI validation example count"
    export function validationExampleCount(): number {
        return validationInputs.length
    }

    //% group="Datasets"
    //% block="AI test example count"
    export function testExampleCount(): number {
        return testInputs.length
    }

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

    // Processes at most one epoch. Small slices let the game run between calls.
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
        while (cursor < end) {
            let idx = trainingOrder[cursor++]
            epochLoss += calculateGradients(trainingInputs[idx], trainingTargets[idx], -1)
            batchCount++
            if (batchCount >= batchSize) flushBatch()
        }
        lastLoss = epochLoss / cursor
        lastError = ""
        if (cursor < size) return false
        flushBatch()
        cursor = 0
        epochs++
        return true
    }

    //% group="Datasets"
    //% block="AI finished epochs"
    export function epochCount(): number { return epochs }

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

    //% group="Datasets"
    //% block="AI last evaluation precision percent for class $index"
    export function precision(index: number): number {
        if (index < 0 || index >= predicted.length || !predicted[index]) return 0
        return 100*trueHits[index]/predicted[index]
    }

    //% group="Datasets"
    //% block="AI last evaluation recall percent for class $index"
    export function recall(index: number): number {
        if (index < 0 || index >= actual.length || !actual[index]) return 0
        return 100*trueHits[index]/actual[index]
    }

    //% group="Datasets"
    //% block="AI last evaluation F1 percent for class $index"
    export function f1(index: number): number {
        let p = precision(index)
        let r = recall(index)
        return p+r > 0 ? 2*p*r/(p+r) : 0
    }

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

    //% group="Datasets"
    //% block="get AI validation accuracy percent"
    export function getValidationAccuracy(): number {
        return validationAccuracyPercent
    }

    //% group="Datasets"
    //% block="get AI validation loss"
    export function getValidationLoss(): number {
        return validationLossValue
    }

    //% group="Datasets"
    //% block="evaluate AI test dataset"
    export function evaluateTest(): number {
        if (!networkReady || testInputs.length == 0) return 0

        let result = evaluateDataset(testInputs, testTargets)
        testLossValue = result[0]
        testAccuracyPercent = result[1]
        return testLossValue
    }

    //% group="Datasets"
    //% block="get AI test accuracy percent"
    export function getTestAccuracy(): number {
        return testAccuracyPercent
    }

    //% group="Datasets"
    //% block="get AI test loss"
    export function getTestLoss(): number {
        return testLossValue
    }

    // EXPERIENCE REPLAY

    //% group="Replay"
    //% block="set AI replay capacity $capacity"
    export function setReplayCapacity(capacity: number): void {
        replayCapacity = Math.max(1, Math.min(500, capacity))
        while (replayInputs.length > replayCapacity) {
            replayInputs.shift()
            replayTargets.shift()
        }
    }

    //% group="Replay"
    //% block="remember AI example inputs $input target $target"
    export function rememberExample(input: string, target: string): void {
        if (!validPair(parseValues(input), parseValues(target))) return
        if (replayInputs.length >= replayCapacity) {
            replayInputs.shift()
            replayTargets.shift()
        }
        replayInputs.push(input)
        replayTargets.push(target)
    }

    //% group="Replay"
    //% block="train AI from replay memory examples $amount"
    export function replayTrain(amount: number): void {
        if (!networkReady) return
        amount = Math.max(0, Math.min(100, amount))

        for (let i = 0; i < amount; i++) {
            if (replayInputs.length == 0) return
            let index = Math.floor(random01() * replayInputs.length)
            trainBatchExample(replayInputs[index], replayTargets[index])
        }
        if (amount > 0) flushBatch()
    }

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

        qStates.push(state)
        activeActions.push(actions)
        let values: number[] = []
        for (let i = 0; i < actions; i++) values.push(0)
        qValues.push(values)
        return qStates.length - 1
    }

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
        while (qValues[index].length < actions) qValues[index].push(0)
        activeActions[index] = actions

        if (random01() < epsilon) return Math.floor(random01() * actions)

        let best = 0
        for (let i = 1; i < actions; i++) {
            if (qValues[index][i] > qValues[index][best]) best = i
        }
        return best
    }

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
        if (action >= activeActions[current]) return
        let next = getStateIndex(nextState, activeActions[current])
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

    //% group="Rewards"
    //% block="AI clear reward table"
    export function clearQTable(): void {
        activeActions = []
        qStates = []
        qValues = []
    }

    // AUTO SAVE

    //% group="Storage"
    //% block="enable AI auto save mode $mode interval $seconds seconds"
    export function enableAutoSave(
        mode: AutoSaveMode,
        seconds: number
    ): void {
        saveEnabled = true
        saveMode = mode
        saveInterval = Math.max(1, Math.min(3600, seconds))
        elapsedSeconds = 0
    }

    //% group="Storage"
    //% block="disable AI auto save"
    export function disableAutoSave(): void {
        saveEnabled = false
    }

    //% group="Storage"
    //% block="set AI save storage key $key"
    export function setStorageKey(key: string): void {
        if (!key || key.length > 45 || key.charAt(0) == "#") {
            fail("Choose a nonempty user key up to 45 characters")
            return
        }
        if (storageKey != key) dirty = false
        storageKey = key
    }

    // Use the status-returning settings primitive so a failed write can be reported.
    //% shim=settings::_set
    declare function storeModel(key: string, data: Buffer): int32

    function checksum(data: Buffer): number {
        let h = 17
        for (let i = 0; i < data.length - 2; i++) h = (h * 257 + data[i]) % 65521
        return h
    }

    //% group="Storage"
    //% block="AI model save bytes"
    export function saveBytes(): number {
        return networkReady ? 8 + layers.length * 2 + totalParameters * 4 : 0
    }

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
        let b = encode(packed, 7840)
        if (!b) return false
        if (storeModel(storageKey,b) != 0) return fail("Storage write failed")
        dirty = false
        lastError = ""
        return true
    }

    //% group="Storage"
    //% block="save AI now"
    export function saveAI(): boolean { return writeModel(false) }

    //% group="Storage"
    //% block="save AI compact 8 bit now"
    export function saveCompact(): boolean { return writeModel(true) }

    //% group="Storage"
    //% block="load saved AI"
    export function loadAI(): boolean {
        return decode(settings.readBuffer(storageKey))
    }

    //% group="Storage"
    //% block="AI export model text compact $compact"
    export function exportModel(compact: boolean): string {
        let b = encode(compact, 32000)
        if (!b) return ""
        return b.toHex()
    }

    //% group="Storage"
    //% block="AI import model text $text"
    export function importModel(text: string): boolean {
        if (!text || text.length < 20 || text.length > 64000 || text.length%2)
            return fail("Invalid model text length")
        for (let i = 0; i < text.length; i++) {
            let n = text.charCodeAt(i)
            if (!((n>=48 && n<=57) || (n>=65 && n<=70) || (n>=97 && n<=102)))
                return fail("Use hexadecimal model text")
        }
        return decode(Buffer.fromHex(text))
    }

    function decode(b: Buffer): boolean {
        if (!b || b.length < 10 || b.length > 32000) return fail("No usable saved model")
        let shape: number[] = []
        let values: number[] = []
        let mode = OutputMode.Sigmoid
        let act = Activation.Sigmoid
        if (b[0] == 65 && b[1] == 73 && (b[2] == 51 || b[2] == 52)) {
            let old = b[2] == 51
            if (b[3] > (old ? 1 : 2) || b[4] < 2 || b[4] > 32 || (old ? b[5]!=1 : b[5]>5) ||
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
        clearBestWeights()
        resetAdaptiveCounters()
        lastError = ""
        return true
    }

    //% group="Storage"
    //% block="AI has saved data"
    export function hasSavedAI(): boolean {
        return settings.exists(storageKey)
    }

    // INFORMATION

    //% group="Network"
    //% block="AI is ready"
    export function isReady(): boolean {
        return networkReady
    }

    //% group="Network"
    //% block="AI input count"
    export function inputCount(): number {
        return networkReady ? layers[0] : 0
    }

    //% group="Network"
    //% block="AI output count"
    export function outputCount(): number {
        return networkReady ? layers[layers.length - 1] : 0
    }

    //% group="Network"
    //% block="AI layer count"
    export function layerCount(): number {
        return layers.length
    }

    //% group="Training"
    //% block="AI optimizer step count"
    export function getOptimizerStepCount(): number {
        return optimizerStepCount
    }

    let scheduleSteps = 0
    let warmSteps = 0
    let currentRate = 0

    //% group="Training"
    //% block="AI cosine schedule total steps $steps warmup $warmup"
    export function cosineSchedule(steps: number, warmup: number) {
        if (!finite(steps) || !finite(warmup)) return
        scheduleSteps = Math.max(0,Math.floor(steps))
        warmSteps = Math.max(0,Math.min(scheduleSteps-1,Math.floor(warmup)))
    }

    //% group="Training"
    //% block="AI last effective rate"
    export function effectiveRate(): number { return currentRate }

    //% group="Training"
    //% block="configure adaptive descent minimum rate $minimum maximum rate $maximum"
    export function configureAdaptiveDescent(minimum: number, maximum: number): void {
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

    //% group="Training"
    //% block="enable adaptive descent"
    export function enableAdaptiveDescent(): void {
        adaptiveEnabled = true
        resetAdaptiveCounters()
        lastError = ""
    }

    //% group="Training"
    //% block="disable adaptive descent"
    export function disableAdaptiveDescent(): void {
        adaptiveEnabled = false
        adaptiveBadChecks = 0
        adaptiveCooldownLeft = 0
    }

    //% group="Training"
    //% block="AI adaptive descent enabled"
    export function isAdaptiveDescentEnabled(): boolean {
        return adaptiveEnabled
    }

    //% group="Training"
    //% block="AI adaptive learning rate"
    export function getAdaptiveRate(): number {
        return learningRate
    }

    //% group="Training"
    //% block="AI adaptive best validation loss"
    export function getAdaptiveBestLoss(): number {
        return adaptiveBestLoss
    }

    //% group="Training"
    //% block="AI adaptive improvement count"
    export function getAdaptiveImprovementCount(): number {
        return adaptiveImprovements
    }

    //% group="Training"
    //% block="AI adaptive regression count"
    export function getAdaptiveRegressionCount(): number {
        return adaptiveRegressions
    }

    //% group="Training"
    //% block="AI adaptive rollback count"
    export function getAdaptiveRollbackCount(): number {
        return adaptiveRollbacks
    }

    //% group="Network"
    //% block="AI check parameter count $sizes"
    export function estimateParameters(sizes: string): number {
        return countShape(parseValues(sizes))
    }

    //% group="Network"
    //% block="AI initialize deep classifier $sizes"
    export function deepClassifier(sizes: string): boolean {
        if (!estimateParameters(sizes)) return fail("Invalid network dimensions or parameter budget")
        let automatic = saveEnabled
        saveEnabled = false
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
        saveEnabled = automatic
        markChanged()
        return true
    }

    function hot(index: number, size: number): number[] {
        let row = zeros(size)
        row[index] = 1
        return row
    }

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

    //% group="Vision"
    //% block="AI teach sprite $picture class $index grid $side background $bg colors $colors"
    export function teachSprite(picture: Image,index: number,side: number,bg: number,colors: boolean): boolean {
        if (outputMode!=OutputMode.Classification || outputCount()<2 || index<0 || index>=outputCount() || index!=Math.floor(index))
            return fail("Use a multiclass network and a valid class index")
        let x=spriteFeatures(picture,side,bg,colors)
        return x.length>0 && trainNumbers(x,hot(index,outputCount()))
    }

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

    let targetNet: number[]=[]
    let states: number[][]=[]
    let future: number[][]=[]
    let moves: number[]=[]
    let rewards: number[]=[]
    let terminals: boolean[]=[]
    let writeAt=0
    let capacityD=0
    let syncPeriod=0
    let updatesD=0
    let gammaD=0.99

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

    //% group="Deep RL"
    //% block="AI enable Double DQN capacity $capacity discount $discount sync steps $period"
    export function enableDQN(capacity: number,discount: number,period: number): boolean {
        if (!networkReady || outputCount()<2 || capacity<1 || capacity>8192 || capacity!=Math.floor(capacity) ||
            !finite(discount) || discount<0 || discount>1 || !finite(period) || period<1 || period!=Math.floor(period))
            return fail("Check model, actions, capacity, discount and sync period")
        flushBatch()
        setOutputMode(OutputMode.Linear)
        clearTransitions()
        targetNet=cloneNumbers(theta)
        capacityD=capacity
        gammaD=discount
        syncPeriod=period
        lastError=""
        return true
    }

    function validState(x: number[]): boolean {
        if (!x || x.length!=inputCount()) return false
        for (let n of x) if (!finite(n)) return false
        return true
    }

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

    //% group="Deep RL"
    //% block="AI deep replay size"
    export function transitionCount(): number { return moves.length }

    //% group="Deep RL"
    //% block="AI train Double DQN samples $samples"
    export function trainDQN(samples: number): boolean {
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
        if (updatesD%syncPeriod==0) for (let j=0;j<theta.length;j++) targetNet[j]=theta[j]
        lastError=""
        markChanged()
        return true
    }

    function languageOK(alphabet: string,context: number): boolean {
        if (!alphabet || alphabet.length<2 || alphabet.length>96 || context<1 || context>32 || context!=Math.floor(context)) return false
        for (let i=0;i<alphabet.length;i++) if (alphabet.indexOf(alphabet.charAt(i))!=i) return false
        return true
    }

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

    game.onUpdateInterval(1000, function () {
        if (!saveEnabled) return

        if (saveMode == AutoSaveMode.EveryInterval) {
            if (!dirty) return
            elapsedSeconds++
            if (elapsedSeconds >= saveInterval) {
                elapsedSeconds = 0
                saveAI()
            }
        }
    })
}
