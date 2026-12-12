
// ArcadeAI Optimizers + Validation/Test Edition

namespace ArcadeAI {
    export enum AutoSaveMode {
        EveryLearningUpdate,
        EveryInterval
    }

    export enum Optimizer {
        SGD,
        Momentum,
        Adam,
        RMSProp
    }

    let layers: number[] = []
    let weights: number[][][] = []
    let biases: number[][] = []
    let learningRate = 0.1
    let networkReady = false

    let saveEnabled = false
    let saveMode = AutoSaveMode.EveryInterval
    let saveInterval = 10
    let elapsedSeconds = 0
    let dirty = false
    let storageKey = "ArcadeAI.Network"

    let batchSize = 8
    let batchCount = 0
    let batchLossTotal = 0
    let lastLoss = 0
    let batchWeights: number[][][] = []
    let batchBiases: number[][] = []

    let optimizer = Optimizer.Adam
    let momentum = 0.85
    let beta1 = 0.9
    let beta2 = 0.999
    let optimizerEpsilon = 0.000001
    let gradientClip = 1
    let optimizerStepCount = 0
    let firstWeights: number[][][] = []
    let secondWeights: number[][][] = []
    let firstBiases: number[][] = []
    let secondBiases: number[][] = []
    let lastGradientMagnitude = 0
    let optimizerFirstResult = 0
    let optimizerSecondResult = 0
    let optimizerUpdateResult = 0

    let bestWeights: number[][][] = []
    let bestBiases: number[][] = []
    let bestScore = 999999999
    let bestModelReady = false

    // Separate datasets
    let trainingInputs: string[] = []
    let trainingTargets: string[] = []
    let validationInputs: string[] = []
    let validationTargets: string[] = []
    let testInputs: string[] = []
    let testTargets: string[] = []

    let validationLoss = -1
    let validationAccuracy = -1
    let testLoss = -1
    let testAccuracy = -1

    let activationBuffers: number[][] = []
    let deltaBuffers: number[][] = []

    let replayInputs: string[] = []
    let replayTargets: string[] = []
    let replayCapacity = 100

    let qStates: string[] = []
    let qValues: number[][] = []

    function sigmoid(x: number): number {
        if (x < -20) x = -20
        if (x > 20) x = 20
        return 1 / (1 + Math.exp(-x))
    }

    function randomWeight(): number {
        return (Math.random() * 2 - 1) * 0.5
    }

    function parseValues(data: string): number[] {
        let result: number[] = []
        let parts = data.split(",")

        for (let i = 0; i < parts.length; i++) {
            let value = parseFloat(parts[i])
            if (isNaN(value)) return []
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

    //% block="create AI network with layers $sizes"
    //% sizes.defl="2,8,2"
    export function createNetwork(sizes: string): void {
        let newLayers: number[] = []
        let parts = sizes.split(",")

        if (parts.length < 2 || parts.length > 6) return

        for (let i = 0; i < parts.length; i++) {
            let amount = parseInt(parts[i])

            if (isNaN(amount) || amount < 1 || amount > 784) {
                return
            }

            newLayers.push(amount)
        }

        layers = newLayers
        weights = []
        biases = []

        for (let l = 1; l < layers.length; l++) {
            let layerWeights: number[][] = []
            let layerBiases: number[] = []

            for (let n = 0; n < layers[l]; n++) {
                let row: number[] = []

                for (let p = 0; p < layers[l - 1]; p++) {
                    row.push(randomWeight())
                }

                layerWeights.push(row)
                layerBiases.push(randomWeight())
            }

            weights.push(layerWeights)
            biases.push(layerBiases)
        }

        networkReady = true
        buildWorkspaces()
        resetBatch()
        resetOptimizerState()
        clearBestWeights()
        clearDatasets()
        dirty = true
    }

    // OPTIMIZER SETTINGS

    //% block="set AI learning rate $rate"
    //% rate.defl=0.1
    export function setLearningRate(rate: number): void {
        learningRate = Math.max(0.00001, Math.min(1, rate))
    }

    //% block="set AI optimizer $method"
    //% method.defl=2
    export function setOptimizer(method: number): void {
        if (method <= 0) optimizer = Optimizer.SGD
        else if (method == 1) optimizer = Optimizer.Momentum
        else if (method == 2) optimizer = Optimizer.Adam
        else optimizer = Optimizer.RMSProp

        resetOptimizerState()
    }

    //% block="set AI momentum $value"
    //% value.defl=0.85
    export function setMomentum(value: number): void {
        momentum = Math.max(0, Math.min(0.99, value))
    }

    //% block="set AI Adam beta one $value"
    //% value.defl=0.9
    export function setBeta1(value: number): void {
        beta1 = Math.max(0.5, Math.min(0.9999, value))
    }

    //% block="set AI Adam beta two $value"
    //% value.defl=0.999
    export function setBeta2(value: number): void {
        beta2 = Math.max(0.5, Math.min(0.99999, value))
    }

    //% block="set AI optimizer epsilon $value"
    //% value.defl=0.000001
    export function setOptimizerEpsilon(value: number): void {
        optimizerEpsilon = Math.max(0.000000001, value)
    }

    //% block="set AI gradient clip $value"
    //% value.defl=1
    export function setGradientClip(value: number): void {
        gradientClip = Math.max(0, value)
    }

    function resetOptimizerState(): void {
        if (!networkReady) return

        firstWeights = makeGradientWeights()
        secondWeights = makeGradientWeights()
        firstBiases = makeGradientBiases()
        secondBiases = makeGradientBiases()
        optimizerStepCount = 0
    }

    // BEST WEIGHTS

    function clearBestWeights(): void {
        bestWeights = []
        bestBiases = []
        bestScore = 999999999
        bestModelReady = false
    }

    function copyWeights(source: number[][][]): number[][][] {
        let result: number[][][] = []

        for (let l = 0; l < source.length; l++) {
            let rows: number[][] = []

            for (let n = 0; n < source[l].length; n++) {
                let row: number[] = []

                for (let p = 0; p < source[l][n].length; p++) {
                    row.push(source[l][n][p])
                }

                rows.push(row)
            }

            result.push(rows)
        }

        return result
    }

    function copyBiases(source: number[][]): number[][] {
        let result: number[][] = []

        for (let l = 0; l < source.length; l++) {
            let row: number[] = []

            for (let n = 0; n < source[l].length; n++) {
                row.push(source[l][n])
            }

            result.push(row)
        }

        return result
    }

    // Lower score is better.
    // Validation loss should be used as the score.

    //% block="AI consider best weights with score $score"
    export function considerBestWeights(score: number): boolean {
        if (!networkReady || isNaN(score) || score < 0 ||
            score >= bestScore) return false

        bestWeights = copyWeights(weights)
        bestBiases = copyBiases(biases)
        bestScore = score
        bestModelReady = true

        return true
    }

    //% block="AI restore best weights"
    export function restoreBestWeights(): boolean {
        if (!networkReady || !bestModelReady) return false

        weights = copyWeights(bestWeights)
        biases = copyBiases(bestBiases)

        resetBatch()
        resetOptimizerState()
        markChanged()

        return true
    }

    //% block="AI best score"
    export function getBestScore(): number {
        return bestScore
    }

    //% block="AI has best weights"
    export function hasBestWeights(): boolean {
        return bestModelReady
    }

    //% block="AI last gradient magnitude"
    export function getGradientMagnitude(): number {
        return lastGradientMagnitude
    }

    // DATASET MANAGEMENT

    function clearDatasets(): void {
        trainingInputs = []
        trainingTargets = []
        validationInputs = []
        validationTargets = []
        testInputs = []
        testTargets = []

        validationLoss = -1
        validationAccuracy = -1
        testLoss = -1
        testAccuracy = -1
    }

    function addDatasetExample(
        inputs: string[],
        targets: string[],
        input: string,
        target: string
    ): boolean {
        if (!networkReady) return false

        let x = parseValues(input)
        let y = parseValues(target)

        if (x.length != layers[0]) return false
        if (y.length != layers[layers.length - 1]) return false
        if (inputs.length >= 2000) return false

        inputs.push(input)
        targets.push(target)

        return true
    }

    //% block="AI add training example inputs $input target $target"
    export function addTrainingExample(
        input: string,
        target: string
    ): boolean {
        return addDatasetExample(
            trainingInputs, trainingTargets, input, target
        )
    }

    //% block="AI add validation example inputs $input target $target"
    export function addValidationExample(
        input: string,
        target: string
    ): boolean {
        return addDatasetExample(
            validationInputs, validationTargets, input, target
        )
    }

    //% block="AI add test example inputs $input target $target"
    export function addTestExample(
        input: string,
        target: string
    ): boolean {
        return addDatasetExample(
            testInputs, testTargets, input, target
        )
    }

    //% block="AI clear all datasets"
    export function clearAllDatasets(): void {
        clearDatasets()
    }

    //% block="AI training example count"
    export function trainingExampleCount(): number {
        return trainingInputs.length
    }

    //% block="AI validation example count"
    export function validationExampleCount(): number {
        return validationInputs.length
    }

    //% block="AI test example count"
    export function testExampleCount(): number {
        return testInputs.length
    }

    // TRAINING DATASET EPOCH

    //% block="AI train one dataset epoch"
    export function trainDatasetEpoch(): boolean {
        if (!networkReady || trainingInputs.length == 0) return false

        let order: number[] = []

        for (let i = 0; i < trainingInputs.length; i++) {
            order.push(i)
        }

        // Shuffle training examples.
        for (let i = order.length - 1; i > 0; i--) {
            let j = Math.randomRange(0, i)
            let temp = order[i]
            order[i] = order[j]
            order[j] = temp
        }

        for (let i = 0; i < order.length; i++) {
            let index = order[i]

            trainBatchExample(
                trainingInputs[index],
                trainingTargets[index]
            )
        }

        flushBatch()
        return true
    }

    // EVALUATION

    function evaluateDataset(
        inputs: string[],
        targets: string[]
    ): number {
        if (!networkReady || inputs.length == 0) return -1

        let totalLoss = 0
        let valid = 0

        for (let i = 0; i < inputs.length; i++) {
            let x = parseValues(inputs[i])
            let y = parseValues(targets[i])

            if (x.length != layers[0] ||
                y.length != layers[layers.length - 1]) {
                continue
            }

            let result = forward(x)
            let output = result[result.length - 1]

            for (let n = 0; n < output.length; n++) {
                let error = y[n] - output[n]
                totalLoss += error * error / output.length
            }

            valid++
        }

        if (valid == 0) return -1

        return totalLoss / valid
    }

    function datasetAccuracy(
        inputs: string[],
        targets: string[]
    ): number {
        if (!networkReady || inputs.length == 0) return -1

        let correct = 0
        let valid = 0

        for (let i = 0; i < inputs.length; i++) {
            let x = parseValues(inputs[i])
            let y = parseValues(targets[i])

            if (x.length != layers[0] ||
                y.length != layers[layers.length - 1]) {
                continue
            }

            let result = forward(x)
            let output = result[result.length - 1]

            let predicted = 0
            let expected = 0

            for (let n = 1; n < output.length; n++) {
                if (output[n] > output[predicted]) predicted = n
            }

            for (let n = 1; n < y.length; n++) {
                if (y[n] > y[expected]) expected = n
            }

            if (predicted == expected) correct++
            valid++
        }

        if (valid == 0) return -1

        return correct / valid
    }

    // Validation evaluation automatically tracks best weights.
    // It does not train the network.

    //% block="AI evaluate validation dataset"
    export function evaluateValidation(): number {
        validationLoss = evaluateDataset(
            validationInputs, validationTargets
        )

        validationAccuracy = datasetAccuracy(
            validationInputs, validationTargets
        )

        if (validationLoss >= 0) {
            considerBestWeights(validationLoss)
        }

        return validationLoss
    }

    // Test evaluation never updates best weights.
    // It never trains the network.

    //% block="AI evaluate test dataset"
    export function evaluateTest(): number {
        testLoss = evaluateDataset(testInputs, testTargets)

        testAccuracy = datasetAccuracy(
            testInputs, testTargets
        )

        return testLoss
    }

    //% block="AI validation loss"
    export function getValidationLoss(): number {
        return validationLoss
    }

    //% block="AI validation accuracy"
    export function getValidationAccuracy(): number {
        return validationAccuracy
    }

    //% block="AI test loss"
    export function getTestLoss(): number {
        return testLoss
    }

    //% block="AI test accuracy"
    export function getTestAccuracy(): number {
        return testAccuracy
    }

    // FORWARD PROPAGATION

    function buildWorkspaces(): void {
        activationBuffers = []
        deltaBuffers = []

        let inputBuffer: number[] = []

        for (let i = 0; i < layers[0]; i++) {
            inputBuffer.push(0)
        }

        activationBuffers.push(inputBuffer)

        for (let l = 1; l < layers.length; l++) {
            let activation: number[] = []
            let delta: number[] = []

            for (let n = 0; n < layers[l]; n++) {
                activation.push(0)
                delta.push(0)
            }

            activationBuffers.push(activation)
            deltaBuffers.push(delta)
        }
    }

    function forward(input: number[]): number[][] {
        activationBuffers[0] = input

        for (let l = 0; l < weights.length; l++) {
            let previous = activationBuffers[l]
            let current = activationBuffers[l + 1]

            for (let n = 0; n < weights[l].length; n++) {
                let sum = biases[l][n]
                let row = weights[l][n]

                for (let p = 0; p < row.length; p++) {
                    sum += row[p] * previous[p]
                }

                current[n] = sigmoid(sum)
            }
        }

        return activationBuffers
    }

    // PREDICTION

    //% block="AI predict from inputs $input"
    //% input.defl="0,1"
    export function predict(input: string): string {
        if (!networkReady) return ""

        let values = parseValues(input)

        if (values.length != layers[0]) return ""

        let result = forward(values)
        return result[result.length - 1].join(",")
    }

    //% block="AI predict highest output from inputs $input"
    export function predictClass(input: string): number {
        if (!networkReady) return -1

        let values = parseValues(input)

        if (values.length != layers[0]) return -1

        let output = forward(values)
        let result = output[output.length - 1]

        let best = 0

        for (let i = 1; i < result.length; i++) {
            if (result[i] > result[best]) best = i
        }

        return best
    }

    // GRADIENT CALCULATION

    function calculateGradients(
        input: number[],
        expected: number[],
        gradientWeights: number[][][],
        gradientBiases: number[][]
    ): number {
        let activations = forward(input)
        let deltas = deltaBuffers

        let last = weights.length - 1
        let loss = 0

        for (let n = 0; n < layers[last + 1]; n++) {
            let output = activations[last + 1][n]
            let error = expected[n] - output

            loss += error * error
            deltas[last][n] =
                error * output * (1 - output)
        }

        loss = loss / expected.length

        for (let l = last - 1; l >= 0; l--) {
            for (let n = 0; n < layers[l + 1]; n++) {
                let error = 0

                for (let next = 0; next < layers[l + 2]; next++) {
                    error += weights[l + 1][next][n] *
                        deltas[l + 1][next]
                }

                let output = activations[l + 1][n]

                deltas[l][n] =
                    error * output * (1 - output)
            }
        }

        for (let l = 0; l < weights.length; l++) {
            for (let n = 0; n < weights[l].length; n++) {
                gradientBiases[l][n] += deltas[l][n]

                for (let p = 0; p < weights[l][n].length; p++) {
                    gradientWeights[l][n][p] +=
                        deltas[l][n] * activations[l][p]
                }
            }
        }

        return loss
    }

    function makeGradientWeights(): number[][][] {
        let result: number[][][] = []

        for (let l = 0; l < weights.length; l++) {
            let rows: number[][] = []

            for (let n = 0; n < weights[l].length; n++) {
                let row: number[] = []

                for (let p = 0; p < weights[l][n].length; p++) {
                    row.push(0)
                }

                rows.push(row)
            }

            result.push(rows)
        }

        return result
    }

    function makeGradientBiases(): number[][] {
        let result: number[][] = []

        for (let l = 0; l < weights.length; l++) {
            let row: number[] = []

            for (let n = 0; n < weights[l].length; n++) {
                row.push(0)
            }

            result.push(row)
        }

        return result
    }

    // OPTIMIZER ENGINE

    function applyOptimizerStep(count: number): void {
        if (firstWeights.length != weights.length) {
            resetOptimizerState()
        }

        optimizerStepCount++

        let squaredTotal = 0
        let parameterCount = 0

        for (let l = 0; l < weights.length; l++) {
            for (let n = 0; n < weights[l].length; n++) {
                let g = batchBiases[l][n] / count

                if (gradientClip > 0) {
                    g = Math.max(
                        -gradientClip,
                        Math.min(gradientClip, g)
                    )
                }

                squaredTotal += g * g
                parameterCount++

                optimizerUpdate(
                    g, firstBiases[l][n], secondBiases[l][n]
                )

                firstBiases[l][n] = optimizerFirstResult
                secondBiases[l][n] = optimizerSecondResult
                biases[l][n] += learningRate * optimizerUpdateResult

                for (let p = 0; p < weights[l][n].length; p++) {
                    g = batchWeights[l][n][p] / count

                    if (gradientClip > 0) {
                        g = Math.max(
                            -gradientClip,
                            Math.min(gradientClip, g)
                        )
                    }

                    squaredTotal += g * g
                    parameterCount++

                    optimizerUpdate(
                        g,
                        firstWeights[l][n][p],
                        secondWeights[l][n][p]
                    )

                    firstWeights[l][n][p] = optimizerFirstResult
                    secondWeights[l][n][p] = optimizerSecondResult
                    weights[l][n][p] += learningRate * optimizerUpdateResult
                }
            }
        }

        lastGradientMagnitude = Math.sqrt(
            squaredTotal / Math.max(1, parameterCount)
        )
    }

    function optimizerUpdate(
        g: number,
        first: number,
        second: number
    ): void {
        optimizerFirstResult = first
        optimizerSecondResult = second
        optimizerUpdateResult = g

        if (optimizer == Optimizer.SGD) return

        if (optimizer == Optimizer.Momentum) {
            optimizerFirstResult = momentum * first + g
            optimizerUpdateResult = optimizerFirstResult
            return
        }

        if (optimizer == Optimizer.RMSProp) {
            optimizerSecondResult =
                beta2 * second + (1 - beta2) * g * g

            optimizerUpdateResult =
                g / (Math.sqrt(optimizerSecondResult) + optimizerEpsilon)

            return
        }

        optimizerFirstResult =
            beta1 * first + (1 - beta1) * g

        optimizerSecondResult =
            beta2 * second + (1 - beta2) * g * g

        let correctedFirst =
            optimizerFirstResult /
            (1 - Math.pow(beta1, optimizerStepCount))

        let correctedSecond =
            optimizerSecondResult /
            (1 - Math.pow(beta2, optimizerStepCount))

        optimizerUpdateResult =
            correctedFirst /
            (Math.sqrt(correctedSecond) + optimizerEpsilon)
    }

    // NORMAL TRAINING

    //% block="train AI with inputs $input expected outputs $target"
    export function train(input: string, target: string): void {
        if (!networkReady) return

        let values = parseValues(input)
        let expected = parseValues(target)

        if (values.length != layers[0]) return
        if (expected.length != layers[layers.length - 1]) return

        flushBatch()
        resetBatch()

        lastLoss = calculateGradients(
            values, expected, batchWeights, batchBiases
        )

        applyOptimizerStep(1)
        resetBatch()
        markChanged()
    }

    // MINI-BATCH TRAINING

    function resetBatch(): void {
        let rebuild = batchWeights.length != weights.length ||
            batchBiases.length != weights.length

        if (!rebuild) {
            for (let l = 0; l < weights.length; l++) {
                if (batchWeights[l].length != weights[l].length ||
                    batchBiases[l].length != weights[l].length) {
                    rebuild = true
                    break
                }

                for (let n = 0; n < weights[l].length; n++) {
                    if (batchWeights[l][n].length != weights[l][n].length) {
                        rebuild = true
                        break
                    }
                }

                if (rebuild) break
            }
        }

        if (rebuild) {
            batchWeights = makeGradientWeights()
            batchBiases = makeGradientBiases()
        } else {
            for (let l = 0; l < batchWeights.length; l++) {
                for (let n = 0; n < batchWeights[l].length; n++) {
                    batchBiases[l][n] = 0

                    for (let p = 0; p < batchWeights[l][n].length; p++) {
                        batchWeights[l][n][p] = 0
                    }
                }
            }
        }

        batchCount = 0
        batchLossTotal = 0
    }

    //% block="set AI batch size $size"
    export function setBatchSize(size: number): void {
        flushBatch()
        batchSize = Math.max(1, Math.min(64, Math.floor(size)))
    }

    //% block="train AI batch example inputs $input expected outputs $target"
    export function trainBatchExample(
        input: string,
        target: string
    ): void {
        if (!networkReady) return

        let values = parseValues(input)
        let expected = parseValues(target)

        if (values.length != layers[0]) return
        if (expected.length != layers[layers.length - 1]) return

        let loss = calculateGradients(
            values, expected, batchWeights, batchBiases
        )

        batchCount++
        batchLossTotal += loss
        lastLoss = batchLossTotal / batchCount

        if (batchCount >= batchSize) {
            flushBatch()
        }
    }

    //% block="apply AI batch"
    export function flushBatch(): boolean {
        if (!networkReady || batchCount == 0) return false

        let count = batchCount

        applyOptimizerStep(count)
        resetBatch()
        markChanged()

        return true
    }

    //% block="AI current loss"
    export function getLoss(): number {
        return lastLoss
    }

    //% block="AI pending batch examples"
    export function getBatchCount(): number {
        return batchCount
    }

    // IMAGE INPUT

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
                let sourceX = Math.floor(
                    x * picture.width / targetWidth
                )

                let sourceY = Math.floor(
                    y * picture.height / targetHeight
                )

                let pixel = picture.getPixel(sourceX, sourceY)
                result.push(pixel / 15)
            }
        }

        return result.join(",")
    }

    // INPUT AUGMENTATION

    //% block="augment AI inputs $input noise $noise"
    export function augmentInputs(
        input: string,
        noise: number
    ): string {
        let values = parseValues(input)

        if (values.length == 0) return ""

        noise = Math.max(0, Math.min(0.5, noise))

        for (let i = 0; i < values.length; i++) {
            values[i] += (Math.random() * 2 - 1) * noise
            values[i] = Math.max(0, Math.min(1, values[i]))
        }

        return values.join(",")
    }

    // SELF-SUPERVISED RECONSTRUCTION

    //% block="self train AI to reconstruct inputs $input"
    export function selfTrain(input: string): void {
        if (!networkReady) return

        let values = parseValues(input)

        if (values.length != layers[0]) return
        if (values.length != layers[layers.length - 1]) return

        trainBatchExample(input, input)
    }

    // EXPERIENCE REPLAY

    //% block="set AI replay capacity $capacity"
    export function setReplayCapacity(capacity: number): void {
        replayCapacity = Math.max(1, Math.min(500, capacity))

        while (replayInputs.length > replayCapacity) {
            replayInputs.shift()
            replayTargets.shift()
        }
    }

    //% block="remember AI example inputs $input target $target"
    export function rememberExample(
        input: string,
        target: string
    ): void {
        if (replayInputs.length >= replayCapacity) {
            replayInputs.shift()
            replayTargets.shift()
        }

        replayInputs.push(input)
        replayTargets.push(target)
    }

    //% block="train AI from replay memory examples $amount"
    export function replayTrain(amount: number): void {
        if (!networkReady) return

        amount = Math.max(0, Math.min(100, amount))

        for (let i = 0; i < amount; i++) {
            if (replayInputs.length == 0) return

            let index = randint(0, replayInputs.length - 1)

            trainBatchExample(
                replayInputs[index],
                replayTargets[index]
            )
        }
    }

    //% block="AI replay memory size"
    export function replaySize(): number {
        return replayInputs.length
    }

    // TABULAR REINFORCEMENT LEARNING

    function getStateIndex(state: string, actions: number): number {
        for (let i = 0; i < qStates.length; i++) {
            if (qStates[i] == state) return i
        }

        qStates.push(state)

        let values: number[] = []

        for (let i = 0; i < actions; i++) {
            values.push(0)
        }

        qValues.push(values)

        return qStates.length - 1
    }

    //% block="AI choose action in state $state actions $actions exploration $epsilon"
    export function chooseAction(
        state: string,
        actions: number,
        epsilon: number
    ): number {
        actions = Math.max(1, Math.min(32, actions))
        epsilon = Math.max(0, Math.min(1, epsilon))

        let index = getStateIndex(state, actions)

        if (qValues[index].length != actions) return 0

        if (Math.random() < epsilon) {
            return randint(0, actions - 1)
        }

        let best = 0

        for (let i = 1; i < actions; i++) {
            if (qValues[index][i] > qValues[index][best]) {
                best = i
            }
        }

        return best
    }

    //% block="AI learn reward state $state action $action reward $reward next state $nextState alpha $alpha gamma $gamma"
    export function learnReward(
        state: string,
        action: number,
        reward: number,
        nextState: string,
        alpha: number,
        gamma: number
    ): void {
        let actions = 4

        let current = getStateIndex(state, actions)
        let next = getStateIndex(nextState, actions)

        if (action < 0 || action >= actions) return

        let bestNext = qValues[next][0]

        for (let i = 1; i < actions; i++) {
            if (qValues[next][i] > bestNext) {
                bestNext = qValues[next][i]
            }
        }

        alpha = Math.max(0, Math.min(1, alpha))
        gamma = Math.max(0, Math.min(1, gamma))

        let oldValue = qValues[current][action]

        qValues[current][action] =
            oldValue + alpha *
            (reward + gamma * bestNext - oldValue)
    }

    // AUTOMATIC SAVING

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

    //% block="disable AI auto save"
    export function disableAutoSave(): void {
        saveEnabled = false
    }

    //% block="set AI save storage key $key"
    export function setStorageKey(key: string): void {
        storageKey = key
    }

    //% block="save AI now"
    export function saveAI(): boolean {
        if (!networkReady || !dirty) return false

        let data = "ARCADEAI2|"
        data += layers.join(",") + "|"

        for (let l = 0; l < weights.length; l++) {
            for (let n = 0; n < weights[l].length; n++) {
                data += biases[l][n] + ","

                for (let p = 0; p < weights[l][n].length; p++) {
                    data += weights[l][n][p] + ","
                }
            }
        }

        if (data.length > 7840) return false

        settings.writeString(storageKey, data)
        dirty = false

        return true
    }

    //% block="load saved AI"
    export function loadAI(): boolean {
        let data = settings.readString(storageKey)

        if (!data || data.length < 10) return false

        let sections = data.split("|")

        if (sections.length != 3) return false
        if (sections[0] != "ARCADEAI2") return false

        let newLayers = parseValues(sections[1])

        if (newLayers.length < 2 || newLayers.length > 6) return false

        for (let i = 0; i < newLayers.length; i++) {
            if (newLayers[i] < 1 || newLayers[i] > 784) return false
        }

        let values = sections[2].split(",")
        let position = 0

        let newWeights: number[][][] = []
        let newBiases: number[][] = []

        for (let l = 1; l < newLayers.length; l++) {
            let layerWeights: number[][] = []
            let layerBiases: number[] = []

            for (let n = 0; n < newLayers[l]; n++) {
                if (position >= values.length - 1) return false

                let bias = parseFloat(values[position++])

                if (isNaN(bias)) return false

                layerBiases.push(bias)

                let row: number[] = []

                for (let p = 0; p < newLayers[l - 1]; p++) {
                    if (position >= values.length - 1) return false

                    let weight = parseFloat(values[position++])

                    if (isNaN(weight)) return false

                    row.push(weight)
                }

                layerWeights.push(row)
            }

            newWeights.push(layerWeights)
            newBiases.push(layerBiases)
        }

        layers = newLayers
        weights = newWeights
        biases = newBiases

        networkReady = true
        dirty = false

        buildWorkspaces()
        resetBatch()
        resetOptimizerState()
        clearBestWeights()
        clearDatasets()

        return true
    }

    //% block="AI has saved data"
    export function hasSavedAI(): boolean {
        let data = settings.readString(storageKey)
        return !!data && data.length > 0
    }

    // INFORMATION

    //% block="AI is ready"
    export function isReady(): boolean {
        return networkReady
    }

    //% block="AI input count"
    export function inputCount(): number {
        if (!networkReady) return 0
        return layers[0]
    }

    //% block="AI output count"
    export function outputCount(): number {
        if (!networkReady) return 0
        return layers[layers.length - 1]
    }

    // AUTO SAVE TIMER

    game.onUpdateInterval(1000, function () {
        if (!saveEnabled) return

        if (saveMode == AutoSaveMode.EveryInterval) {
            elapsedSeconds++

            if (elapsedSeconds >= saveInterval) {
                elapsedSeconds = 0
                saveAI()
            }
        }
    })
}
