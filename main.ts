
namespace ArcadeAI {
    export enum AutoSaveMode {
        EveryLearningUpdate,
        EveryInterval
    }

    let layers: number[] = []
    let weights: number[][][] = []
    let biases: number[][] = []
    let learningRate = 0.1
    let networkReady = false

    // MINI-BATCHES
    let batchSize = 8
    let batchCount = 0
    let batchLossTotal = 0
    let lastLoss = 0
    let batchWeights: number[][][] = []
    let batchBiases: number[][] = []

    // WORKSPACES
    let activationBuffers: number[][] = []
    let deltaBuffers: number[][] = []

    // GRADUAL TRAINING
    let gradualActive = false
    let gradualInput = ""
    let gradualTarget = ""
    let gradualRemaining = 0
    let gradualCompleted = 0
    let gradualPerUpdate = 4

    // GRAPH AND METRICS
    let lossHistory: number[] = []
    let accuracyHistory: number[] = []
    let totalTrainingSamples = 0
    let totalCorrect = 0
    let currentAccuracy = 0
    let graphVisible = false
    let graphSprite: Sprite = null
    let graphKind = SpriteKind.create()
    let graphCounter = 0

    // EXPERIENCE REPLAY
    let replayInputs: string[] = []
    let replayTargets: string[] = []
    let replayCapacity = 100

    // REINFORCEMENT LEARNING
    let qStates: string[] = []
    let qValues: number[][] = []

    // AUTO SAVE
    let saveEnabled = false
    let saveMode = AutoSaveMode.EveryInterval
    let saveInterval = 10
    let elapsedSeconds = 0
    let dirty = false
    let storageKey = "ArcadeAI.Network"

    // HELPERS

    function sigmoid(x: number): number {
        if (x < -20) x = -20
        if (x > 20) x = 20
        return 1 / (1 + Math.exp(-x))
    }

    function relu(x: number): number {
        return Math.max(0, x)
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
    //% sizes.defl="2,8,1"
    export function createNetwork(sizes: string): void {
        let newLayers: number[] = []
        let parts = sizes.split(",")

        if (parts.length < 2 || parts.length > 6) return

        for (let i = 0; i < parts.length; i++) {
            let amount = parseInt(parts[i])
            if (isNaN(amount) || amount < 1 || amount > 128) return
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
        dirty = true
    }

    //% block="set AI learning rate $rate"
    //% rate.defl=0.1
    export function setLearningRate(rate: number): void {
        learningRate = Math.max(0.001, Math.min(1, rate))
    }

    // FORWARD PROPAGATION
    // Hidden layers: ReLU
    // Output layer: sigmoid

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
        let lastLayer = weights.length - 1

        for (let l = 0; l < weights.length; l++) {
            let previous = activationBuffers[l]
            let current = activationBuffers[l + 1]

            for (let n = 0; n < weights[l].length; n++) {
                let sum = biases[l][n]
                let row = weights[l][n]

                for (let p = 0; p < row.length; p++) {
                    sum += row[p] * previous[p]
                }

                if (l == lastLayer) {
                    current[n] = sigmoid(sum)
                } else {
                    current[n] = relu(sum)
                }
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

    // METRICS

    function recordMetrics(
        loss: number,
        output: number[],
        expected: number[]
    ): void {
        let correct = false

        if (output.length == 1) {
            correct = (output[0] >= 0.5) ==
                (expected[0] >= 0.5)
        } else {
            let predicted = 0
            let actual = 0

            for (let i = 1; i < output.length; i++) {
                if (output[i] > output[predicted]) predicted = i
                if (expected[i] > expected[actual]) actual = i
            }

            correct = predicted == actual
        }

        totalTrainingSamples++
        if (correct) totalCorrect++

        currentAccuracy =
            totalCorrect / totalTrainingSamples * 100

        lossHistory.push(loss)
        accuracyHistory.push(currentAccuracy)

        if (lossHistory.length > 40) lossHistory.shift()
        if (accuracyHistory.length > 40) accuracyHistory.shift()

        graphCounter++

        if (graphVisible && graphCounter >= 2) {
            graphCounter = 0
            drawTrainingGraph()
        }
    }

    //% block="AI current accuracy percent"
    export function getAccuracy(): number {
        return currentAccuracy
    }

    //% block="AI total training samples"
    export function getTrainingSamples(): number {
        return totalTrainingSamples
    }

    //% block="AI loss history"
    export function getLossHistory(): string {
        return lossHistory.join(",")
    }

    //% block="AI accuracy history"
    export function getAccuracyHistory(): string {
        return accuracyHistory.join(",")
    }

    //% block="reset AI graph history"
    export function resetGraphHistory(): void {
        lossHistory = []
        accuracyHistory = []
        totalTrainingSamples = 0
        totalCorrect = 0
        currentAccuracy = 0
        graphCounter = 0

        if (graphVisible) drawTrainingGraph()
    }

    //% block="AI average loss"
    export function getLoss(): number {
        return lastLoss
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

        // Output layer: sigmoid derivative.

        for (let n = 0; n < layers[last + 1]; n++) {
            let output = activations[last + 1][n]
            let error = expected[n] - output

            loss += error * error
            deltas[last][n] =
                error * output * (1 - output)
        }

        loss = loss / expected.length

        // Hidden layers: ReLU derivative.

        for (let l = last - 1; l >= 0; l--) {
            for (let n = 0; n < layers[l + 1]; n++) {
                let error = 0

                for (let next = 0; next < layers[l + 2]; next++) {
                    error += weights[l + 1][next][n] *
                        deltas[l + 1][next]
                }

                let output = activations[l + 1][n]
                deltas[l][n] = output > 0 ? error : 0
            }
        }

        // Record metrics before the weights change.

        recordMetrics(
            loss,
            activations[last + 1],
            expected
        )

        // Accumulate gradients.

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

    // MINI-BATCH RESET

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

        for (let l = 0; l < weights.length; l++) {
            for (let n = 0; n < weights[l].length; n++) {
                biases[l][n] += learningRate * batchBiases[l][n]

                for (let p = 0; p < weights[l][n].length; p++) {
                    weights[l][n][p] +=
                        learningRate * batchWeights[l][n][p]
                }
            }
        }

        resetBatch()
        markChanged()
    }

    // MINI-BATCH TRAINING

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

        for (let l = 0; l < weights.length; l++) {
            for (let n = 0; n < weights[l].length; n++) {
                biases[l][n] +=
                    learningRate * batchBiases[l][n] / count

                for (let p = 0; p < weights[l][n].length; p++) {
                    weights[l][n][p] +=
                        learningRate * batchWeights[l][n][p] / count
                }
            }
        }

        resetBatch()
        markChanged()
        return true
    }

    //% block="AI pending batch examples"
    export function getBatchCount(): number {
        return batchCount
    }

    // GRADUAL TRAINING

    //% block="set AI gradual training speed examples per update $amount"
    //% amount.defl=4
    export function setGradualSpeed(amount: number): void {
        gradualPerUpdate = Math.max(1, Math.min(100, Math.floor(amount)))
    }

    //% block="train AI gradually inputs $input expected outputs $target repetitions $amount"
    //% input.defl="0,1"
    //% target.defl="0"
    //% amount.defl=1000
    export function trainGradually(
        input: string,
        target: string,
        amount: number
    ): void {
        if (!networkReady) return

        let values = parseValues(input)
        let expected = parseValues(target)

        if (values.length != layers[0]) return
        if (expected.length != layers[layers.length - 1]) return

        gradualInput = input
        gradualTarget = target
        gradualRemaining = Math.max(
            0, Math.min(100000, Math.floor(amount))
        )
        gradualCompleted = 0
        gradualActive = gradualRemaining > 0
    }

    //% block="AI gradual training active"
    export function isGradualTraining(): boolean {
        return gradualActive
    }

    //% block="AI gradual training remaining"
    export function gradualRemainingCount(): number {
        return gradualRemaining
    }

    //% block="AI gradual training completed"
    export function gradualCompletedCount(): number {
        return gradualCompleted
    }

    //% block="stop AI gradual training"
    export function stopGradualTraining(): void {
        gradualActive = false
        gradualRemaining = 0
        flushBatch()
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

    // SELF-SUPERVISED LEARNING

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

    // REINFORCEMENT LEARNING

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

    // IN-GAME GRAPH

    //% block="show AI training graph"
    export function showTrainingGraph(): void {
        graphVisible = true

        if (!graphSprite) {
            let graph = image.create(78, 48)
            graphSprite = sprites.create(graph, graphKind)
            graphSprite.setPosition(43, 27)
            graphSprite.z = 100
            graphSprite.setFlag(SpriteFlag.StayInScreen, true)
        }

        drawTrainingGraph()
    }

    //% block="hide AI training graph"
    export function hideTrainingGraph(): void {
        graphVisible = false

        if (graphSprite) {
            graphSprite.destroy()
            graphSprite = null
        }
    }

    function drawTrainingGraph(): void {
        if (!graphVisible || !graphSprite) return

        let graph = image.create(78, 48)
        graph.fill(1)
        graph.drawRect(0, 0, 78, 48, 15)

        graph.print("L", 2, 2, 2)
        graph.print("A", 2, 13, 7)

        graph.drawLine(12, 12, 75, 12, 13)
        graph.drawLine(12, 24, 75, 24, 13)
        graph.drawLine(12, 36, 75, 36, 13)

        let count = lossHistory.length

        if (count > 1) {
            for (let i = 1; i < count; i++) {
                let x1 = 12 + (i - 1) * 61 / (count - 1)
                let x2 = 12 + i * 61 / (count - 1)

                let loss1 = Math.max(0, Math.min(1, lossHistory[i - 1]))
                let loss2 = Math.max(0, Math.min(1, lossHistory[i]))

                let accuracy1 = Math.max(
                    0, Math.min(100, accuracyHistory[i - 1])
                ) / 100

                let accuracy2 = Math.max(
                    0, Math.min(100, accuracyHistory[i])
                ) / 100

                graph.drawLine(
                    x1,
                    36 - Math.round(loss1 * 24),
                    x2,
                    36 - Math.round(loss2 * 24),
                    2
                )

                graph.drawLine(
                    x1,
                    36 - Math.round(accuracy1 * 24),
                    x2,
                    36 - Math.round(accuracy2 * 24),
                    7
                )
            }
        }

        graphSprite.setImage(graph)
    }

    // AUTO SAVE SETTINGS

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

    // SAVE NETWORK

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

        if (data.length > 7000) return false

        settings.writeString(storageKey, data)
        dirty = false
        return true
    }

    // LOAD NETWORK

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
            if (newLayers[i] < 1 || newLayers[i] > 128) return false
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

    // GRADUAL TRAINING UPDATE
    // Runs a small amount of work every 20 milliseconds.

    game.onUpdateInterval(20, function () {
        if (!gradualActive || !networkReady) return

        let work = Math.min(gradualPerUpdate, gradualRemaining)

        for (let i = 0; i < work; i++) {
            trainBatchExample(gradualInput, gradualTarget)
            gradualRemaining--
            gradualCompleted++
        }

        if (gradualRemaining <= 0) {
            gradualRemaining = 0
            gradualActive = false
            flushBatch()
        }
    })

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
