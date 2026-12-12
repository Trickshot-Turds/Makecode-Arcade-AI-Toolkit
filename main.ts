
namespace ArcadeAI {
    export enum AutoSaveMode {
        EveryLearningUpdate,
        EveryInterval
    }

    let layers: number[] = []
    let weights: number[][][] = []
    let biases: number[][] = []
    let learningRate = 0.1

    let saveEnabled = false
    let saveMode = AutoSaveMode.EveryLearningUpdate
    let saveInterval = 10
    let elapsedSeconds = 0
    let dirty = false

    let storageKey = "ArcadeAI.Network"
    let networkReady = false

    function sigmoid(x: number): number {
        if (x < -20) x = -20
        if (x > 20) x = 20
        return 1 / (1 + Math.exp(-x))
    }

    function randomWeight(): number {
        return Math.random() * 2 - 1
    }

    //% block="create AI network with layers $sizes"
    //% sizes.defl="2,4,2"
    export function createNetwork(sizes: string): void {
        layers = []
        let parts = sizes.split(",")

        for (let i = 0; i < parts.length; i++) {
            let amount = parseInt(parts[i])
            if (amount < 1 || amount > 128) return
            layers.push(amount)
        }

        if (layers.length < 2) return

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
        dirty = true
    }

    //% block="set AI learning rate $rate"
    //% rate.defl=0.1
    export function setLearningRate(rate: number): void {
        learningRate = Math.max(0.001, Math.min(1, rate))
    }

    function forward(input: number): number[][] {
        let activations: number[][] = []
        activations.push(input as any)

        for (let l = 0; l < weights.length; l++) {
            let previous = activations[l]
            let current: number[] = []

            for (let n = 0; n < weights[l].length; n++) {
                let sum = biases[l][n]

                for (let p = 0; p < previous.length; p++) {
                    sum += weights[l][n][p] * previous[p]
                }

                current.push(sigmoid(sum))
            }

            activations.push(current)
        }

        return activations
    }

    //% block="AI predict from inputs $input"
    //% input.defl="0,1"
    export function predict(input: string): string {
        if (!networkReady) return ""

        let values: number[] = []
        let parts = input.split(",")

        for (let i = 0; i < parts.length; i++) {
            values.push(parseFloat(parts[i]) || 0)
        }

        if (values.length != layers[0]) return ""

        let result = forward(values)
        return result[result.length - 1].join(",")
    }

    //% block="train AI with inputs $input expected outputs $target"
    //% input.defl="0,1"
    //% target.defl="1,0"
    export function train(input: string, target: string): void {
        if (!networkReady) return

        let values: number[] = []
        let expected: number[] = []

        let a = input.split(",")
        let b = target.split(",")

        for (let i = 0; i < a.length; i++) {
            values.push(parseFloat(a[i]) || 0)
        }

        for (let i = 0; i < b.length; i++) {
            expected.push(parseFloat(b[i]) || 0)
        }

        if (values.length != layers[0]) return
        if (expected.length != layers[layers.length - 1]) return

        let activations = forward(values)
        let deltas: number[][] = []

        for (let l = 0; l < weights.length; l++) {
            deltas.push([])
        }

        let last = weights.length - 1

        for (let n = 0; n < layers[last + 1]; n++) {
            let output = activations[last + 1][n]
            let error = expected[n] - output
            deltas[last][pushDeltaIndex(n)] =
                error * output * (1 - output)
        }

        for (let l = last - 1; l >= 0; l--) {
            for (let n = 0; n < layers[l + 1]; n++) {
                let error = 0

                for (let next = 0; next < layers[l + 2]; next++) {
                    error += weights[l + 1][next][n] *
                        deltas[l + 1][next]
                }

                let output = activations[l + 1][n]
                deltas[l][n] = error * output * (1 - output)
            }
        }

        for (let l = 0; l < weights.length; l++) {
            for (let n = 0; n < weights[l].length; n++) {
                biases[l][n] += learningRate * deltas[l][n]

                for (let p = 0; p < weights[l][n].length; p++) {
                    weights[l][n][p] +=
                        learningRate * deltas[l][n] *
                        activations[l][p]
                }
            }
        }

        dirty = true

        if (saveEnabled &&
            saveMode == AutoSaveMode.EveryLearningUpdate) {
            saveAI()
        }
    }

    function pushDeltaIndex(index: number): number {
        return index
    }

    //% block="enable AI auto save mode $mode interval $seconds seconds"
    //% seconds.defl=10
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

    //% block="save AI now"
    export function saveAI(): boolean {
        if (!networkReady || !dirty) return false

        let data = "ARCADEAI1|"
        data += layers.join(",") + "|"

        for (let l = 0; l < weights.length; l++) {
            for (let n = 0; n < weights[l].length; n++) {
                data += biases[l][n] + ","
                data += weights[l][n].join(",") + ","
            }
        }

        // Leave room for other game settings.
        if (data.length > 7000) return false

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
        if (sections[0] != "ARCADEAI1") return false

        let savedLayers = sections[1].split(",")
        let newLayers: number[] = []

        for (let i = 0; i < savedLayers.length; i++) {
            let count = parseInt(savedLayers[i])
            if (count < 1 || count > 128) return false
            newLayers.push(count)
        }

        if (newLayers.length < 2) return false

        let values = sections[2].split(",")
        let position = 0
        let newWeights: number[][][] = []
        let newBiases: number[][] = []

        for (let l = 1; l < newLayers.length; l++) {
            let layerWeights: number[][] = []
            let layerBiases: number[] = []

            for (let n = 0; n < newLayers[l]; n++) {
                if (position >= values.length - 1) return false

                layerBiases.push(parseFloat(values[position++]))
                let row: number[] = []

                for (let p = 0; p < newLayers[l - 1]; p++) {
                    if (position >= values.length - 1) return false
                    row.push(parseFloat(values[position++]))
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
        return true
    }

    //% block="AI has saved data"
    export function hasSavedAI(): boolean {
        let data = settings.readString(storageKey)
        return data.length > 0
    }

    //% block="set AI save storage key $key"
    //% key.defl="ArcadeAI.Network"
    export function setStorageKey(key: string): void {
        storageKey = key
    }

    // Run the interval-based auto-save timer.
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
