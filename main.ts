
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

    // AUTO SAVE
    let saveEnabled = false
    let saveMode = AutoSaveMode.EveryInterval
    let saveInterval = 10
    let elapsedSeconds = 0
    let dirty = false
    let storageKey = "ArcadeAI.Network"

    // MINI BATCHES
    let batchSize = 8
    let batchCount = 0
    let batchLossTotal = 0
    let lastLoss = 0
    let batchWeights: number[][][] = []
    let batchBiases: number[][] = []

    // Reused scratch buffers: avoids creating activation/delta arrays per sample.
    let activationBuffers: number[][] = []
    let deltaBuffers: number[][] = []

    // EXPERIENCE REPLAY
    let replayInputs: string[] = []
    let replayTargets: string[] = []
    let replayCapacity = 100

    // REINFORCEMENT LEARNING
    let qStates: string[] = []
    let qValues: number[][] = []

    // =====================================
    // BASIC HELPERS
    // =====================================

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

    // =====================================
    // NETWORK CREATION
    // =====================================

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
