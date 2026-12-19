// ArcadeAI Beginner Builder
// A friendly, fully customizable layer over the core ArcadeAI engine.
// This file adds no task-specific models, bots, or pre-trained behaviours.

namespace ArcadeAI {
    let beginnerLastError = ""
    let beginnerInputNames: string[] = []
    let beginnerOutputNames: string[] = []
    let beginnerInputs: number[] = []
    let beginnerTargets: number[] = []
    let beginnerPredictionValues: number[] = []

    function beginnerFail(message: string): boolean {
        beginnerLastError = message
        return false
    }

    //% group="Easy Builder"
    //% block="AI beginner builder last error"
    export function beginnerGetLastError(): string { return beginnerLastError }

    function beginnerFinite(value: number): boolean {
        return value == value && Math.abs(value) <= 3.4e38
    }

    function beginnerCsv(values: number[]): string {
        let result = ""
        for (let i = 0; i < values.length; i++) {
            if (i > 0) result += ","
            result += "" + values[i]
        }
        return result
    }

    function beginnerValidName(name: string): boolean {
        return !!name && name.length <= 48
    }

    //% group="Easy Builder"
    //% block="create custom AI with $inputs inputs hidden layers $hidden outputs $outputs mode $mode"
    //% inputs.min=1 inputs.max=4096 inputs.defl=2
    //% hidden.defl="8,8"
    //% outputs.min=1 outputs.max=4096 outputs.defl=1
    //% weight=100
    export function beginnerCreateNetwork(inputs: number, hidden: string, outputs: number, mode: OutputMode): boolean {
        if (!beginnerFinite(inputs) || !beginnerFinite(outputs) ||
            inputs < 1 || outputs < 1 || inputs != Math.floor(inputs) ||
            outputs != Math.floor(outputs) || inputs > 4096 || outputs > 4096) {
            return beginnerFail("Input and output counts must be whole numbers from 1 to 4096")
        }

        let shape = "" + inputs
        if (hidden && hidden.length > 0) shape += "," + hidden
        shape += "," + outputs

        if (estimateParameters(shape) <= 0) {
            return beginnerFail("Check hidden layer sizes. Use comma-separated whole numbers, such as 16,8")
        }

        createNetwork(shape)
        if (!isReady()) return beginnerFail(getLastError())
        setOutputMode(mode)

        beginnerInputNames = []
        beginnerOutputNames = []
        beginnerInputs = []
        beginnerTargets = []
        beginnerPredictionValues = []
        for (let i = 0; i < inputs; i++) beginnerInputNames.push("Input " + (i + 1))
        for (let i = 0; i < outputs; i++) beginnerOutputNames.push("Output " + (i + 1))
        beginnerLastError = ""
        return getLastError() == ""
    }

    //% group="Easy Builder"
    //% block="clear current AI example"
    export function beginnerClearExample(): void {
        beginnerInputs = []
        beginnerTargets = []
        beginnerPredictionValues = []
        beginnerLastError = ""
    }

    //% group="Easy Builder"
    //% block="add input named $name value $value"
    export function beginnerAddInput(name: string, value: number): boolean {
        if (!isReady() || !beginnerValidName(name) || !beginnerFinite(value))
            return beginnerFail("Give this input a name and a valid number")
        if (beginnerInputs.length >= inputCount())
            return beginnerFail("This example already has all the network inputs")
        let index = beginnerInputs.length
        if (index < beginnerInputNames.length && beginnerInputNames[index] != name &&
            beginnerInputNames[index] != "Input " + (index + 1))
            return beginnerFail("Keep input names and order consistent across examples")
        beginnerInputNames[index] = name
        beginnerInputs.push(value)
        return true
    }

    //% group="Easy Builder"
    //% block="add expected output named $name value $value"
    export function beginnerAddExpectedOutput(name: string, value: number): boolean {
        if (!isReady() || !beginnerValidName(name) || !beginnerFinite(value))
            return beginnerFail("Give this output a name and a valid number")
        if (beginnerTargets.length >= outputCount())
            return beginnerFail("This example already has all the expected outputs")
        let index = beginnerTargets.length
        if (index < beginnerOutputNames.length && beginnerOutputNames[index] != name &&
            beginnerOutputNames[index] != "Output " + (index + 1))
            return beginnerFail("Keep output names and order consistent across examples")
        beginnerOutputNames[index] = name
        beginnerTargets.push(value)
        return true
    }

    //% group="Easy Builder"
    //% block="teach AI using current example"
    export function beginnerTeachCurrent(): boolean {
        if (beginnerInputs.length != inputCount() || beginnerTargets.length != outputCount())
            return beginnerFail("Add every input and every expected output before teaching")
        return addTrainingExample(beginnerCsv(beginnerInputs), beginnerCsv(beginnerTargets))
    }

    //% group="Easy Builder"
    //% block="teach AI inputs $inputs expected outputs $targets"
    export function beginnerTeach(inputs: string, targets: string): boolean {
        return addTrainingExample(inputs, targets)
    }

    //% group="Easy Builder"
    //% block="predict using current inputs"
    export function beginnerPredictCurrent(): boolean {
        if (beginnerInputs.length != inputCount())
            return beginnerFail("Add every input before asking for a prediction")
        beginnerPredictionValues = predictNumbers(beginnerInputs)
        return beginnerPredictionValues.length == outputCount()
    }

    //% group="Easy Builder"
    //% block="AI predicted output number $index"
    export function beginnerPrediction(index: number): number {
        if (index < 0 || index >= beginnerPredictionValues.length || index != Math.floor(index))
            return 0
        return beginnerPredictionValues[index]
    }

    //% group="Easy Builder"
    //% block="AI predicted output name $index"
    export function beginnerOutputName(index: number): string {
        if (index < 0 || index >= outputCount() || index != Math.floor(index)) return ""
        return beginnerOutputNames[index]
    }

    //% group="Easy Builder"
    //% block="AI input name $index"
    export function beginnerInputName(index: number): string {
        if (index < 0 || index >= inputCount() || index != Math.floor(index)) return ""
        return beginnerInputNames[index]
    }

    //% group="Easy Builder"
    //% block="AI highest predicted output index"
    export function beginnerBestOutput(): number {
        if (beginnerPredictionValues.length == 0) return -1
        let bestIndex = 0
        for (let i = 1; i < beginnerPredictionValues.length; i++) {
            if (beginnerPredictionValues[i] > beginnerPredictionValues[bestIndex]) bestIndex = i
        }
        return bestIndex
    }

    //% group="Easy Builder"
    //% block="train AI a small step of $examples examples"
    //% examples.min=1 examples.defl=4
    export function beginnerTrainStep(examples: number): boolean {
        return trainSlice(examples)
    }

    //% group="Easy Builder"
    //% block="train AI for one full epoch"
    export function beginnerTrainEpoch(): number {
        return trainDatasetEpoch()
    }

    //% group="Easy Builder"
    //% block="AI training examples"
    export function beginnerExampleCount(): number {
        return trainingExampleCount()
    }

    //% group="Easy Builder"
    //% block="AI completed training epochs"
    export function beginnerEpochCount(): number {
        return epochCount()
    }

    //% group="Easy Builder"
    //% block="AI current training loss"
    export function beginnerLoss(): number {
        return getLoss()
    }

    //% group="Easy Builder"
    //% block="set AI learning rate to $rate"
    //% rate.defl=0.003
    export function beginnerSetLearningRate(rate: number): void {
        setLearningRate(rate)
    }

    //% group="Easy Builder"
    //% block="set AI optimizer to $method"
    export function beginnerSetOptimizer(method: Optimizer): void {
        chooseOptimizer(method)
    }

    //% group="Easy Builder"
    //% block="evaluate AI validation examples"
    export function beginnerEvaluateValidation(): number {
        return evaluateValidation()
    }

    //% group="Easy Builder"
    //% block="evaluate AI test examples"
    export function beginnerEvaluateTest(): number {
        return evaluateTest()
    }

    //% group="Easy Builder"
    //% block="save current AI"
    export function beginnerSave(): boolean {
        return saveAI()
    }

    //% group="Easy Builder"
    //% block="load saved AI"
    export function beginnerLoad(): boolean {
        let loaded = loadAI()
        if (loaded) {
            beginnerInputs = []
            beginnerTargets = []
            beginnerPredictionValues = []
            beginnerInputNames = []
            beginnerOutputNames = []
            for (let i = 0; i < inputCount(); i++) beginnerInputNames.push("Input " + (i + 1))
            for (let i = 0; i < outputCount(); i++) beginnerOutputNames.push("Output " + (i + 1))
        }
        return loaded
    }
}
