# MakeCode Arcade AI Toolkit

A customizable, offline AI and neural-network toolkit for MakeCode Arcade.

## Design goal

ArcadeAI does not provide prebuilt bots, personalities, or task-specific AI templates. You define the inputs, outputs, network shape, data, and learning process yourself.

The original advanced API remains available. The **Easy Builder** API is an additional beginner-friendly layer over the same engine.

## Beginner quick start

1. Import this extension into a MakeCode Arcade project.
2. Create a network by choosing the number of inputs, hidden layer widths, number of outputs, and output mode.
3. Add examples. Every input and target must be supplied in the same order for each example.
4. Train the dataset in small slices so the game can continue updating.
5. Supply inputs and read the predicted outputs.

Example JavaScript:

```typescript
ArcadeAI.beginnerCreateNetwork(
    2,
    "8,8",
    1,
    ArcadeAI.OutputMode.Sigmoid
)

ArcadeAI.beginnerTeach("0,0", "0")
ArcadeAI.beginnerTeach("0,1", "1")
ArcadeAI.beginnerTeach("1,0", "1")
ArcadeAI.beginnerTeach("1,1", "0")

game.onUpdateInterval(20, function () {
    ArcadeAI.beginnerTrainStep(4)
})
```

This example defines a network and its data; it does not install a pre-trained behaviour. The model learns only from the examples you provide.

## Easy Builder blocks

- **Create custom AI** — define input count, hidden layers, output count, and output mode.
- **Add input / expected output** — build an example using named values in a consistent order.
- **Teach AI using current example** — add the assembled example to the training dataset.
- **Teach AI inputs / expected outputs** — add a complete comma-separated example directly.
- **Train AI a small step** — process a limited number of examples per call.
- **Train AI for one full epoch** — complete one pass through the training set.
- **Predict using current inputs** — calculate outputs from the current input values.
- **AI predicted output number** — read a prediction by output index.
- **AI highest predicted output index** — find the strongest output.
- **AI training examples / completed epochs / current training loss** — inspect training progress.
- **Set learning rate / optimizer** — change core training settings.
- **Evaluate validation / test examples** — measure generalization using separate datasets.
- **Save current AI / load saved AI** — persist the model using the extension storage system.
- **AI beginner builder last error** — read the most recent Easy Builder error.

## Advanced API

The original API remains available for custom network construction, optimizers, activation functions, mini-batches, validation and test datasets, replay learning, Q-learning, Double DQN, sprite features, character models, model import/export, and automatic saving.

## Network shape

A shape such as `4,16,8,3` means:

- 4 input values
- 16 neurons in the first hidden layer
- 8 neurons in the second hidden layer
- 3 output values

Hidden layer widths are comma-separated. You can use no hidden layer by leaving the hidden-layer text empty.

## Output modes

- **Sigmoid** — bounded outputs for independent numeric targets.
- **Classification** — probability-style class outputs; multi-output targets should be one-hot values that sum to 1.
- **Linear** — unrestricted numeric outputs, useful for value estimation and custom numeric tasks.

## Training notes

- Add enough representative examples for the task.
- Keep input and output ordering consistent.
- Use validation examples to monitor generalization; keep test examples separate for final evaluation.
- Small training slices help avoid freezing a game while training.
- A model's predictions are learned from the data supplied; the toolkit does not automatically know what a task means.

## Project files

- `main.ts` — core ArcadeAI engine.
- `beginner.ts` — beginner-friendly builder API layered over the core.
- `pxt.json` — MakeCode Arcade extension configuration.
