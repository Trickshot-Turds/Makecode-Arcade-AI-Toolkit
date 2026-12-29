# Arcade AI — real machine learning for MakeCode Arcade

Arcade AI lets you put a learning brain into your game.
**You make the important choices:** which optimizer, how fast it learns, how big the brain is,
and how far ahead a player plans.
**The fiddly parts are done for you:** learning rates, batches, gradient limits, checking the
brain fairly, stopping at the right time, and the whole reinforcement-learning loop.

---

## Add it to your game

1. Open your game in MakeCode Arcade.
2. Click **Extensions** at the bottom of the block list.
3. Paste `github.com/Trickshot-Turds/Makecode-Arcade-AI-Toolkit` and press Enter.
4. Click the result. A blue **Arcade AI** drawer appears.

The drawer starts with **Start here**, **Graphs**, **Many AIs** and **Teams and forests**. **More** holds only the expert blocks.

---

## Start here (for kids)

### Make a sprite learn to catch

1. Make two sprites.
2. Add this block:

```blocks
ArcadeAI.kidPlayer(mySprite, KidGoal.Catch, otherSprite)
```

3. Press play and watch. First it is slow. Then it gets good.

Want it to run away? Pick **run from**.

**AI good** and **AI bad**: you can tell it how it did.

### Teach it

```blocks
ArcadeAI.kidLearn([9, 2], KidAnswer.Fight)
ArcadeAI.kidLearn([2, 9], KidAnswer.Run)
if (ArcadeAI.kidThinks([8, 3], KidAnswer.Fight)) {
    game.splash("Fight!")
}
```

Answers: yes, no, left, right, up, down, fight, run, hide, star, heart, coin.

It can learn pictures too: **AI learn picture [picture] is [answer]**.

### A bigger brain

**AI brain size [medium]** — put it before teaching. Small, medium and large brains can be saved.
**Huge** and **giant** brains learn much harder things (they also look at pictures in 12x12 detail
instead of 6x6), but they are too big to save, learn slower, and make the game choppy while they practice.

### Keep it

**AI save** and **AI load**.

---

## Graphs: watch it learn

```blocks
ArcadeAI.showGraph(GraphKind.Player)
ArcadeAI.graphPlace(GraphCorner.BottomLeft, true)
```

A small live graph in a corner of the screen. Pick what it shows:

- **learning (mistakes going down)**: the line falls as it practises.
- **score (percent right)**: the line rises as it gets better.
- **player game score**: is your playing AI getting better?
- **how sure**: how sure it was about its answers.
- **my own numbers**: use `add [number] to graph`, for example the score of each round.

The graph always shows everything from the start (left) until now (right).
`put graph [corner]` moves it (click **+** to make it big), `graph title` changes its words,
and `hide graph` / `clear graph` do what they say. It follows the AI that was in use when
you showed it.

---

## Many AIs, teams and forests

### More than one AI

```blocks
ArcadeAI.useAI("cat")
ArcadeAI.kidPlayer(cat, KidGoal.Catch, mouse)
ArcadeAI.useAI("mouse")
ArcadeAI.kidPlayer(mouse, KidGoal.Catch, cheese)
```

`use AI named [name]` picks which AI the next blocks teach, ask or train. A new name makes a new AI.
Each AI has its own brain, examples and settings, and saves on its own. All of them keep
practising and playing at the same time. The first AI is called "main".

### Teams: brains that vote (an ensemble)

```blocks
let team = ArcadeAI.newTeam(7)
team.learn([0.2, 0.9], 1)
team.learn([0.8, 0.1], 0)
team.practice(100)
let answer = team.answer([0.3, 0.7])
```

Every brain in the team is a different size and learns from its own random sample of the
examples (this is called bagging), then they vote. A team makes fewer mistakes than one brain.
`how sure team was` tells you how much they agreed.

### Random forests

```blocks
let forest = ArcadeAI.newForest(50)
forest.learn([3, 7], 1)
forest.learn([8, 2], 0)
let kind = forest.answer([4, 6])
let guess = forest.guessNumber([4, 6])
```

A forest is a different kind of AI: many decision trees that each ask yes/no questions about
the numbers, then vote. It needs no settings and learns instantly.

- Answers can be kinds (0, 1, 2...) or any number, like a score or a distance:
  use `number for` to guess numbers.
- `score on new examples` tells you how well it will do on things it hasn't seen,
  by testing each tree on the examples it never learned from.
- Teams and forests both learn pictures too.

**Which one?** On a hard test (is a point inside a ring, with 1 in 10 examples wrong on purpose),
out of 1,000 new points: one brain got 857 right, a forest of 100 trees 882, and a team of 7 917.
A big expert network built under More (for example layers `2,256,256,128,2`) got about 890. A forest is the quickest to set up;
a team is usually the most accurate.

---

## Faster training (5.10)

- **AI skip easy examples** (under **More → Training**): examples the AI already answers right with
  confidence (every output within 0.05 of the answer) skip the slow backward pass. In 3D Shape School
  the AI trained in about 25% less time with the same accuracy (4 runs each: 95% with it, 94% without),
  and every epoch gets faster as more examples become easy. It is off by default, because it changes
  the training a little. **AI easy examples skipped** tells you how many it skipped.
- **Adam and AdamW** now update every weight in one pass instead of two (the same numbers as before).

What I measured but didn't change: in the simulator every array access costs about as much as the
maths, so a dense layer can't get much cheaper than it is. The big speed-ups come from zeros:
use **ReLU** for big networks, and inputs that are often 0 (pictures, on/off values).

## Bigger and faster (5.9)

The same results as 5.8, just faster: tested with every optimizer, activation and output mode,
the answers match the old version exactly.

| | 5.8 | 5.9 |
|---|---|---|
| Most numbers per layer | 4,096 | 16,384 |
| Most layers | 32 | 64 |
| Most weights (parameters) | 1,048,576 | 4,194,304 |
| Examples per dataset, team or forest | 10,000 | 60,000 (enough for all of MNIST) |
| Batch size | up to 64 | up to 256 |
| Player memories (Deep RL) | 50,000 | 200,000 |
| Team members / forest trees | 25 / 500 | 50 / 1,000 |
| Exported model text | 32 KB | 256 KB |

Speed in the simulator, time for one round of training (old to new):

| Network | 5.8 | 5.9 |
|---|---|---|
| picture inputs `784,128,64,10` | 1.38 s | 0.66 s (2.1x) |
| `256,256,10` tanh | 0.85 s | 0.53 s (1.6x) |
| `64,64,32,10` sigmoid | 0.23 s | 0.18 s (1.3x) |
| `64,512,256,10` | 2.83 s (leaky ReLU) | 1.61 s with the new **ReLU** (1.8x) |

Where it comes from: zeros are skipped (picture inputs and ReLU layers are mostly zeros), inner loops
are unrolled, each optimizer has its own tight loop, and rows of the error that are zero are skipped.

New blocks under **More**:

- **set AI activation [ReLU]**: the fastest choice for big networks (a unit that gives 0 costs nothing).
  Huge and giant brains use it by themselves.
- **AI train for [10] ms**: trains as much as fits in that time, then lets the game run. Put it in
  *on game update* to learn in the background at full speed.
- **AI practice time per frame [8] ms**: how much of each frame *keep practicing* may use, for all AIs
  together. Small brains now learn many examples per frame instead of 4; big brains never take more than
  about one example per frame.

What can't grow: the save space in Arcade is 7,840 bytes, so only networks up to about 7,800 weights can be
saved (that is what small, medium and large brains are sized for). Bigger ones can be exported as text.

---

## Older blocks

The **Easy AI** and **Simple** blocks from earlier versions are hidden from the toolbox now,
so **More** only holds the expert blocks. Projects that already use them still load and work.

---

## For experts: everything under **More**

Every detailed block is still there. Click **More** in the Arcade AI drawer for:

| Group | What you control |
|---|---|
| Network | exact layer sizes (`create AI network with layers 4,16,16,3`), activation (sigmoid, tanh, leaky ReLU), output mode, random seed, deep-classifier preset |
| Training | learning rate, all 7 optimizers with momentum, Adam betas and epsilon, batch size, weight decay, gradient clip and norm limit, cosine schedule with warmup, adaptive descent (range, patience, factors) |
| Datasets | separate training, validation and test sets, epochs, slices, early stopping (`fit`), best-weight checkpoints, precision, recall and F1 |
| Prediction / Vision | raw outputs, image masks, sprite features, augmentation |
| Replay / Rewards | supervised replay memory, tabular Q-learning |
| Deep RL | Double DQN: replay size, discount, sync period, soft target update, manual transitions |
| Language | character-level text models with temperature sampling |
| Storage | full or 8-bit saves, storage key, auto save, hex export and import |
